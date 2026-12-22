from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from customer_support_intelligence.config import (
    DEFAULT_MODEL_VERSION,
    Settings,
)
from customer_support_intelligence.data.ingestion import ingest_banking77_files
from customer_support_intelligence.data.knowledge_indexing import (
    index_knowledge_base,
)
from customer_support_intelligence.data.knowledge_ingestion import (
    KnowledgeDocumentError,
    ingest_knowledge_document,
)
from customer_support_intelligence.data.sources import download_banking77
from customer_support_intelligence.db.models import UtteranceRecord
from customer_support_intelligence.db.repositories import (
    create_training_run,
    get_dataset,
    get_training_run,
    get_utterances,
    save_evaluation,
)
from customer_support_intelligence.db.knowledge_repositories import (
    ConcurrentDocumentRevisionError,
)
from customer_support_intelligence.db.session import create_session_factory
from customer_support_intelligence.ml.evaluate import evaluate_model
from customer_support_intelligence.ml.artifacts import (
    evaluation_report_path,
    resolve_managed_path,
    validate_model_version,
)
from customer_support_intelligence.ml.predict import load_model, predict_intent
from customer_support_intelligence.ml.train import train_model
from customer_support_intelligence.rag.embeddings import load_bge_encoder


def _parse_model_version(value: str) -> str:
    try:
        return validate_model_version(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _write_metrics(directory: Path, path: Path, metrics: dict) -> Path:
    directory = Path(directory).resolve()
    path = resolve_managed_path(directory, path.name)
    directory.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(metrics, temporary_file, indent=2, sort_keys=True)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        return path
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _metrics_summary(metrics: dict) -> dict:
    return {
        key: metrics[key]
        for key in ("sample_count", "accuracy", "macro_f1", "weighted_f1")
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="csi")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help="Download the pinned Banking77 source files")
    commands.add_parser("ingest", help="Validate and persist Banking77 in SQLite")
    document_parser = commands.add_parser(
        "ingest-document",
        help="Validate and persist one .txt or .md knowledge document",
    )
    document_parser.add_argument(
        "source_path",
        help="Path relative to data/raw/knowledge_base",
    )
    commands.add_parser(
        "index-knowledge-base",
        help="Chunk, embed, and persist Markdown/text documents from the configured knowledge root",
    )

    train_parser = commands.add_parser("train", help="Train from the official training split")
    train_parser.add_argument(
        "--model-version",
        default=DEFAULT_MODEL_VERSION,
        type=_parse_model_version,
    )
    train_parser.add_argument("--random-state", type=int, default=42)
    train_parser.add_argument("--validation-size", type=float, default=0.2)

    evaluate_parser = commands.add_parser("evaluate", help="Evaluate a saved training run")
    evaluate_parser.add_argument("--run-id", type=int)
    evaluate_parser.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate_parser.add_argument(
        "--final-evaluation",
        action="store_true",
        help="Required to evaluate on the official test split",
    )

    predict_parser = commands.add_parser("predict", help="Predict an intent for one utterance")
    predict_parser.add_argument(
        "--model-version",
        default=DEFAULT_MODEL_VERSION,
        type=_parse_model_version,
    )
    predict_parser.add_argument("--text", required=True)
    return parser


def _download(settings: Settings) -> int:
    files = download_banking77(settings.data_dir / "raw" / "banking77")
    print(
        json.dumps(
            {
                "train_path": str(files.train_path),
                "test_path": str(files.test_path),
                "revision": files.provenance.revision,
                "source_url": files.provenance.source_url,
                "checksum": files.provenance.checksum,
                "train_checksum": files.provenance.train_checksum,
                "test_checksum": files.provenance.test_checksum,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _ingest(settings: Settings) -> int:
    files = download_banking77(settings.data_dir / "raw" / "banking77")
    factory = create_session_factory(settings.database_url)
    with factory() as session:
        summary = ingest_banking77_files(
            session,
            files.train_path,
            files.test_path,
            revision=files.provenance.revision,
            source_url=files.provenance.source_url,
        )
    print(json.dumps(summary.__dict__, indent=2, sort_keys=True))
    return 0


def _ingest_document(settings: Settings, source_path: str) -> int:
    factory = create_session_factory(settings.database_url)
    try:
        with factory() as session:
            summary = ingest_knowledge_document(
                session,
                settings.data_dir / "raw" / "knowledge_base",
                source_path,
            )
    except (KnowledgeDocumentError, ConcurrentDocumentRevisionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary.__dict__, indent=2, sort_keys=True))
    return 0


def _index_knowledge_base(settings: Settings) -> int:
    factory = create_session_factory(settings.database_url)
    encoder = load_bge_encoder(
        allow_download=settings.allow_embedding_download,
        cache_dir=settings.fastembed_cache_dir,
    )
    results = index_knowledge_base(
        factory,
        settings.knowledge_base_dir,
        encoder,
    )
    print(
        json.dumps(
            [result.__dict__ for result in results],
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _train(settings: Settings, model_version: str, random_state: int, validation_size: float) -> int:
    from customer_support_intelligence.ml.train import TrainingConfig

    factory = create_session_factory(settings.database_url)
    with factory() as session:
        dataset = get_dataset(session)
        records = get_utterances(session, dataset.id, "train")
        dataset_revision = dataset.revision
        dataset_checksum = dataset.checksum
        dataset_id = dataset.id
        session.commit()

        result = train_model(
            records,
            dataset_revision=dataset_revision,
            dataset_checksum=dataset_checksum,
            model_version=model_version,
            model_dir=settings.model_dir,
            config=TrainingConfig(
                random_state=random_state,
                validation_size=validation_size,
            ),
        )
        run = create_training_run(
            session,
            dataset_id=dataset_id,
            model_version=model_version,
            config=result.metadata["training_config"],
            validation_metrics=result.metadata["validation_metrics"],
            artifact_path=str(result.artifact_path),
        )
        metrics_path = evaluation_report_path(
            settings.model_dir,
            model_version,
            "validation",
            run.id,
        )
        metrics_path = _write_metrics(
            settings.model_dir,
            metrics_path,
            result.metadata["validation_metrics"],
        )
    print(
        json.dumps(
            {
                "training_run_id": run.id,
                "model_version": model_version,
                "artifact_path": str(result.artifact_path),
                "dataset_revision": dataset_revision,
                "dataset_checksum": dataset_checksum,
                "training_config": result.metadata["training_config"],
                "validation_metrics": _metrics_summary(
                    result.metadata["validation_metrics"]
                ),
                "validation_report_path": str(metrics_path.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _validation_rows(
    records: Sequence[UtteranceRecord], indices: Sequence[int]
) -> list[UtteranceRecord]:
    if not indices:
        raise ValueError("Artifact has no validation row indices")
    if any(index < 0 or index >= len(records) for index in indices):
        raise ValueError("Artifact validation indices do not match stored training data")
    return [records[index] for index in indices]


def _evaluate(
    settings: Settings,
    run_id: int | None,
    split: str,
    final_evaluation: bool,
) -> int:
    if split == "test" and not final_evaluation:
        raise ValueError(
            "The official test split is reserved for final evaluation; "
            "pass --final-evaluation after model configuration is frozen"
        )
    factory = create_session_factory(settings.database_url)
    with factory() as session:
        run = get_training_run(session, run_id)
        loaded = load_model(run.model_version, settings.model_dir)
        if Path(run.artifact_path).resolve() != loaded.artifact_path:
            raise ValueError("Training run artifact path does not match the managed artifact")
        dataset = get_dataset(session, run.dataset_id)
        if split == "validation":
            train_records = get_utterances(session, dataset.id, "train")
            session.commit()
            records = _validation_rows(
                train_records, loaded.metadata["validation_indices"]
            )
        else:
            records = get_utterances(session, dataset.id, "test")
            session.commit()
        metrics = evaluate_model(
            loaded.pipeline,
            [record.cleaned_text for record in records],
            [record.intent for record in records],
            class_labels=list(loaded.pipeline.named_steps["classifier"].classes_),
        )
        save_evaluation(session, run.id, split, metrics)
        metrics_path = evaluation_report_path(
            settings.model_dir,
            run.model_version,
            split,
            run.id,
        )
        metrics_path = _write_metrics(
            settings.model_dir,
            metrics_path,
            metrics,
        )
    print(
        json.dumps(
            {
                "training_run_id": run.id,
                "model_version": run.model_version,
                "split": split,
                "metrics": _metrics_summary(metrics),
                "report_path": str(metrics_path.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _predict(model_version: str, text: str, model_dir: Path) -> int:
    loaded = load_model(model_version, model_dir)
    print(
        json.dumps(
            {
                "model_version": loaded.metadata["model_version"],
                "intent": predict_intent(loaded.pipeline, text),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings.from_environment()
    if args.command == "download":
        return _download(settings)
    if args.command == "ingest":
        return _ingest(settings)
    if args.command == "ingest-document":
        return _ingest_document(settings, args.source_path)
    if args.command == "index-knowledge-base":
        return _index_knowledge_base(settings)
    if args.command == "train":
        return _train(
            settings,
            args.model_version,
            args.random_state,
            args.validation_size,
        )
    if args.command == "evaluate":
        return _evaluate(
            settings,
            args.run_id,
            args.split,
            args.final_evaluation,
        )
    if args.command == "predict":
        return _predict(args.model_version, args.text, settings.model_dir)
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

