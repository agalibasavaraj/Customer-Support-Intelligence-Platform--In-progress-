from types import SimpleNamespace

import pytest

from customer_support_intelligence import cli
from customer_support_intelligence.cli import _evaluate
from customer_support_intelligence.config import Settings


def test_official_test_split_requires_final_evaluation_confirmation(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
    )

    with pytest.raises(ValueError, match="reserved for final evaluation"):
        _evaluate(settings, run_id=None, split="test", final_evaluation=False)


def test_prediction_output_does_not_echo_sensitive_input(tmp_path, monkeypatch, capsys):
    sensitive_text = "my account number is 123456789"
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *_args: SimpleNamespace(
            metadata={"model_version": "1.0.0"},
            pipeline=object(),
        ),
    )
    monkeypatch.setattr(cli, "predict_intent", lambda *_args: "cash_withdrawal")

    assert cli._predict("1.0.0", sensitive_text, tmp_path) == 0
    output = capsys.readouterr().out
    assert "cash_withdrawal" in output
    assert sensitive_text not in output


def test_cli_rejects_path_like_model_version():
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(
            ["predict", "--model-version", "../outside", "--text", "sample"]
        )


def test_cli_default_model_version_uses_new_version():
    args = cli._build_parser().parse_args(["predict", "--text", "sample"])

    assert args.model_version == "1.0.1"


def test_document_ingestion_cli_does_not_echo_document_content(
    tmp_path, session_factory, monkeypatch, capsys
):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
    )
    root = settings.data_dir / "raw" / "knowledge_base"
    root.mkdir(parents=True)
    secret_text = "private account details 123456789"
    (root / "guide.txt").write_text(secret_text, encoding="utf-8")
    monkeypatch.setattr(cli, "create_session_factory", lambda _url: session_factory)
    monkeypatch.setattr(
        cli.Settings,
        "from_environment",
        classmethod(lambda _cls: settings),
    )

    assert cli.main(["ingest-document", "guide.txt"]) == 0

    output = capsys.readouterr().out
    assert "ingested" in output
    assert secret_text not in output

