from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_EMBEDDING_TABLES = {
    "embedding_models",
    "knowledge_chunks",
    "chunk_embeddings",
}


def _migration_config(database_url: str) -> Config:
    config = Config(str(_PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def _table_names(database_url: str) -> set[str]:
    engine = create_engine(database_url)
    try:
        return set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def _assert_embedding_constraints(database_url: str) -> None:
    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        unique_constraints = {
            constraint["name"]: set(constraint["column_names"])
            for table in _EMBEDDING_TABLES
            for constraint in inspector.get_unique_constraints(table)
        }
        assert unique_constraints["uq_embedding_model_identity"] == {
            "model_name",
            "model_revision",
            "fastembed_version",
            "model_manifest_sha256",
            "tokenizer_manifest_sha256",
        }
        assert "uq_knowledge_chunk_sha256" in unique_constraints
        assert "uq_knowledge_chunk_revision_index" in unique_constraints
        assert "uq_chunk_embedding_chunk_model" in unique_constraints
        embedding_model_checks = {
            constraint["name"]
            for constraint in inspector.get_check_constraints("embedding_models")
        }
        assert "ck_embedding_model_tokenizer_manifest_sha256" in embedding_model_checks

        foreign_keys = {
            table: {
                (tuple(key["constrained_columns"]), key["referred_table"])
                for key in inspector.get_foreign_keys(table)
            }
            for table in ("knowledge_chunks", "chunk_embeddings")
        }
        assert (("revision_id",), "knowledge_document_revisions") in foreign_keys[
            "knowledge_chunks"
        ]
        assert (("chunk_record_id",), "knowledge_chunks") in foreign_keys[
            "chunk_embeddings"
        ]
        assert (("model_id",), "embedding_models") in foreign_keys[
            "chunk_embeddings"
        ]
    finally:
        engine.dispose()


def test_embedding_migration_upgrade_downgrade_and_reupgrade(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("CSI_DATABASE_URL", raising=False)
    database_url = f"sqlite:///{tmp_path / 'migration.db'}"
    config = _migration_config(database_url)

    command.upgrade(config, "head")
    upgraded_tables = _table_names(database_url)
    assert _EMBEDDING_TABLES <= upgraded_tables
    assert "knowledge_document_revisions" in upgraded_tables
    assert "support_tickets" in upgraded_tables
    engine = create_engine(database_url)
    try:
        ticket_columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("support_tickets")
        }
    finally:
        engine.dispose()
    assert {"generation_mode", "citations_json"} <= ticket_columns.keys()
    assert ticket_columns["generation_mode"]["nullable"] is False
    assert ticket_columns["citations_json"]["nullable"] is False
    _assert_embedding_constraints(database_url)

    command.downgrade(config, "0003_knowledge_documents")
    downgraded_tables = _table_names(database_url)
    assert _EMBEDDING_TABLES.isdisjoint(downgraded_tables)
    assert "knowledge_document_revisions" in downgraded_tables
    assert "support_tickets" not in downgraded_tables

    command.upgrade(config, "head")
    reupgraded_tables = _table_names(database_url)
    assert _EMBEDDING_TABLES <= reupgraded_tables
    assert "support_tickets" in reupgraded_tables
    _assert_embedding_constraints(database_url)
