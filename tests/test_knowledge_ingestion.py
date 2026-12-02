import hashlib
import os
import stat
import subprocess
import threading
from types import SimpleNamespace

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.orm import sessionmaker

from customer_support_intelligence.data.knowledge_ingestion import (
    KnowledgeDocumentError,
    _reject_reparse_point,
    ingest_knowledge_document,
)
from customer_support_intelligence.db.knowledge_repositories import (
    KnowledgeDocumentInput,
    persist_knowledge_document,
)
from customer_support_intelligence.db.models import (
    Base,
    KnowledgeDocumentRecord,
    KnowledgeDocumentRevisionRecord,
)
from customer_support_intelligence.db.session import create_database_engine


def _ingest(session_factory, root, source_path):
    with session_factory() as session:
        return ingest_knowledge_document(session, root, source_path)


@pytest.mark.parametrize(
    ("name", "raw_bytes", "expected_text", "expected_media_type", "expected_encoding"),
    [
        (
            "card.txt",
            b"  Card support\r\n\r\nBlock a card.\r\n",
            "  Card support\n\nBlock a card.\n",
            "text/plain",
            "utf-8",
        ),
        (
            "card.md",
            b"\xef\xbb\xbf# Caf\xc3\xa9\r\n\r\nUnblock a card.\r\n",
            "# Caf\u00e9\n\nUnblock a card.\n",
            "text/markdown",
            "utf-8-sig",
        ),
    ],
)
def test_txt_and_markdown_ingestion_preserve_source_and_store_normalized_text(
    session_factory,
    tmp_path,
    name,
    raw_bytes,
    expected_text,
    expected_media_type,
    expected_encoding,
):
    root = tmp_path / "data" / "raw" / "knowledge_base"
    root.mkdir(parents=True)
    source = root / name
    source.write_bytes(raw_bytes)

    summary = _ingest(session_factory, root, name)

    assert summary.status == "ingested"
    assert summary.revision == 1
    assert source.read_bytes() == raw_bytes
    with session_factory() as session:
        document = session.scalar(select(KnowledgeDocumentRecord))
        revision = session.scalar(select(KnowledgeDocumentRevisionRecord))
        assert document.relative_path == name
        assert revision.sha256 == hashlib.sha256(raw_bytes).hexdigest()
        assert revision.byte_size == len(raw_bytes)
        assert revision.media_type == expected_media_type
        assert revision.encoding == expected_encoding
        assert revision.normalization_version == "nfc-lf-v1"
        assert revision.normalized_text == expected_text


def test_same_content_and_separator_variants_are_idempotent(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    source = root / "guides" / "café.md"
    source.parent.mkdir(parents=True)
    source.write_text("# Card help\n", encoding="utf-8")

    first = _ingest(session_factory, root, "guides\\cafe\u0301.md")
    second = _ingest(session_factory, root, "guides/caf\u00e9.md")

    assert first.status == "ingested"
    assert second.status == "unchanged"
    assert second.revision == 1
    with session_factory() as session:
        assert (
            session.scalar(
                select(func.count()).select_from(KnowledgeDocumentRecord)
            )
            == 1
        )
        assert (
            session.scalar(
                select(func.count()).select_from(KnowledgeDocumentRevisionRecord)
            )
            == 1
        )


def test_changed_content_appends_revision_without_replacing_previous(
    session_factory, tmp_path
):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    source = root / "cards.md"
    source.write_text("# First revision\n", encoding="utf-8")
    first = _ingest(session_factory, root, "cards.md")
    first_hash = first.sha256

    source.write_text("# Second revision\n", encoding="utf-8")
    second = _ingest(session_factory, root, "cards.md")

    assert second.revision == 2
    with session_factory() as session:
        revisions = list(
            session.scalars(
                select(KnowledgeDocumentRevisionRecord).order_by(
                    KnowledgeDocumentRevisionRecord.revision
                )
            )
        )
        assert [revision.revision for revision in revisions] == [1, 2]
        assert revisions[0].sha256 == first_hash
        assert revisions[0].normalized_text == "# First revision\n"
        assert revisions[1].normalized_text == "# Second revision\n"


def test_source_key_preserves_canonical_case(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    source = root / "Guide.md"
    source.write_text("# Card help\n", encoding="utf-8")

    summary = _ingest(session_factory, root, "Guide.md")

    assert summary.source_key == "Guide.md"
    if (root / "guide.md").exists():
        alias = _ingest(session_factory, root, "guide.md")
        assert alias.source_key == summary.source_key
        assert alias.status == "unchanged"


@pytest.mark.parametrize(
    "source_path",
    [
        "../outside.txt",
        "..\\outside.txt",
        ".. /outside.txt",
        "/outside.txt",
        "C:\\outside.txt",
    ],
)
def test_paths_outside_knowledge_root_are_rejected(
    session_factory, tmp_path, source_path
):
    root = tmp_path / "knowledge_base"
    root.mkdir()

    with pytest.raises(KnowledgeDocumentError):
        _ingest(session_factory, root, source_path)


def test_symlink_is_rejected(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("sensitive source text", encoding="utf-8")
    link = root / "linked.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("This Windows environment does not permit creating symlinks")

    with pytest.raises(KnowledgeDocumentError, match="Reparse points"):
        _ingest(session_factory, root, "linked.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows junction test")
def test_junction_path_component_is_rejected(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    target = tmp_path / "outside"
    root.mkdir()
    target.mkdir()
    (target / "guide.md").write_text("# Card help\n", encoding="utf-8")
    junction = root / "linked"
    command_shell = os.environ.get("COMSPEC", "cmd.exe")
    created = subprocess.run(
        [command_shell, "/c", "mklink", "/J", str(junction), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if created.returncode != 0:
        pytest.skip("This Windows environment does not permit creating junctions")

    try:
        with pytest.raises(KnowledgeDocumentError, match="Reparse points"):
            _ingest(session_factory, root, "linked/guide.md")
    finally:
        subprocess.run(
            [command_shell, "/c", "rmdir", str(junction)],
            capture_output=True,
            text=True,
            check=False,
        )


def test_symbolic_link_metadata_is_rejected():
    metadata = SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0)

    with pytest.raises(KnowledgeDocumentError, match="symbolic links"):
        _reject_reparse_point(metadata)


def test_reparse_point_attribute_is_rejected(session_factory, tmp_path, monkeypatch):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    source = root / "junction-target.md"
    source.write_text("# Card help\n", encoding="utf-8")
    original_lstat = os.lstat

    def report_reparse_point(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == os.path.normcase(os.fspath(source)):
            return SimpleNamespace(
                st_mode=stat.S_IFREG,
                st_file_attributes=0x400,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", report_reparse_point)

    with pytest.raises(KnowledgeDocumentError, match="Reparse points"):
        _ingest(session_factory, root, "junction-target.md")


def test_reparse_parent_component_is_rejected(session_factory, tmp_path, monkeypatch):
    root = tmp_path / "knowledge_base"
    directory = root / "guides"
    directory.mkdir(parents=True)
    (directory / "guide.md").write_text("# Card help\n", encoding="utf-8")
    original_lstat = os.lstat

    def report_reparse_point(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == os.path.normcase(os.fspath(directory)):
            return SimpleNamespace(
                st_mode=stat.S_IFDIR,
                st_file_attributes=0x400,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", report_reparse_point)

    with pytest.raises(KnowledgeDocumentError, match="Reparse points"):
        _ingest(session_factory, root, "guides/guide.md")


@pytest.mark.parametrize(
    ("name", "raw_bytes", "error"),
    [
        ("unsupported.csv", b"text", "Only .txt and .md"),
        ("invalid.txt", b"\xff\xfe", "valid UTF-8"),
        ("empty.md", b"", "empty"),
        ("blank.txt", b" \r\n\t", "contains no text"),
    ],
)
def test_unsupported_invalid_and_empty_documents_are_rejected(
    session_factory, tmp_path, name, raw_bytes, error
):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    (root / name).write_bytes(raw_bytes)

    with pytest.raises(KnowledgeDocumentError, match=error):
        _ingest(session_factory, root, name)


def test_oversized_document_is_rejected(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    (root / "large.txt").write_bytes(b"x" * 2_000_001)

    with pytest.raises(KnowledgeDocumentError, match="2,000,000-byte limit"):
        _ingest(session_factory, root, "large.txt")


def test_database_failure_rolls_back_document_and_revision(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    source = root / "guide.md"
    source.write_text("# First revision\n", encoding="utf-8")
    _ingest(session_factory, root, "guide.md")
    source.write_text("# Failed revision\n", encoding="utf-8")
    with session_factory() as session:
        engine = session.get_bind()

        def fail_after_revision_insert(
            _connection, _cursor, statement, _parameters, _context, _executemany
        ):
            if "insert into knowledge_document_revisions" in statement.lower():
                raise RuntimeError("forced revision insert failure")

        event.listen(engine, "after_cursor_execute", fail_after_revision_insert)
        try:
            with pytest.raises(RuntimeError, match="forced revision insert failure"):
                ingest_knowledge_document(session, root, "guide.md")
        finally:
            event.remove(engine, "after_cursor_execute", fail_after_revision_insert)

    with session_factory() as session:
        assert (
            session.scalar(
                select(func.count()).select_from(KnowledgeDocumentRecord)
            )
            == 1
        )
        revisions = list(session.scalars(select(KnowledgeDocumentRevisionRecord)))
        assert len(revisions) == 1
        assert revisions[0].revision == 1
        assert revisions[0].normalized_text == "# First revision\n"


def test_concurrent_revision_creation_is_serialized(tmp_path):
    database_path = tmp_path / "concurrent.db"
    engine = create_database_engine(f"sqlite:///{database_path}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    barrier = threading.Barrier(2)
    results = []
    errors = []

    def ingest_variant(revision_text):
        payload = KnowledgeDocumentInput(
            source_key="cards.md",
            relative_path="cards.md",
            sha256=hashlib.sha256(revision_text.encode("utf-8")).hexdigest(),
            byte_size=len(revision_text.encode("utf-8")),
            media_type="text/markdown",
            encoding="utf-8",
            normalization_version="nfc-lf-v1",
            normalized_text=revision_text,
        )
        barrier.wait()
        try:
            with factory() as session:
                results.append(
                    persist_knowledge_document(session, payload, lambda: None)
                )
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=ingest_variant, args=("# First\n",)),
        threading.Thread(target=ingest_variant, args=("# Second\n",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(result.revision for result in results) == [1, 2]
    with factory() as session:
        revisions = list(
            session.scalars(
                select(KnowledgeDocumentRevisionRecord).order_by(
                    KnowledgeDocumentRevisionRecord.revision
                )
            )
        )
        assert len(revisions) == 2
        assert len({revision.sha256 for revision in revisions}) == 2
    engine.dispose()


@pytest.mark.skipif(os.name != "nt", reason="Windows share-mode stability check")
def test_open_writer_prevents_ingestion_during_source_change(session_factory, tmp_path):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    source = root / "changing.txt"
    source.write_text("first version", encoding="utf-8")

    with source.open("ab"):
        with pytest.raises(KnowledgeDocumentError):
            _ingest(session_factory, root, "changing.txt")
