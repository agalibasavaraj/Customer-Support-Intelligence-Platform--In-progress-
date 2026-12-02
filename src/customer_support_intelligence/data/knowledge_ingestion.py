from __future__ import annotations

import ctypes
import hashlib
import os
import stat
import unicodedata
from pathlib import Path
from typing import BinaryIO

from sqlalchemy.orm import Session

from customer_support_intelligence.db.knowledge_repositories import (
    KnowledgeDocumentInput,
    KnowledgeIngestionSummary,
    persist_knowledge_document,
)


MAX_DOCUMENT_SIZE_BYTES = 2_000_000
TEXT_NORMALIZATION_VERSION = "nfc-lf-v1"
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


class KnowledgeDocumentError(ValueError):
    pass


def _normalize_relative_parts(source_path: str) -> tuple[str, ...]:
    if not isinstance(source_path, str) or not source_path or "\x00" in source_path:
        raise KnowledgeDocumentError("Provide a non-empty relative document path")

    slash_normalized = source_path.replace("\\", "/")
    if slash_normalized.startswith("/") or (
        len(slash_normalized) >= 2
        and slash_normalized[0].isalpha()
        and slash_normalized[1] == ":"
    ):
        raise KnowledgeDocumentError(
            "Document path must be relative to the knowledge root"
        )

    raw_parts = slash_normalized.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        raise KnowledgeDocumentError("Document path contains an invalid component")

    parts = tuple(unicodedata.normalize("NFC", part) for part in raw_parts)
    if any(
        ":" in part
        or part != part.rstrip(" .")
        or any(ord(character) < 32 for character in part)
        for part in parts
    ):
        raise KnowledgeDocumentError("Document path contains an invalid component")
    if Path(parts[-1]).suffix.casefold() not in {".txt", ".md"}:
        raise KnowledgeDocumentError("Only .txt and .md documents are supported")
    return parts


def _reject_reparse_point(metadata: os.stat_result) -> None:
    attributes = getattr(metadata, "st_file_attributes", 0)
    if stat.S_ISLNK(metadata.st_mode) or attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise KnowledgeDocumentError(
            "Reparse points and symbolic links are not allowed"
        )


def _assert_no_reparse_components(path: Path) -> None:
    absolute_path = Path(os.path.abspath(path))
    current = Path(absolute_path.anchor)
    for component in absolute_path.parts[1:]:
        current = current / component
        try:
            metadata = os.lstat(current)
        except OSError:
            raise KnowledgeDocumentError(
                "A path component could not be safely inspected"
            ) from None
        _reject_reparse_point(metadata)


def _assert_contained(root: Path, candidate: Path) -> None:
    try:
        candidate.relative_to(root)
    except ValueError:
        raise KnowledgeDocumentError(
            "Document path resolves outside the approved knowledge root"
        ) from None


def _windows_final_path(handle: int) -> Path:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_final_path = kernel32.GetFinalPathNameByHandleW
    get_final_path.argtypes = (
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    )
    get_final_path.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    length = get_final_path(handle, buffer, len(buffer), 0)
    if length == 0 or length >= len(buffer):
        raise OSError("Unable to determine the opened document path")

    final_path = buffer.value
    if final_path.startswith("\\\\?\\UNC\\"):
        final_path = "\\\\" + final_path[8:]
    elif final_path.startswith("\\\\?\\"):
        final_path = final_path[4:]
    return Path(final_path)


def _open_windows_file(path: Path) -> tuple[BinaryIO, Path]:
    from ctypes import wintypes
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    handle = create_file(
        str(path),
        0x80000000,
        0x00000001,
        None,
        3,
        0x00200000 | 0x08000000,
        None,
    )
    if handle == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), "Unable to safely open document")

    file_descriptor = -1
    try:
        final_path = _windows_final_path(handle)
        file_descriptor = msvcrt.open_osfhandle(
            handle, os.O_RDONLY | getattr(os, "O_BINARY", 0)
        )
        handle = None
        return os.fdopen(file_descriptor, "rb"), final_path
    except BaseException:
        if file_descriptor >= 0:
            os.close(file_descriptor)
        if handle is not None:
            close_handle(handle)
        raise


def _open_posix_file(root: Path, parts: tuple[str, ...]) -> tuple[BinaryIO, Path]:
    required = ("O_NOFOLLOW", "O_DIRECTORY")
    if any(not hasattr(os, flag) for flag in required) or (
        os.open not in os.supports_dir_fd
    ):
        raise KnowledgeDocumentError(
            "This platform cannot safely open knowledge documents"
        )

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_descriptor = -1
    current_descriptor = -1
    file_descriptor = -1
    try:
        root_descriptor = os.open(root, directory_flags)
        current_descriptor = root_descriptor
        for component in parts[:-1]:
            next_descriptor = os.open(
                component,
                directory_flags,
                dir_fd=current_descriptor,
            )
            if current_descriptor != root_descriptor:
                os.close(current_descriptor)
            current_descriptor = next_descriptor

        file_descriptor = os.open(
            parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=current_descriptor,
        )
        proc_path = Path(f"/proc/self/fd/{file_descriptor}")
        if proc_path.exists():
            final_path = Path(os.readlink(proc_path))
        else:
            final_path = root.joinpath(*parts).resolve(strict=True)
        stream = os.fdopen(file_descriptor, "rb")
        file_descriptor = -1
        return stream, final_path
    except OSError:
        raise KnowledgeDocumentError("Unable to safely open document") from None
    finally:
        if file_descriptor >= 0:
            os.close(file_descriptor)
        if current_descriptor >= 0 and current_descriptor != root_descriptor:
            os.close(current_descriptor)
        if root_descriptor >= 0:
            os.close(root_descriptor)


def _file_signature(metadata: os.stat_result) -> tuple[int, ...]:
    if not metadata.st_ino:
        raise KnowledgeDocumentError(
            "File identity cannot be verified on this filesystem"
        )
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        getattr(metadata, "st_file_attributes", 0),
    )


class _OpenedKnowledgeDocument:
    def __init__(self, root: Path, source_path: str):
        parts = _normalize_relative_parts(source_path)
        try:
            _assert_no_reparse_components(root)
            root_resolved = root.resolve(strict=True)
            if not root_resolved.is_dir():
                raise KnowledgeDocumentError("Knowledge root is not a directory")
            _assert_no_reparse_components(root_resolved)
        except OSError:
            raise KnowledgeDocumentError(
                "Knowledge root could not be safely resolved"
            ) from None

        candidate = root_resolved.joinpath(*parts)
        _assert_no_reparse_components(candidate)
        try:
            candidate_resolved = candidate.resolve(strict=True)
        except OSError:
            raise KnowledgeDocumentError(
                "Document does not exist in the knowledge root"
            ) from None
        _assert_contained(root_resolved, candidate_resolved)

        self.root = root_resolved
        self.candidate = candidate
        self.stream: BinaryIO | None = None
        try:
            try:
                if os.name == "nt":
                    self.stream, handle_path = _open_windows_file(candidate)
                else:
                    self.stream, handle_path = _open_posix_file(root_resolved, parts)
            except KnowledgeDocumentError:
                raise
            except OSError:
                raise KnowledgeDocumentError(
                    "Document could not be safely opened"
                ) from None

            try:
                opened_metadata = os.fstat(self.stream.fileno())
                path_metadata = os.lstat(candidate)
                final_path = handle_path.resolve(strict=True)
            except OSError:
                raise KnowledgeDocumentError(
                    "Document identity could not be safely verified"
                ) from None
            _reject_reparse_point(opened_metadata)
            if not stat.S_ISREG(opened_metadata.st_mode):
                raise KnowledgeDocumentError("Document must be a regular file")
            if opened_metadata.st_size > MAX_DOCUMENT_SIZE_BYTES:
                raise KnowledgeDocumentError(
                    "Document exceeds the 2,000,000-byte limit"
                )

            _assert_contained(root_resolved, final_path)
            self.final_path = final_path
            self.relative_path = unicodedata.normalize(
                "NFC", final_path.relative_to(root_resolved).as_posix()
            )
            if len(self.relative_path) > 1024:
                raise KnowledgeDocumentError(
                    "Document path exceeds the supported length"
                )
            self.source_key = self.relative_path
            self.media_type = (
                "text/plain"
                if Path(self.relative_path).suffix.casefold() == ".txt"
                else "text/markdown"
            )
            self._initial_signature = _file_signature(opened_metadata)
            self._initial_path_signature = _file_signature(path_metadata)
            if self._initial_signature != self._initial_path_signature:
                raise KnowledgeDocumentError(
                    "Document changed while it was being opened"
                )
            self.verify_stable()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> _OpenedKnowledgeDocument:
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def verify_stable(self) -> None:
        if self.stream is None:
            raise KnowledgeDocumentError("Document handle is no longer available")
        _assert_no_reparse_components(self.root)
        _assert_no_reparse_components(self.candidate)
        try:
            current_path = os.lstat(self.candidate)
            current_handle = os.fstat(self.stream.fileno())
            current_resolved = self.candidate.resolve(strict=True)
        except OSError:
            raise KnowledgeDocumentError("Document changed during ingestion") from None

        _reject_reparse_point(current_path)
        _reject_reparse_point(current_handle)
        _assert_contained(self.root, current_resolved)
        if (
            _file_signature(current_path) != self._initial_path_signature
            or _file_signature(current_handle) != self._initial_signature
            or _file_signature(current_path) != _file_signature(current_handle)
        ):
            raise KnowledgeDocumentError("Document changed during ingestion")

        if os.name == "nt":
            import msvcrt

            try:
                handle_path = _windows_final_path(
                    msvcrt.get_osfhandle(self.stream.fileno())
                ).resolve(strict=True)
            except OSError:
                raise KnowledgeDocumentError(
                    "Document identity changed during ingestion"
                ) from None
            if handle_path != self.final_path:
                raise KnowledgeDocumentError(
                    "Document identity changed during ingestion"
                )
            _assert_contained(self.root, handle_path)

    def read(self) -> KnowledgeDocumentInput:
        if self.stream is None:
            raise KnowledgeDocumentError("Document handle is no longer available")
        self.verify_stable()
        try:
            self.stream.seek(0)
            raw_bytes = self.stream.read(MAX_DOCUMENT_SIZE_BYTES + 1)
            if len(raw_bytes) > MAX_DOCUMENT_SIZE_BYTES:
                raise KnowledgeDocumentError(
                    "Document exceeds the 2,000,000-byte limit"
                )
            self.stream.seek(0)
            second_read = self.stream.read(MAX_DOCUMENT_SIZE_BYTES + 1)
        except OSError:
            raise KnowledgeDocumentError("Document could not be read safely") from None
        if raw_bytes != second_read:
            raise KnowledgeDocumentError("Document changed while it was being read")
        self.verify_stable()
        if not raw_bytes:
            raise KnowledgeDocumentError("Document is empty")

        encoding = "utf-8-sig" if raw_bytes.startswith(b"\xef\xbb\xbf") else "utf-8"
        try:
            text = raw_bytes.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            raise KnowledgeDocumentError(
                "Document must use valid UTF-8 encoding"
            ) from None
        normalized_text = unicodedata.normalize(
            "NFC", text.replace("\r\n", "\n").replace("\r", "\n")
        )
        if not normalized_text.strip():
            raise KnowledgeDocumentError("Document contains no text")

        return KnowledgeDocumentInput(
            source_key=self.source_key,
            relative_path=self.relative_path,
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
            byte_size=len(raw_bytes),
            media_type=self.media_type,
            encoding=encoding,
            normalization_version=TEXT_NORMALIZATION_VERSION,
            normalized_text=normalized_text,
        )


def ingest_knowledge_document(
    session: Session,
    knowledge_root: Path,
    source_path: str,
) -> KnowledgeIngestionSummary:
    with _OpenedKnowledgeDocument(knowledge_root, source_path) as document:
        payload = document.read()
        return persist_knowledge_document(
            session,
            payload,
            verify_source_stable=document.verify_stable,
        )
