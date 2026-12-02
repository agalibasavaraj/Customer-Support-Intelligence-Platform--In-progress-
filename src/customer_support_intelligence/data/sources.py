from __future__ import annotations

import hashlib
import hmac
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


BANKING77_REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BANKING77_REPOSITORY_URL = (
    "https://github.com/PolyAI-LDN/task-specific-datasets/"
    f"tree/{BANKING77_REVISION}/banking_data"
)
BANKING77_FILE_SHA256 = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
MAX_DATASET_FILE_BYTES = 2_000_000
_RAW_FILE_URLS = {
    "train": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
        f"{BANKING77_REVISION}/banking_data/train.csv"
    ),
    "test": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
        f"{BANKING77_REVISION}/banking_data/test.csv"
    ),
}


@dataclass(frozen=True)
class DatasetProvenance:
    dataset_name: str
    revision: str
    source_url: str
    checksum: str
    train_checksum: str
    test_checksum: str


@dataclass(frozen=True)
class DatasetFiles:
    train_path: Path
    test_path: Path
    provenance: DatasetProvenance


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_checksum(train_checksum: str, test_checksum: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"train:{train_checksum}\n".encode("ascii"))
    digest.update(f"test:{test_checksum}\n".encode("ascii"))
    return digest.hexdigest()


def provenance_for_files(
    train_path: Path,
    test_path: Path,
    revision: str,
    source_url: str,
) -> DatasetProvenance:
    if revision != BANKING77_REVISION or source_url != BANKING77_REPOSITORY_URL:
        raise ValueError("Banking77 provenance must use the pinned upstream revision and URL")
    train_checksum = sha256_file(train_path)
    test_checksum = sha256_file(test_path)
    if not hmac.compare_digest(train_checksum, BANKING77_FILE_SHA256["train"]):
        raise ValueError("Banking77 training file does not match the pinned SHA-256")
    if not hmac.compare_digest(test_checksum, BANKING77_FILE_SHA256["test"]):
        raise ValueError("Banking77 test file does not match the pinned SHA-256")
    return DatasetProvenance(
        dataset_name="Banking77",
        revision=revision,
        source_url=source_url,
        checksum=_combined_checksum(train_checksum, test_checksum),
        train_checksum=train_checksum,
        test_checksum=test_checksum,
    )


def download_banking77(directory: Path) -> DatasetFiles:
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, url in _RAW_FILE_URLS.items():
        destination = directory / f"{split}.csv"
        expected_checksum = BANKING77_FILE_SHA256[split]
        if destination.is_symlink():
            raise ValueError(f"Refusing to use a symbolic link as a raw data file: {destination}")
        if destination.exists():
            if not hmac.compare_digest(sha256_file(destination), expected_checksum):
                raise ValueError(
                    f"Existing Banking77 {split} file does not match the pinned SHA-256: "
                    f"{destination}"
                )
            paths[split] = destination
            continue

        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{split}.",
                suffix=".download",
                dir=directory,
                delete=False,
            ) as target:
                temporary = Path(target.name)
                total_bytes = 0
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "customer-support-intelligence/0.1"},
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    content_length = response.headers.get("Content-Length")
                    expected_length: int | None = None
                    if content_length is not None:
                        try:
                            expected_length = int(content_length)
                        except ValueError as exc:
                            raise ValueError(
                                f"Invalid Content-Length for Banking77 {split} file"
                            ) from exc
                        if expected_length < 0 or expected_length > MAX_DATASET_FILE_BYTES:
                            raise ValueError(
                                f"Banking77 {split} download exceeds the size limit"
                            )
                    while True:
                        chunk = response.read(64 * 1024)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_DATASET_FILE_BYTES:
                            raise ValueError(
                                f"Banking77 {split} download exceeds the size limit"
                            )
                        target.write(chunk)
                    if expected_length is not None and total_bytes != expected_length:
                        raise OSError(
                            f"Incomplete Banking77 {split} download: "
                            f"expected {expected_length} bytes, received {total_bytes}"
                        )
                target.flush()
                os.fsync(target.fileno())

            actual_checksum = sha256_file(temporary)
            if not hmac.compare_digest(actual_checksum, expected_checksum):
                raise ValueError(
                    f"Banking77 {split} download failed its pinned SHA-256 check"
                )
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if destination.is_symlink():
                    raise ValueError(
                        f"Refusing to use a symbolic link as a raw data file: {destination}"
                    )
                if not hmac.compare_digest(
                    sha256_file(destination), expected_checksum
                ):
                    raise ValueError(
                        f"Concurrent Banking77 file does not match the pinned SHA-256: "
                        f"{destination}"
                    )
            paths[split] = destination
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    provenance = provenance_for_files(
        paths["train"],
        paths["test"],
        revision=BANKING77_REVISION,
        source_url=BANKING77_REPOSITORY_URL,
    )
    return DatasetFiles(paths["train"], paths["test"], provenance)


def load_banking77(train_path: Path, test_path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split, path in (("train", train_path), ("test", test_path)):
        source = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
        expected = {"text", "category"}
        actual = set(source.columns)
        if actual != expected:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            raise ValueError(
                f"{path} has invalid CSV columns; missing={missing}, "
                f"unexpected={unexpected}"
            )
        frame = source.loc[:, ["text", "category"]].rename(
            columns={"text": "utterance", "category": "intent"}
        )
        frame["split"] = split
        frame["source_row"] = range(len(frame))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)

