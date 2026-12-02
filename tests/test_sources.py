import hashlib
import urllib.request

import pytest

from customer_support_intelligence.data import sources
from customer_support_intelligence.data.sources import download_banking77


class FakeResponse:
    def __init__(self, chunks, headers=None):
        self.chunks = iter(chunks)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self, _size=-1):
        chunk = next(self.chunks, b"")
        if isinstance(chunk, Exception):
            raise chunk
        return chunk


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def fake_urlopen_for(payloads):
    def fake_urlopen(request, timeout):
        assert timeout == 30
        split = "train" if request.full_url.endswith("/train.csv") else "test"
        payload = payloads[split]
        if isinstance(payload, Exception):
            raise payload
        chunks, headers = payload
        return FakeResponse(chunks, headers)

    return fake_urlopen


def test_download_verifies_pinned_hashes_and_reuses_valid_files(tmp_path, monkeypatch):
    payloads = {
        "train": ([b"trusted train"], {"Content-Length": "13"}),
        "test": ([b"trusted test"], {"Content-Length": "12"}),
    }
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_for(payloads))
    monkeypatch.setattr(
        sources,
        "BANKING77_FILE_SHA256",
        {"train": digest(b"trusted train"), "test": digest(b"trusted test")},
    )

    downloaded = download_banking77(tmp_path)
    assert downloaded.train_path.read_bytes() == b"trusted train"
    assert downloaded.test_path.read_bytes() == b"trusted test"
    assert downloaded.provenance.train_checksum == digest(b"trusted train")

    def unexpected_network_access(*_args, **_kwargs):
        raise AssertionError("valid cached files should not be downloaded again")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_network_access)
    second = download_banking77(tmp_path)
    assert second.provenance.checksum == downloaded.provenance.checksum


def test_checksum_mismatch_does_not_create_a_file(tmp_path, monkeypatch):
    expected = {"train": digest(b"trusted train"), "test": digest(b"trusted test")}
    monkeypatch.setattr(sources, "BANKING77_FILE_SHA256", expected)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        fake_urlopen_for(
            {
                "train": ([b"wrong content"], {"Content-Length": "13"}),
                "test": ([b"trusted test"], {"Content-Length": "12"}),
            }
        ),
    )

    with pytest.raises(ValueError, match="failed its pinned SHA-256"):
        download_banking77(tmp_path)

    assert not (tmp_path / "train.csv").exists()
    assert not list(tmp_path.glob("*.download"))
    assert not list(tmp_path.glob(".*.download"))


def test_mismatched_existing_file_is_not_overwritten(tmp_path, monkeypatch):
    destination = tmp_path / "train.csv"
    destination.write_bytes(b"existing content")
    monkeypatch.setattr(
        sources,
        "BANKING77_FILE_SHA256",
        {"train": digest(b"trusted train"), "test": digest(b"trusted test")},
    )

    with pytest.raises(ValueError, match="Existing Banking77 train file"):
        download_banking77(tmp_path)

    assert destination.read_bytes() == b"existing content"
    assert not list(tmp_path.glob(".*.download"))


def test_partial_download_cleans_temporary_file_and_preserves_cached_split(
    tmp_path, monkeypatch
):
    trusted_train = b"trusted train"
    trusted_test = b"trusted test"
    (tmp_path / "train.csv").write_bytes(trusted_train)
    monkeypatch.setattr(
        sources,
        "BANKING77_FILE_SHA256",
        {"train": digest(trusted_train), "test": digest(trusted_test)},
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        fake_urlopen_for(
            {
                "train": ([], {"Content-Length": "0"}),
                "test": (
                    [b"partial", OSError("connection interrupted")],
                    {"Content-Length": str(len(trusted_test))},
                ),
            }
        ),
    )

    with pytest.raises(OSError, match="connection interrupted"):
        download_banking77(tmp_path)

    assert (tmp_path / "train.csv").read_bytes() == trusted_train
    assert not (tmp_path / "test.csv").exists()
    assert not list(tmp_path.glob(".*.download"))


def test_oversized_download_is_rejected_and_cleaned_up(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "MAX_DATASET_FILE_BYTES", 4)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        fake_urlopen_for(
            {
                "train": ([b"12345"], {"Content-Length": "5"}),
                "test": ([b""], {"Content-Length": "0"}),
            }
        ),
    )

    with pytest.raises(ValueError, match="exceeds the size limit"):
        download_banking77(tmp_path)

    assert not (tmp_path / "train.csv").exists()
    assert not list(tmp_path.glob(".*.download"))


def test_provenance_rejects_unexpected_bytes_and_revision(tmp_path, monkeypatch):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_bytes(b"not pinned")
    test.write_bytes(b"not pinned")
    monkeypatch.setattr(
        sources,
        "BANKING77_FILE_SHA256",
        {"train": digest(b"expected train"), "test": digest(b"expected test")},
    )

    with pytest.raises(ValueError, match="pinned SHA-256"):
        sources.provenance_for_files(
            train,
            test,
            sources.BANKING77_REVISION,
            sources.BANKING77_REPOSITORY_URL,
        )
    with pytest.raises(ValueError, match="pinned upstream revision"):
        sources.provenance_for_files(
            train,
            test,
            "other-revision",
            sources.BANKING77_REPOSITORY_URL,
        )

