# Customer Support Intelligence — Phase 1 and Knowledge Ingestion M1

Phase 1 ingests the official Banking77 train/test CSV files, validates and
cleans utterances without changing their source text, persists them to SQLite,
and trains a reproducible TF-IDF + Logistic Regression classifier. It does not
include an API, embeddings, vector search, RAG, or LLM integration.

## Requirements

- Windows (or another supported platform)
- Python 3.11

From `C:\Projects\customer-support-intelligence`, create and activate a local
virtual environment, then install the project:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
uv sync --locked --extra dev
```

`uv.lock` pins the resolved dependency graph. `uv sync` installs into the
project-local `.venv`; no global Python packages are needed. `.env.example`
contains only safe local defaults and is not loaded automatically. Put
credentials only in an untracked local environment file or process environment.

Before creating commits, scan the working directory for secrets:

```powershell
gitleaks dir --redact .
```

Install Gitleaks using its official distribution instructions; it is not a
Python project dependency. Review findings before committing.

## Reproduce the pipeline

Apply the versioned schema migration, download the source files from the pinned
upstream commit, and ingest them:

```powershell
alembic upgrade head
csi ingest
```

## Knowledge document ingestion (M1)

Place one `.txt` or `.md` file at a time under
`data/raw/knowledge_base/`, then pass its relative path to the CLI:

```powershell
New-Item -ItemType Directory -Force data\raw\knowledge_base
csi ingest-document cards\card_blocked.md
```

Ingestion leaves source files unchanged, accepts strict UTF-8 (with or without
a UTF-8 BOM), and rejects empty files, unsupported extensions, files over
2,000,000 bytes, paths outside the knowledge root, and symlinks/reparse points.
The `knowledge_documents` table tracks source identity; each changed version is
appended to `knowledge_document_revisions`. Re-ingesting the current content
returns its existing revision without creating another one. A failed
transaction leaves prior revisions intact.

The stored SHA-256 is calculated from original file bytes. Extracted text is
stored separately with Unicode NFC normalization and LF line endings, preserving
paragraph and heading boundaries. Source-key rules are: `/` and `\` input
separators resolve to the same canonical relative path; Unicode is normalized
to NFC; case is preserved rather than blindly lowercased. On Windows, the key
uses the canonical path returned for the opened file, so case aliases on
case-insensitive filesystems resolve to the same source while case-sensitive
directories can retain distinct names.

The CLI opens files without following a final reparse point, rejects reparse
points in path components, checks resolved-root containment, and rechecks file
identity and metadata around reading and before committing. Windows opens deny
concurrent write/delete sharing while the file is being ingested. SQLite uses
an immediate write transaction to serialize revision allocation; database
uniqueness constraints prevent duplicate revision numbers on other supported
SQLAlchemy backends.

## Document chunking (M2.1)

The pure-Python chunker accepts normalized document text plus its document ID,
revision ID, source path, and media type. Markdown chunks retain heading
breadcrumbs parsed from ATX and Setext headings; heading-like lines inside
fenced code are content. Plain-text files are split at paragraph boundaries
without inferred headings. Chunks are deterministic and carry stable ordering
and revision-specific SHA-256 IDs. This stage does not persist chunks or
generate embeddings. Repeated text at distinct source positions is retained as
separate ordered windows rather than removed by content-based deduplication,
so overlap context and source occurrences are not silently lost.

Chunk size and overlap are **character limits, not token limits**. The default
maximum is 2,000 Unicode code points and the default overlap is 200 characters;
configuration can lower these values but cannot exceed either limit. The
maximum applies to each chunk's text (`DocumentChunk.text`); heading
breadcrumbs are separate provenance metadata. Overlap is kept within a
Markdown section, capped by source-window length for shorter chunks to ensure
forward progress, and omitted when no safe whitespace boundary exists. Chunk
records do not include source offsets, so repeated text can make a visible
suffix/prefix match appear longer than the actual positional overlap. Adding
offsets is deferred to a future provenance enhancement. Model token limits will
need separate handling when embeddings are introduced.

Train from the official training split only. Training creates a stratified
validation split from that training data and records its seed and configuration:

```powershell
csi train --model-version 1.0.1
```

Review the validation metrics, then evaluate the frozen model on the official
test split only for final evaluation:

```powershell
csi evaluate --split test --final-evaluation
```

To evaluate validation results again, use `csi evaluate --split validation`.
The official test split is never supplied to training or used to select model
configuration.

Run the local tests without downloading Banking77:

```powershell
python -m pytest
```

Useful commands:

```powershell
csi download
csi ingest
csi train --model-version 1.0.1 --random-state 42
csi evaluate --split validation
csi evaluate --split test --final-evaluation
csi predict --model-version 1.0.1 --text "I lost my bank card"
```

Use a new model version when retraining; existing versions are never overwritten.
Legacy artifacts without a SHA-256 manifest are rejected and must not be loaded.

The database URL can be overridden with `CSI_DATABASE_URL`. By default, the
SQLite database is `data/customer_support.db`; downloaded source files are
stored in `data/raw/banking77/`, and model artifacts are written to `models/`.
These generated data and model files are ignored by Git.

## Dataset provenance and validation

The data source is the `banking_data/train.csv` and `banking_data/test.csv`
files in `PolyAI-LDN/task-specific-datasets`, pinned to commit
`57ec275d8078af65b7731c2a98be812d844a6d6b`. The source URL and SHA-256 for
each original CSV and the combined dataset checksum are recorded with the
dataset in SQLite. The commit-pinned URLs make the source revision explicit;
checksums are computed from the downloaded bytes.

Original text and labels are stored unchanged. A normalized `cleaned_text`
value is stored separately. Ingestion validates both splits before writing;
any missing columns, invalid labels/splits, or null/blank utterances raise a
validation error with row details and prevent partial ingestion. Re-running
ingestion of the same checksum is idempotent.

## Model reproducibility

Each artifact contains the complete fitted scikit-learn `Pipeline` (TF-IDF
vectorizer and Logistic Regression classifier), training metadata, and a
sidecar SHA-256 manifest. The manifest detects artifact changes only while the
manifest itself remains trusted; SHA-256 alone does not establish authenticity
if an attacker can replace both files. **Never load joblib artifacts from
untrusted sources:** joblib uses Python serialization and loading a malicious
artifact can execute code.

Model versions must use `MAJOR.MINOR.PATCH` with an optional prerelease suffix.
Artifacts are loaded only by model version from the managed `models/` directory.
Metadata records the dataset revision/checksum, split seed and indices, full
training configuration, runtime Python/NumPy/pandas/joblib/SciPy/scikit-learn
versions, and validation metrics. Training-run configuration and evaluation
results are also stored in the database. Each evaluation writes the full
classification report and confusion matrix to
`models\<model_version>.<split>.run-<run_id>.json`; terminal output stays
limited to aggregate metrics. Features remain sparse; TF-IDF uses `float32`
values and a bounded vocabulary by default.

## BGE embedding integration

The optional M2.2.2 embedding integration uses `BAAI/bge-small-en-v1.5` through
FastEmbed. Normal imports and application startup do not load or download the
model. Chunking uses the same tokenizer instance as FastEmbed inference, and
embedded text is rejected if its count exceeds the 450-token chunk limit.

Run the model smoke test to verify tokenizer settings, actual inference input IDs,
artifact fingerprints, and embedding output. By default it is cache-only:

```powershell
uv run --extra dev python -m customer_support_intelligence.rag.verify_bge_model
```

The stable default cache is `%LOCALAPPDATA%\fastembed\cache` on Windows and
`~/.cache/fastembed` on other platforms (or `$XDG_CACHE_HOME/fastembed` when
`XDG_CACHE_HOME` is set). `FASTEMBED_CACHE_PATH` overrides that default, and an
explicit `--cache-dir`/`cache_dir` takes precedence over the environment variable.
The model loader is pinned to one verified Hugging Face snapshot revision and
rejects missing or mismatched model/tokenizer SHA-256 fingerprints. Downloads
are disabled by default and occur only when `allow_download=True` is explicitly
passed (the smoke utility exposes this as `--download`).

The encoder uses CPU execution, one ONNX thread, and a conservative batch size
of 8 by default. `FastEmbedTextEncoder.persist_chunks(...)` embeds bounded
batches and connects them to `persist_chunk_embeddings(...)`; it does not
duplicate the existing transaction, idempotency, or conflict-validation logic.
Each batch is a separate repository call and transaction. If a later batch
fails, earlier successful batches remain committed; the operation is not
all-or-nothing across the complete input. The adapter tests mock repository
calls, while a separate offline SQLite integration test verifies this
per-batch commit behavior.

## Embedding persistence

Apply the schema migration with `alembic upgrade head`. The persistence schema
stores revision-linked chunks in `knowledge_chunks`, immutable model metadata in
`embedding_models`, and chunk/model pairs in `chunk_embeddings`. Model identity
includes the exact model revision, FastEmbed version, and separate model and
tokenizer artifact-manifest SHA-256 fingerprints. Records also retain embedding
dimension, vector format, and canonical configuration. Embeddings are stored as
little-endian `float32` bytes with a SHA-256 digest. The schema does not add
vector search or retrieval.

Persistence accepts `DocumentChunk` instances only when `token_count` is a
positive integer; chunks with `token_count=None` are rejected rather than
zero-filled. The repository validates the count but cannot establish which
tokenizer produced it, so callers must supply counts from the intended tokenizer.
Each repository batch writes its model record, chunks, and embeddings in one
transaction. On SQLite, identical concurrent writes serialize: both callers
normally succeed, with one inserting and the other returning the existing
records. If a SQLite lock or uniqueness race prevents completion, the repository
raises `ConcurrentEmbeddingWriteError` so the caller can retry.

## Persisted embedding reads (M2.3.1)

`load_embeddings_for_model(session, *, model_id)` reads all stored embeddings
for exactly the supplied model ID in one database read transaction. It returns
`StoredChunkEmbedding` records with decoded little-endian `float32` vectors,
chunk text and ID, document and revision IDs, source path, and heading metadata.
Call it with a fresh, idle SQLAlchemy session; like the existing repository
methods, it owns the transaction and cannot be nested inside an active session
transaction.
An existing model with no embeddings returns an empty tuple; an unknown model ID
raises `LookupError`. Invalid vector digests, byte lengths, dimensions, or
provenance raise `StoredEmbeddingIntegrityError`. This read operation does not
encode queries, rank results, or perform candidate filtering.

## Similarity ranking (M2.3.2)

Pass the query vector and results from `load_embeddings_for_model(...)` to
`rank_similar_chunks(...)` in
`customer_support_intelligence.rag.similarity` to rank the retrieved chunks by
cosine similarity. Ranking preserves each stored chunk and its provenance.
`top_k` defaults to 5; zero returns no results. Equal scores are ordered by
chunk ID. Zero-magnitude vectors receive a finite score of `0.0`; invalid,
non-finite, or dimension-mismatched vectors are rejected. Candidate records
must come from one embedding model; this function does not encode queries or
access the database itself.

For database-backed ranking, call `retrieve_similar_chunks(session, ...)` in
`customer_support_intelligence.rag.retrieval` with the selected `model_id` and
an already available query vector. It loads only that model's stored embeddings
and returns the ranker's scored chunk records with their provenance. The
session must be fresh and idle; an unknown model raises `LookupError`, while a
known model with no embeddings returns an empty tuple.

## In-memory retrieval evaluation (M2.3.4)

`evaluate_in_memory(...)` in `customer_support_intelligence.rag.evaluation`
accepts explicitly fictional documents, exhaustively judged synthetic queries,
and an injected text embedder. It computes macro Precision@K, Recall@K, and
MRR@K over answerable queries; for queries judged to have no relevant chunk, it
reports result-presence and top-similarity diagnostics separately, without
claiming the ranker can abstain. Precision@K divides by K (including missing
result slots), Recall@K divides by the exhaustive relevant-chunk count, and
queries with no relevant chunks do not enter answerable metric averages.

The fictional-data notice is display metadata on temporary chunk records and
is included in the corpus and judgment fingerprints; it is not sent to the
embedder. The evaluator itself does not load a model, open a database, write
files, or persist embeddings. An injected embedder may have external side
effects, so callers are responsible for its configuration and behavior.
Callers must also record its model name, revision, and embedding-library
version. Synthetic chunk character counts include the notice;
`token_count=0` means token counts are unmeasured in this evaluation path.
Zero vectors are allowed and receive similarity `0.0`, matching the shared
ranker's contract.

This first evaluation uses a shared text-embedding method for queries and
documents; it does not establish whether query-specific preprocessing would
improve retrieval. No acceptance threshold is defined. Synthetic results are
not evidence of production banking-policy retrieval quality and must never be
treated as approved banking knowledge.
