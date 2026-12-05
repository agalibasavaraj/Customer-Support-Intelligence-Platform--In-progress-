diff --git a/README.md b/README.md
index f275e0b..19bb75c 100644
--- a/README.md
+++ b/README.md
@@ -181,3 +181,41 @@ classification report and confusion matrix to
 limited to aggregate metrics. Features remain sparse; TF-IDF uses `float32`
 values and a bounded vocabulary by default.
 
+## BGE embedding integration
+
+The optional M2.2.2 embedding integration uses `BAAI/bge-small-en-v1.5` through
+FastEmbed. Normal imports and application startup do not load or download the
+model. Chunking uses the same tokenizer instance as FastEmbed inference, and
+embedded text is rejected if its count exceeds the 450-token chunk limit.
+
+Run the model smoke test explicitly to download the model into FastEmbed's local
+cache and verify tokenizer settings, actual inference input IDs, and output
+dimensions:
+
+```powershell
+uv run --extra dev python -m customer_support_intelligence.rag.verify_bge_model --download
+```
+
+Omit `--download` to require an existing local model cache. This stage does not
+persist embeddings.
+
+## Embedding persistence
+
+Apply the schema migration with `alembic upgrade head`. The persistence schema
+stores revision-linked chunks in `knowledge_chunks`, immutable model metadata in
+`embedding_models`, and chunk/model pairs in `chunk_embeddings`. Model identity
+includes the exact model revision, FastEmbed version, and separate model and
+tokenizer artifact-manifest SHA-256 fingerprints. Records also retain embedding
+dimension, vector format, and canonical configuration. Embeddings are stored as
+little-endian `float32` bytes with a SHA-256 digest. The schema does not add
+vector search or retrieval.
+
+Persistence accepts `DocumentChunk` instances only when `token_count` is a
+positive integer; chunks with `token_count=None` are rejected rather than
+zero-filled. The repository validates the count but cannot establish which
+tokenizer produced it, so callers must supply counts from the intended tokenizer.
+Each repository batch writes its model record, chunks, and embeddings in one
+transaction. On SQLite, identical concurrent writes serialize: both callers
+normally succeed, with one inserting and the other returning the existing
+records. If a SQLite lock or uniqueness race prevents completion, the repository
+raises `ConcurrentEmbeddingWriteError` so the caller can retry.
