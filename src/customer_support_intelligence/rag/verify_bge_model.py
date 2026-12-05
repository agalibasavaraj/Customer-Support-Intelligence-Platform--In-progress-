"""Explicit smoke test for the actual BGE tokenizer and inference path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from customer_support_intelligence.rag.chunking import (
    MAX_CHUNK_TOKENS,
    MAX_OVERLAP_TOKENS,
    ChunkingConfig,
    chunk_document,
)
from customer_support_intelligence.rag.embeddings import load_bge_encoder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify BGE tokenizer settings and CPU embedding output."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="allow FastEmbed to download BAAI/bge-small-en-v1.5 if it is not cached",
    )
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()

    encoder = load_bge_encoder(
        allow_download=args.download,
        cache_dir=args.cache_dir,
    )
    tokenizer = encoder.tokenizer
    inference_model = encoder.model.model
    if inference_model.tokenizer is not tokenizer.native_tokenizer:
        raise RuntimeError(
            "Chunking and inference are not sharing one tokenizer instance"
        )

    sample = "My card payment was declined at the store."
    sample_encoding = tokenizer.encode(sample)
    active_tokens = sum(sample_encoding.attention_mask)
    cls_id = tokenizer.native_tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.native_tokenizer.token_to_id("[SEP]")
    special_ids = [
        token_id
        for token_id, special in zip(
            sample_encoding.ids,
            sample_encoding.special_tokens_mask,
        )
        if special
    ]
    if (
        cls_id is None
        or sep_id is None
        or sample_encoding.special_tokens_mask[0] != 1
        or sample_encoding.special_tokens_mask[-1] != 1
        or special_ids != [cls_id, sep_id]
    ):
        raise RuntimeError("BGE special-token layout differed from [CLS] text [SEP]")
    if tokenizer.native_tokenizer.truncation["direction"].lower() != "right":
        raise RuntimeError("BGE tokenizer is not configured for right-side truncation")
    if encoder.model.token_count(sample) != active_tokens:
        raise RuntimeError(
            "FastEmbed token_count disagrees with the inference tokenizer"
        )

    sample_context = inference_model.onnx_embed([sample])
    if sample_context.input_ids.tolist() != [sample_encoding.ids]:
        raise RuntimeError("BGE inference input IDs differ from the shared tokenizer")

    long_text = "support account payment " * (tokenizer.max_length * 2)
    long_encoding = tokenizer.encode(long_text)
    long_active_tokens = sum(long_encoding.attention_mask)
    if long_active_tokens != tokenizer.max_length:
        raise RuntimeError(
            "BGE tokenizer did not truncate to its configured context limit"
        )
    if encoder.model.token_count(long_text) != long_active_tokens:
        raise RuntimeError("FastEmbed token_count disagrees on truncated input")
    long_context = inference_model.onnx_embed([long_text])
    if long_context.input_ids.tolist() != [long_encoding.ids]:
        raise RuntimeError("BGE inference truncation differs from the shared tokenizer")

    source_text = (
        "The card payment was declined after the account balance changed. " * 64
    )
    chunks = chunk_document(
        document_id=1,
        revision_id=1,
        source_path="smoke-test.txt",
        text=source_text,
        media_type="text/plain",
        config=ChunkingConfig(
            max_tokens=MAX_CHUNK_TOKENS,
            overlap_tokens=MAX_OVERLAP_TOKENS,
        ),
        tokenizer=tokenizer,
    )
    if len(chunks) < 2:
        raise RuntimeError("Smoke-test input did not exercise multiple chunks")
    if any(
        chunk.token_count is None or chunk.token_count > MAX_CHUNK_TOKENS
        for chunk in chunks
    ):
        raise RuntimeError("Chunking exceeded the embedding token limit")

    vectors = encoder.embed_texts([chunk.text for chunk in chunks])
    report = {
        "model": encoder.model.model_name,
        "model_repository": encoder.manifest.repository,
        "model_revision": encoder.manifest.revision,
        "model_manifest_sha256": encoder.manifest.model_manifest_sha256,
        "tokenizer_manifest_sha256": encoder.manifest.tokenizer_manifest_sha256,
        "model_artifact_sha256": encoder.manifest.model_artifact.sha256,
        "tokenizer_artifact_sha256": encoder.manifest.tokenizer_artifact.sha256,
        "cache_location": str(encoder.cache_dir),
        "batch_size": encoder.batch_size,
        "fastembed_version": encoder.manifest.fastembed_version,
        "tokenizer_context_limit": tokenizer.max_length,
        "special_token_ids": special_ids,
        "sample_active_tokens_including_specials": active_tokens,
        "long_input_active_tokens_after_truncation": long_active_tokens,
        "inference_input_ids_match_shared_tokenizer": True,
        "chunks_embedded": len(chunks),
        "embedding_shape": list(vectors.shape),
        "embedding_values_finite": bool(np.isfinite(vectors).all()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
