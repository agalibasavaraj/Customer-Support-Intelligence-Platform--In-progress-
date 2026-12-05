from dataclasses import replace

import numpy as np
import pytest

from customer_support_intelligence.db.embedding_repositories import (
    StoredChunkEmbedding,
)
from customer_support_intelligence.rag.similarity import rank_similar_chunks


def _stored(chunk_id, vector, *, model_id=1):
    values = np.asarray(vector, dtype=np.float32)
    return StoredChunkEmbedding(
        model_id=model_id,
        chunk_id=chunk_id,
        document_id=1,
        revision_id=1,
        source_path="guides/cards.md",
        heading_breadcrumb=None,
        chunk_index=0,
        text=f"Content for {chunk_id}",
        character_count=len(f"Content for {chunk_id}"),
        token_count=4,
        vector=values,
    )


def test_cosine_similarity_and_descending_ranking():
    candidates = (
        _stored("opposite", [-1.0, 0.0]),
        _stored("diagonal", [1.0, 1.0]),
        _stored("match", [2.0, 0.0]),
    )

    ranked = rank_similar_chunks([1.0, 0.0], candidates)

    assert [item.embedding.chunk_id for item in ranked] == [
        "match",
        "diagonal",
        "opposite",
    ]
    assert [item.similarity for item in ranked] == pytest.approx(
        [1.0, 1 / np.sqrt(2), -1.0]
    )
    assert all(item.embedding.text.startswith("Content for") for item in ranked)


@pytest.mark.parametrize(
    ("top_k", "expected"),
    [(0, []), (1, ["a"]), (3, ["a", "b"]), (10, ["a", "b"])],
)
def test_top_k_boundaries(top_k, expected):
    candidates = [_stored("b", [0.0, 1.0]), _stored("a", [1.0, 0.0])]

    ranked = rank_similar_chunks([1.0, 0.0], candidates, top_k=top_k)

    assert [item.embedding.chunk_id for item in ranked] == expected


@pytest.mark.parametrize("top_k", [-1, True, False, 1.0, "2"])
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="top_k"):
        rank_similar_chunks([1.0], [], top_k=top_k)


def test_equal_scores_are_broken_by_chunk_id_independent_of_input_order():
    candidates = [_stored("z", [0.0, 1.0]), _stored("a", [0.0, -1.0])]

    ranked = rank_similar_chunks([1.0, 0.0], candidates)

    assert [item.embedding.chunk_id for item in ranked] == ["a", "z"]
    assert [item.similarity for item in ranked] == [0.0, 0.0]


def test_empty_candidates_return_empty_tuple():
    assert rank_similar_chunks([1.0, 0.0], []) == ()


@pytest.mark.parametrize(
    ("query", "candidate", "message"),
    [
        ([1.0], [1.0, 0.0], "same dimension"),
        ([np.nan, 0.0], [1.0, 0.0], "query_embedding"),
        ([np.inf, 0.0], [1.0, 0.0], "query_embedding"),
        ([1.0, 0.0], [np.nan, 0.0], "candidate vector"),
        ([1.0, 0.0], [np.inf, 0.0], "candidate vector"),
    ],
)
def test_invalid_vector_dimensions_and_values_are_rejected(query, candidate, message):
    with pytest.raises(ValueError, match=message):
        rank_similar_chunks(query, [_stored("candidate", candidate)])


@pytest.mark.parametrize(
    "query",
    [[], [True, False], ["1", "0"], [[1.0, 0.0]]],
)
def test_invalid_query_vector_shape_or_type_is_rejected(query):
    with pytest.raises(ValueError, match="query_embedding"):
        rank_similar_chunks(query, [])


def test_zero_magnitude_vectors_receive_finite_zero_similarity():
    candidates = [
        _stored("zero-candidate", [0.0, 0.0]),
        _stored("positive", [1.0, 0.0]),
    ]

    ranked = rank_similar_chunks([0.0, 0.0], candidates)

    assert [item.embedding.chunk_id for item in ranked] == [
        "positive",
        "zero-candidate",
    ]
    assert [item.similarity for item in ranked] == [0.0, 0.0]
    assert all(np.isfinite(item.similarity) for item in ranked)


def test_candidates_from_different_models_are_rejected():
    candidates = [
        _stored("first", [1.0, 0.0], model_id=1),
        _stored("second", [0.0, 1.0], model_id=2),
    ]

    with pytest.raises(ValueError, match="one embedding model"):
        rank_similar_chunks([1.0, 0.0], candidates)


def test_duplicate_candidate_chunk_ids_are_rejected():
    candidates = [
        _stored("duplicate", [1.0, 0.0]),
        _stored("duplicate", [0.0, 1.0]),
    ]

    with pytest.raises(ValueError, match="chunk_ids must be unique"):
        rank_similar_chunks([1.0, 0.0], candidates)


def test_candidate_vector_dimension_is_validated_when_top_k_is_zero():
    candidate = replace(_stored("wrong-dimension", [1.0]), vector=np.asarray([1.0]))

    with pytest.raises(ValueError, match="same dimension"):
        rank_similar_chunks([1.0, 0.0], [candidate], top_k=0)
