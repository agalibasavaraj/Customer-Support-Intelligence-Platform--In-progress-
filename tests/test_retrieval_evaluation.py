import numpy as np
import pytest

from customer_support_intelligence.rag import evaluation as evaluation_module
from customer_support_intelligence.rag.evaluation import (
    SYNTHETIC_NOTICE,
    SyntheticEvaluationDocument,
    SyntheticEvaluationQuery,
    evaluate_in_memory,
)


class FixtureEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.received_texts = None

    def embed_texts(self, texts):
        self.received_texts = tuple(texts)
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


class ConstantEmbedder:
    def embed_texts(self, texts):
        return np.tile(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            (len(texts), 1),
        )


def test_evaluates_answerable_and_unanswerable_queries_in_memory():
    documents = (
        SyntheticEvaluationDocument(
            "card-fiction",
            "Imaginary card control: violet.",
        ),
        SyntheticEvaluationDocument(
            "transfer-fiction",
            "Imaginary transfer tag: silver.",
        ),
        SyntheticEvaluationDocument(
            "purchase-fiction",
            "Imaginary purchase label: amber.",
        ),
    )
    queries = (
        SyntheticEvaluationQuery(
            "card-query",
            "Which fictional card control is violet?",
            ("card-fiction",),
            True,
        ),
        SyntheticEvaluationQuery(
            "transfer-query",
            "What is the imaginary transfer tag?",
            ("transfer-fiction",),
            True,
        ),
        SyntheticEvaluationQuery(
            "unanswerable-query",
            "What is the imaginary bank's fictional mortgage rate?",
            (),
            True,
        ),
    )
    embedder = FixtureEmbedder(
        {
            documents[0].text: [1.0, 0.0],
            documents[1].text: [0.8, 0.6],
            documents[2].text: [0.0, 1.0],
            queries[0].text: [1.0, 0.0],
            queries[1].text: [0.8, 0.6],
            queries[2].text: [-1.0, 0.0],
        }
    )

    report = evaluate_in_memory(
        documents,
        queries,
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
        top_k=1,
    )

    assert embedder.received_texts == tuple(
        [document.text for document in documents]
        + [query.text for query in queries]
    )
    assert report.query_count == 3
    assert report.answerable_query_count == 2
    assert report.unanswerable_query_count == 1
    assert report.mean_precision_at_k == pytest.approx(1.0)
    assert report.mean_recall_at_k == pytest.approx(1.0)
    assert report.mean_reciprocal_rank_at_k == pytest.approx(1.0)
    assert report.unanswerable_queries_with_results == 1
    assert report.unanswerable_mean_top_similarity == pytest.approx(0.0)
    assert report.per_query[2].precision_at_k is None
    assert report.per_query[2].recall_at_k is None
    assert report.per_query[2].reciprocal_rank_at_k is None
    assert report.per_query[2].retrieved_chunk_ids
    assert report.per_query[2].top_similarity == pytest.approx(0.0)
    assert report.embedding_model == "fixture-embedder"
    assert report.embedding_revision == "fixture-1"
    assert report.embedding_library_version == "fixture-library-1"
    assert len(report.corpus_sha256) == 64
    assert len(report.judgments_sha256) == 64


def test_macro_recall_precision_and_reciprocal_rank_are_unambiguous():
    documents = (
        SyntheticEvaluationDocument("first", "Fictional first."),
        SyntheticEvaluationDocument("second", "Fictional second."),
        SyntheticEvaluationDocument("third", "Fictional third."),
    )
    queries = (
        SyntheticEvaluationQuery(
            "q1",
            "Fictional query one.",
            ("first", "third"),
            True,
        ),
        SyntheticEvaluationQuery(
            "q2",
            "Fictional query two.",
            ("third",),
            True,
        ),
    )
    embedder = FixtureEmbedder(
        {
            "Fictional first.": [1.0, 0.0],
            "Fictional second.": [0.0, 1.0],
            "Fictional third.": [-0.5, 0.8660254],
            "Fictional query one.": [1.0, 0.0],
            "Fictional query two.": [0.0, 1.0],
        }
    )

    report = evaluate_in_memory(
        documents,
        queries,
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
        top_k=2,
    )

    assert report.mean_precision_at_k == pytest.approx(0.5)
    assert report.mean_recall_at_k == pytest.approx(0.75)
    assert report.mean_reciprocal_rank_at_k == pytest.approx(0.75)


def test_notice_is_display_metadata_not_semantic_embedding_input(monkeypatch):
    document = SyntheticEvaluationDocument("fiction", "Imaginary support detail.")
    query = SyntheticEvaluationQuery("query", "What is imaginary?", ("fiction",), True)
    embedder = FixtureEmbedder(
        {
            document.text: [1.0, 0.0],
            query.text: [1.0, 0.0],
        }
    )
    ranked_candidates = []
    original_rank = evaluation_module.rank_similar_chunks

    def capture_candidates(query_embedding, candidates, *, top_k):
        candidates = tuple(candidates)
        ranked_candidates.extend(candidates)
        return original_rank(query_embedding, candidates, top_k=top_k)

    monkeypatch.setattr(
        evaluation_module,
        "rank_similar_chunks",
        capture_candidates,
    )

    evaluate_in_memory(
        (document,),
        (query,),
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
    )

    assert embedder.received_texts == (document.text, query.text)
    assert ranked_candidates[0].text == f"{SYNTHETIC_NOTICE}\n{document.text}"
    assert ranked_candidates[0].character_count == len(ranked_candidates[0].text)


@pytest.mark.parametrize(
    ("document_vector", "query_vector"),
    [
        ([0.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0], [0.0, 0.0]),
        ([0.0, 0.0], [0.0, 0.0]),
    ],
)
def test_zero_vectors_follow_similarity_ranker_contract(
    document_vector,
    query_vector,
):
    document = SyntheticEvaluationDocument("fiction", "Imaginary detail.")
    query = SyntheticEvaluationQuery("query", "Imaginary question.", ("fiction",), True)
    embedder = FixtureEmbedder(
        {
            document.text: document_vector,
            query.text: query_vector,
        }
    )

    report = evaluate_in_memory(
        (document,),
        (query,),
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
        top_k=1,
    )

    assert report.per_query[0].retrieved_chunk_ids == ("fiction",)
    assert report.per_query[0].top_similarity == 0.0


def test_hashes_are_deterministic_and_track_content_and_judgment_changes():
    def evaluate(document_text, relevant_chunk_ids):
        documents = (
            SyntheticEvaluationDocument("first", document_text),
            SyntheticEvaluationDocument("second", "Imaginary second."),
        )
        query = SyntheticEvaluationQuery(
            "query",
            "Imaginary query.",
            relevant_chunk_ids,
            True,
        )
        return evaluate_in_memory(
            documents,
            (query,),
            embedder=ConstantEmbedder(),
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )

    baseline = evaluate("Imaginary first.", ("first",))
    repeated = evaluate("Imaginary first.", ("first",))
    changed_document = evaluate("Changed imaginary first.", ("first",))
    changed_judgment = evaluate("Imaginary first.", ("second",))

    assert baseline.corpus_sha256 == repeated.corpus_sha256
    assert baseline.judgments_sha256 == repeated.judgments_sha256
    assert baseline.corpus_sha256 != changed_document.corpus_sha256
    assert baseline.judgments_sha256 == changed_document.judgments_sha256
    assert baseline.corpus_sha256 == changed_judgment.corpus_sha256
    assert baseline.judgments_sha256 != changed_judgment.judgments_sha256


def test_top_k_zero_returns_no_results_and_zero_answerable_metrics():
    document = SyntheticEvaluationDocument("fiction", "Imaginary detail.")
    query = SyntheticEvaluationQuery("query", "Imaginary question.", ("fiction",), True)
    embedder = FixtureEmbedder(
        {
            document.text: [1.0, 0.0],
            query.text: [1.0, 0.0],
        }
    )

    report = evaluate_in_memory(
        (document,),
        (query,),
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
        top_k=0,
    )

    assert report.per_query[0].retrieved_chunk_ids == ()
    assert report.mean_precision_at_k == 0.0
    assert report.mean_recall_at_k == 0.0
    assert report.mean_reciprocal_rank_at_k == 0.0


def test_fewer_documents_than_top_k_counts_missing_result_slots():
    document = SyntheticEvaluationDocument("fiction", "Imaginary detail.")
    query = SyntheticEvaluationQuery("query", "Imaginary question.", ("fiction",), True)
    embedder = FixtureEmbedder(
        {
            document.text: [1.0, 0.0],
            query.text: [1.0, 0.0],
        }
    )

    report = evaluate_in_memory(
        (document,),
        (query,),
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
        top_k=3,
    )

    assert report.per_query[0].retrieved_chunk_ids == ("fiction",)
    assert report.mean_precision_at_k == pytest.approx(1 / 3)
    assert report.mean_recall_at_k == 1.0
    assert report.mean_reciprocal_rank_at_k == 1.0


def test_duplicate_document_and_query_ids_are_rejected_before_embedding():
    duplicate_documents = (
        SyntheticEvaluationDocument("duplicate", "First imaginary detail."),
        SyntheticEvaluationDocument("duplicate", "Second imaginary detail."),
    )
    query = SyntheticEvaluationQuery("query", "Imaginary question.", (), True)
    embedder = ConstantEmbedder()

    with pytest.raises(ValueError, match="document chunk_ids must be unique"):
        evaluate_in_memory(
            duplicate_documents,
            (query,),
            embedder=embedder,
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )

    document = SyntheticEvaluationDocument("fiction", "Imaginary detail.")
    duplicate_queries = (
        SyntheticEvaluationQuery("duplicate", "First question.", (), True),
        SyntheticEvaluationQuery("duplicate", "Second question.", (), True),
    )
    with pytest.raises(ValueError, match="query_ids must be unique"):
        evaluate_in_memory(
            (document,),
            duplicate_queries,
            embedder=embedder,
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )


def test_empty_corpus_reports_unanswerable_queries_without_inventing_metrics():
    query = SyntheticEvaluationQuery("q1", "Fictional unsupported question.", (), True)
    embedder = FixtureEmbedder({query.text: [1.0, 0.0]})

    report = evaluate_in_memory(
        (),
        (query,),
        embedder=embedder,
        embedding_model="fixture-embedder",
        embedding_revision="fixture-1",
        embedding_library_version="fixture-library-1",
    )

    assert report.mean_precision_at_k is None
    assert report.mean_recall_at_k is None
    assert report.mean_reciprocal_rank_at_k is None
    assert report.unanswerable_queries_with_results == 0
    assert report.unanswerable_mean_top_similarity is None
    assert report.per_query[0].retrieved_chunk_ids == ()


def test_exhaustive_judgments_and_known_chunk_ids_are_required_before_embedding():
    query = SyntheticEvaluationQuery("q1", "Fictional question.", ("missing",), True)
    embedder = FixtureEmbedder({})
    with pytest.raises(ValueError, match="unknown relevant chunk"):
        evaluate_in_memory(
            (),
            (query,),
            embedder=embedder,
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )
    assert embedder.received_texts is None

    incomplete = SyntheticEvaluationQuery("q2", "Fictional question.", (), False)
    with pytest.raises(ValueError, match="exhaustive"):
        evaluate_in_memory(
            (),
            (incomplete,),
            embedder=embedder,
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )
    assert embedder.received_texts is None


def test_injected_embedder_errors_are_not_silently_swallowed():
    class RaisingEmbedder:
        def embed_texts(self, texts):
            raise RuntimeError("fixture embedder failure")

    query = SyntheticEvaluationQuery("q1", "Fictional question.", (), True)
    with pytest.raises(RuntimeError, match="fixture embedder failure"):
        evaluate_in_memory(
            (),
            (query,),
            embedder=RaisingEmbedder(),
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )


@pytest.mark.parametrize("top_k", [-1, True, 1.0])
def test_invalid_top_k_is_rejected_before_embedding(top_k):
    query = SyntheticEvaluationQuery("q1", "Fictional question.", (), True)
    embedder = FixtureEmbedder({})

    with pytest.raises(ValueError, match="top_k"):
        evaluate_in_memory(
            (),
            (query,),
            embedder=embedder,
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
            top_k=top_k,
        )
    assert embedder.received_texts is None


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ([[np.nan, 0.0]], "finite"),
        ([[1.0, 0.0], [0.0, 1.0]], "one vector per input"),
        ([[]], "non-empty"),
        ([["not numeric"]], "numeric matrix"),
        ([[True, False]], "numeric matrix"),
    ],
)
def test_non_finite_or_wrong_shaped_embedder_output_is_rejected(output, message):
    query = SyntheticEvaluationQuery("q1", "Fictional question.", (), True)

    class InvalidEmbedder:
        def embed_texts(self, texts):
            return output

    with pytest.raises(ValueError, match=message):
        evaluate_in_memory(
            (),
            (query,),
            embedder=InvalidEmbedder(),
            embedding_model="fixture-embedder",
            embedding_revision="fixture-1",
            embedding_library_version="fixture-library-1",
        )
