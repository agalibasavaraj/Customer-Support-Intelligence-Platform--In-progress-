import hashlib
import json

import pytest

from customer_support_intelligence.rag.chunking import (
    ChunkingConfig,
    chunk_document,
)


def _chunk(
    text,
    *,
    media_type="text/plain",
    config=ChunkingConfig(),
    document_id=11,
    revision_id=7,
    source_path="guides/cards.md",
):
    return chunk_document(
        document_id=document_id,
        revision_id=revision_id,
        source_path=source_path,
        text=text,
        media_type=media_type,
        config=config,
    )


def _shared_suffix_prefix(previous, current):
    return max(
        (
            size
            for size in range(min(len(previous.text), len(current.text)), 0, -1)
            if previous.text.endswith(current.text[:size])
        ),
        default=0,
    )


def test_short_document_preserves_provenance_and_deterministic_revision_id():
    body = "Card help: café and card access 😀."
    text = f"# Help\n\n{body}"
    chunks = _chunk(text, media_type="text/markdown")
    repeated = _chunk(text, media_type="text/markdown")
    changed_revision = _chunk(text, media_type="text/markdown", revision_id=8)
    expected_id = hashlib.sha256(
        json.dumps(
            [11, 7, 0, "Help", body],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    assert chunks == repeated
    assert len(chunks) == 1
    assert chunks[0].chunk_id == expected_id
    assert chunks[0].chunk_id != changed_revision[0].chunk_id
    assert chunks[0].document_id == 11
    assert chunks[0].revision_id == 7
    assert chunks[0].source_path == "guides/cards.md"
    assert chunks[0].heading_breadcrumb == "Help"
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == body
    assert chunks[0].character_count == len(body)


def test_markdown_atx_and_setext_headings_preserve_breadcrumbs():
    text = (
        "# Cards\n\n"
        "Overview.\n\n"
        "## Blocking\n\n"
        "Block the card.\n\n"
        "Replacement steps\n"
        "------------------\n\n"
        "Order a new card."
    )

    chunks = _chunk(text, media_type="text/markdown")

    assert [chunk.heading_breadcrumb for chunk in chunks] == [
        "Cards",
        "Cards > Blocking",
        "Cards > Replacement steps",
    ]
    assert [chunk.text for chunk in chunks] == [
        "Overview.",
        "Block the card.",
        "Order a new card.",
    ]


def test_heading_like_content_inside_fenced_code_is_not_a_section():
    text = (
        "# Real heading\n\n"
        "```markdown\n"
        "## Not a heading\n"
        "```\n\n"
        "Real section content."
    )

    chunks = _chunk(text, media_type="text/markdown")

    assert len(chunks) == 1
    assert chunks[0].heading_breadcrumb == "Real heading"
    assert "## Not a heading" in chunks[0].text
    assert "Real section content." in chunks[0].text


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_unclosed_fence_keeps_heading_like_lines_as_content_through_eof(fence):
    text = (
        "# Outer\n\n"
        "## Details\n\n"
        "Before the code block.\n\n"
        f"{fence}markdown\n"
        "# Not a heading\n"
        "## Still not a heading"
    )

    chunks = _chunk(text, media_type="text/markdown")

    assert len(chunks) == 1
    assert chunks[0].heading_breadcrumb == "Outer > Details"
    assert "# Not a heading" in chunks[0].text
    assert "## Still not a heading" in chunks[0].text
    assert "Not a heading" not in chunks[0].heading_breadcrumb


def test_empty_markdown_sections_do_not_produce_empty_chunks():
    text = "# Empty\n\n## Also empty\n\n# Has content\n\nAnswer."

    chunks = _chunk(text, media_type="text/markdown")

    assert len(chunks) == 1
    assert chunks[0].heading_breadcrumb == "Has content"
    assert chunks[0].text == "Answer."
    assert chunks[0].text


def test_plain_text_uses_paragraphs_without_inventing_headings():
    text = "Cards\n\nBlock or replace a card."

    chunks = _chunk(text)

    assert len(chunks) == 1
    assert chunks[0].heading_breadcrumb is None
    assert chunks[0].text == text


def test_long_paragraph_splits_at_sentence_boundaries_and_respects_limit():
    text = "First sentence. Second sentence. Third sentence."
    config = ChunkingConfig(max_characters=24, overlap_characters=0)

    chunks = _chunk(text, config=config)

    assert [chunk.text for chunk in chunks] == [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
    ]
    assert all(chunk.character_count <= config.max_characters for chunk in chunks)


def test_overlap_is_bounded_and_never_crosses_heading_sections():
    first_section = " ".join(f"alpha{index:02d}" for index in range(12))
    second_section = " ".join(f"bravo{index:02d}" for index in range(12))
    text = f"# Alpha\n\n{first_section}\n\n# Bravo\n\n{second_section}"
    config = ChunkingConfig(max_characters=36, overlap_characters=7)

    chunks = _chunk(text, media_type="text/markdown", config=config)

    assert all(chunk.character_count <= config.max_characters for chunk in chunks)
    assert all(chunk.character_count > 0 for chunk in chunks)
    assert {chunk.heading_breadcrumb for chunk in chunks} == {"Alpha", "Bravo"}
    assert all(
        "bravo" not in chunk.text
        for chunk in chunks
        if chunk.heading_breadcrumb == "Alpha"
    )
    assert all(
        "alpha" not in chunk.text
        for chunk in chunks
        if chunk.heading_breadcrumb == "Bravo"
    )

    alpha_chunks = [chunk for chunk in chunks if chunk.heading_breadcrumb == "Alpha"]
    overlaps = [
        _shared_suffix_prefix(previous, current)
        for previous, current in zip(alpha_chunks, alpha_chunks[1:])
    ]
    assert overlaps
    assert all(overlap == config.overlap_characters for overlap in overlaps)
    bravo_chunks = [chunk for chunk in chunks if chunk.heading_breadcrumb == "Bravo"]
    assert _shared_suffix_prefix(alpha_chunks[-1], bravo_chunks[0]) == 0


def test_repeated_paragraphs_at_distinct_positions_are_preserved():
    text = "same paragraph\n\nsame paragraph"
    config = ChunkingConfig(max_characters=16, overlap_characters=0)

    chunks = _chunk(text, config=config)

    assert [chunk.text for chunk in chunks] == [
        "same paragraph",
        "same paragraph",
    ]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_repeated_source_text_keeps_the_overlap_window_sequence():
    text = "alpha beta gamma delta alpha beta gamma delta unique end"
    config = ChunkingConfig(max_characters=18, overlap_characters=6)

    chunks = _chunk(text, config=config)

    assert len(chunks) > len(set(chunk.text for chunk in chunks))
    assert [chunk.text for chunk in chunks] == [
        "alpha beta gamma",
        "gamma delta alpha",
        "alpha beta gamma",
        "gamma delta unique",
        "unique end",
    ]
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id != chunks[2].chunk_id
    assert all(
        0 < _shared_suffix_prefix(previous, current) <= config.overlap_characters
        for previous, current in zip(chunks, chunks[1:])
    )


def test_identical_text_under_different_headings_keeps_both_provenances():
    text = "# First\n\nSame text.\n\n# Second\n\nSame text."

    chunks = _chunk(text, media_type="text/markdown")

    assert [chunk.text for chunk in chunks] == ["Same text.", "Same text."]
    assert [chunk.heading_breadcrumb for chunk in chunks] == ["First", "Second"]
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_long_unbroken_unicode_token_is_split_at_codepoint_boundaries():
    text = "🙂🙃😊😂😇🥳🤖🐶🐱🦊🐼🦋🌈"
    config = ChunkingConfig(max_characters=5, overlap_characters=2)

    chunks = _chunk(text, config=config)

    assert [chunk.character_count for chunk in chunks] == [5, 5, 3]
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(chunk.character_count <= config.max_characters for chunk in chunks)
    assert all(chunk.text for chunk in chunks)
    assert all(
        _shared_suffix_prefix(previous, current) == 0
        for previous, current in zip(chunks, chunks[1:])
    )


def test_exact_limit_and_one_codepoint_over_the_limit():
    config = ChunkingConfig(max_characters=8, overlap_characters=0)

    exact = _chunk("abc defg", config=config)
    over = _chunk("abc defgh", config=config)

    assert len(exact) == 1
    assert exact[0].character_count == 8
    assert all(chunk.character_count <= 8 for chunk in over)
    assert len(over) == 2


@pytest.mark.parametrize(
    ("max_characters", "overlap_characters"),
    [
        (0, 0),
        (2_001, 0),
        (10, -1),
        (10, 201),
        (True, 0),
        (10, False),
    ],
)
def test_chunking_config_rejects_invalid_character_limits(
    max_characters, overlap_characters
):
    with pytest.raises(ValueError):
        ChunkingConfig(
            max_characters=max_characters,
            overlap_characters=overlap_characters,
        )


def test_chunking_config_accepts_approved_upper_bounds():
    config = ChunkingConfig(max_characters=2_000, overlap_characters=200)

    assert config.max_characters == 2_000
    assert config.overlap_characters == 200


def test_overlap_is_capped_by_shorter_chunks_when_maximum_is_reduced():
    config = ChunkingConfig(max_characters=10)

    chunks = _chunk("one two three four five", config=config)
    overlaps = [
        _shared_suffix_prefix(previous, current)
        for previous, current in zip(chunks, chunks[1:])
    ]

    assert config.overlap_characters == 200
    assert all(chunk.character_count <= config.max_characters for chunk in chunks)
    assert any(overlap > 0 for overlap in overlaps)
    assert all(
        overlap <= min(config.overlap_characters, previous.character_count // 2)
        for overlap, previous in zip(overlaps, chunks)
    )


@pytest.mark.parametrize(
    ("document_id", "revision_id", "source_path", "text", "media_type"),
    [
        (0, 1, "cards.md", "body", "text/markdown"),
        (1, 0, "cards.md", "body", "text/markdown"),
        (1, 1, "", "body", "text/markdown"),
        (1, 1, "cards.md", " \n ", "text/markdown"),
        (1, 1, "cards.md", "body", "application/pdf"),
    ],
)
def test_chunk_document_rejects_invalid_input(
    document_id, revision_id, source_path, text, media_type
):
    with pytest.raises(ValueError):
        chunk_document(
            document_id=document_id,
            revision_id=revision_id,
            source_path=source_path,
            text=text,
            media_type=media_type,
        )
