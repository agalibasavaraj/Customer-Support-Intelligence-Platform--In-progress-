import hashlib
import json
import re
from dataclasses import dataclass, replace

import pytest

import customer_support_intelligence.rag.chunking as chunking
from customer_support_intelligence.rag.chunking import (
    ChunkingConfig,
    DocumentChunk,
    chunk_document,
)


@dataclass(frozen=True)
class _Encoding:
    ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    special_tokens_mask: tuple[int, ...]


class _WordTokenizer:
    def encode(self, text):
        words = list(re.finditer(r"\S+", text))
        return _Encoding(
            ids=(1, *(sum(map(ord, match.group())) for match in words), 2),
            attention_mask=(1,) * (len(words) + 2),
            offsets=((0, 0), *((match.start(), match.end()) for match in words), (0, 0)),
            special_tokens_mask=(1, *((0,) * len(words)), 1),
        )


class _CharacterTokenizer:
    def encode(self, text):
        characters = [
            (index, index + 1, ord(character))
            for index, character in enumerate(text)
            if not character.isspace()
        ]
        return _Encoding(
            ids=(1, *(token_id for _, _, token_id in characters), 2),
            attention_mask=(1,) * (len(characters) + 2),
            offsets=((0, 0), *((start, end) for start, end, _ in characters), (0, 0)),
            special_tokens_mask=(1, *((0,) * len(characters)), 1),
        )


class _BoundarySensitiveTokenizer(_WordTokenizer):
    def encode(self, text):
        words = list(re.finditer(r"\S+", text))
        token_ids = [
            sum(map(ord, match.group())) + (100_000 if match.start() == 0 else 0)
            for match in words
        ]
        return _Encoding(
            ids=(1, *token_ids, 2),
            attention_mask=(1,) * (len(words) + 2),
            offsets=((0, 0), *((match.start(), match.end()) for match in words), (0, 0)),
            special_tokens_mask=(1, *((0,) * len(words)), 1),
        )


class _StaticTokenizer:
    def __init__(self, encoding):
        self.encoding = encoding

    def encode(self, _text):
        return self.encoding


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


def _shared_token_suffix_prefix(previous, current, tokenizer):
    previous_ids = [
        token_id
        for token_id, special in zip(
            tokenizer.encode(previous.text).ids,
            tokenizer.encode(previous.text).special_tokens_mask,
        )
        if not special
    ]
    current_ids = [
        token_id
        for token_id, special in zip(
            tokenizer.encode(current.text).ids,
            tokenizer.encode(current.text).special_tokens_mask,
        )
        if not special
    ]
    return max(
        (
            size
            for size in range(min(len(previous_ids), len(current_ids)), 0, -1)
            if previous_ids[-size:] == current_ids[:size]
        ),
        default=0,
    )


def _absolute_content_tokens(window):
    return [
        (token_id, window.source_start + start, window.source_start + end)
        for token_id, (start, end), attended, special in zip(
            window.encoding.ids,
            window.encoding.offsets,
            window.encoding.attention_mask,
            window.encoding.special_tokens_mask,
        )
        if attended and not special and end > start
    ]


def _shared_absolute_token_suffix_prefix(previous, current):
    previous_tokens = _absolute_content_tokens(previous)
    current_tokens = _absolute_content_tokens(current)
    return max(
        (
            size
            for size in range(
                min(len(previous_tokens), len(current_tokens)), 0, -1
            )
            if previous_tokens[-size:] == current_tokens[:size]
        ),
        default=0,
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


def test_token_limits_include_special_tokens_and_preserve_character_limits():
    tokenizer = _WordTokenizer()
    config = ChunkingConfig(
        max_characters=2_000,
        overlap_characters=0,
        max_tokens=6,
        overlap_tokens=0,
    )

    chunks = chunk_document(
        document_id=11,
        revision_id=7,
        source_path="guides/cards.txt",
        text="one two three four five six seven eight",
        media_type="text/plain",
        config=config,
        tokenizer=tokenizer,
    )

    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "five six seven eight",
    ]
    assert [chunk.token_count for chunk in chunks] == [6, 6]
    assert all(chunk.character_count <= config.max_characters for chunk in chunks)


def test_token_overlap_is_counted_with_the_tokenizer_and_stays_in_its_section():
    tokenizer = _WordTokenizer()
    config = ChunkingConfig(
        max_characters=2_000,
        max_tokens=6,
        overlap_tokens=2,
    )
    text = (
        "# Cards\n\n"
        "one two three four five six seven eight\n\n"
        "# Loans\n\n"
        "red blue green yellow orange purple"
    )

    chunks = chunk_document(
        document_id=11,
        revision_id=7,
        source_path="guides/cards.md",
        text=text,
        media_type="text/markdown",
        config=config,
        tokenizer=tokenizer,
    )

    assert all(chunk.token_count <= config.max_tokens for chunk in chunks)
    cards = [chunk for chunk in chunks if chunk.heading_breadcrumb == "Cards"]
    loans = [chunk for chunk in chunks if chunk.heading_breadcrumb == "Loans"]
    assert len(cards) > 1
    assert all(
        _shared_token_suffix_prefix(previous, current, tokenizer) == 2
        for previous, current in zip(cards, cards[1:])
    )
    assert _shared_token_suffix_prefix(cards[-1], loans[0], tokenizer) == 0


def test_token_overlap_is_omitted_when_unbroken_text_has_no_safe_boundary():
    tokenizer = _CharacterTokenizer()
    config = ChunkingConfig(
        max_characters=2_000,
        max_tokens=5,
        overlap_tokens=2,
    )
    text = "abcdefghijk"

    chunks = chunk_document(
        document_id=11,
        revision_id=7,
        source_path="guides/token.txt",
        text=text,
        media_type="text/plain",
        config=config,
        tokenizer=tokenizer,
    )

    assert [chunk.text for chunk in chunks] == ["abc", "def", "ghi", "jk"]
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(chunk.token_count <= config.max_tokens for chunk in chunks)
    assert all(
        _shared_token_suffix_prefix(previous, current, tokenizer) == 0
        for previous, current in zip(chunks, chunks[1:])
    )


def test_repeated_phrases_use_token_ids_and_absolute_source_spans():
    tokenizer = _WordTokenizer()
    config = ChunkingConfig(max_tokens=6, overlap_tokens=2)
    text = "red blue red blue red blue unique tail"

    windows = chunking._tokenized_section_chunks(text, config, tokenizer)

    assert windows[0].text == windows[1].text == "red blue red blue"
    assert windows[0].source_start != windows[1].source_start
    for previous, current in zip(windows, windows[1:]):
        assert chunking._shared_token_overlap(previous, current) == (
            _shared_absolute_token_suffix_prefix(previous, current)
        )
        assert chunking._shared_token_overlap(previous, current) <= 2
        assert current.source_start > previous.source_start
        assert current.source_end > previous.source_end


def test_boundary_retokenization_does_not_count_mismatched_token_ids_as_overlap():
    tokenizer = _BoundarySensitiveTokenizer()
    config = ChunkingConfig(max_tokens=6, overlap_tokens=2)
    text = "one two three four five six seven eight"

    windows = chunking._tokenized_section_chunks(text, config, tokenizer)

    assert windows[0].text == "one two three four"
    assert windows[1].text == "three four five six"
    assert _shared_absolute_token_suffix_prefix(windows[0], windows[1]) == 0
    assert chunking._shared_token_overlap(windows[0], windows[1]) == 0
    assert all(
        current.source_end > previous.source_end
        for previous, current in zip(windows, windows[1:])
    )


def test_overlap_retry_terminates_with_forward_progress(monkeypatch):
    tokenizer = _WordTokenizer()
    config = ChunkingConfig(max_tokens=6, overlap_tokens=2)
    text = "one two three four five six seven eight nine ten"
    actual_overlap = chunking._shared_token_overlap
    overlap_checks = 0

    def report_overflow_once(previous, current):
        nonlocal overlap_checks
        overlap_checks += 1
        if overlap_checks == 1:
            return config.overlap_tokens + 1
        return actual_overlap(previous, current)

    monkeypatch.setattr(chunking, "_shared_token_overlap", report_overflow_once)
    windows = chunking._tokenized_section_chunks(text, config, tokenizer)

    assert overlap_checks > len(windows) - 1
    assert windows[-1].source_end == len(text)
    assert all(
        current.source_start > previous.source_start
        and current.source_end > previous.source_end
        for previous, current in zip(windows, windows[1:])
    )


def test_persistent_overlap_overflow_raises_after_strict_retry_progress(monkeypatch):
    tokenizer = _WordTokenizer()
    config = ChunkingConfig(max_tokens=6, overlap_tokens=2)
    text = "one two three four five six seven eight nine ten"
    actual_build = chunking._build_token_chunk
    attempts = []
    overlap_checks = 0

    def record_strictly_increasing_start(text, start, config, tokenizer):
        if attempts and start <= attempts[-1][0]:
            pytest.fail("overlap retry repeated or moved backward its source start")
        chunk = actual_build(text, start, config, tokenizer)
        attempts.append((start, chunk))
        return chunk

    def report_persistent_overflow(previous, current):
        nonlocal overlap_checks
        overlap_checks += 1
        return config.overlap_tokens + 1

    monkeypatch.setattr(chunking, "_build_token_chunk", record_strictly_increasing_start)
    monkeypatch.setattr(chunking, "_shared_token_overlap", report_persistent_overflow)

    with pytest.raises(ValueError, match="without skipping source text"):
        chunking._tokenized_section_chunks(text, config, tokenizer)

    assert overlap_checks >= 2
    assert len(attempts) >= 4
    first_chunk = attempts[0][1]
    attempted_starts = [start for start, _ in attempts]
    assert all(
        current > previous
        for previous, current in zip(attempted_starts, attempted_starts[1:])
    )
    assert attempted_starts[1] < first_chunk.source_end
    assert attempted_starts[2] < first_chunk.source_end
    assert attempted_starts[3] == first_chunk.source_end
    assert all(start <= first_chunk.source_end for start in attempted_starts[1:])


def test_token_aware_chunking_enforces_the_character_ceiling():
    text = "x" * 2_501
    config = ChunkingConfig(max_tokens=450, overlap_tokens=0)

    chunks = chunk_document(
        document_id=11,
        revision_id=7,
        source_path="guides/long.txt",
        text=text,
        media_type="text/plain",
        config=config,
        tokenizer=_WordTokenizer(),
    )

    assert [chunk.character_count for chunk in chunks] == [2_000, 501]
    assert all(chunk.token_count <= config.max_tokens for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks) == text


def test_unicode_and_punctuation_are_preserved_across_token_chunk_boundaries():
    text = "caf\u00e9, \U0001f600! alpha? beta."
    config = ChunkingConfig(
        max_characters=12,
        max_tokens=450,
        overlap_tokens=0,
    )

    chunks = chunk_document(
        document_id=11,
        revision_id=7,
        source_path="guides/unicode.txt",
        text=text,
        media_type="text/plain",
        config=config,
        tokenizer=_WordTokenizer(),
    )

    assert [chunk.text for chunk in chunks] == [
        "caf\u00e9, \U0001f600!",
        "alpha?",
        "beta.",
    ]
    assert " ".join(chunk.text for chunk in chunks) == text
    assert all(chunk.character_count <= config.max_characters for chunk in chunks)
    assert all(chunk.token_count <= config.max_tokens for chunk in chunks)


def test_tokenizer_offsets_are_validated_against_unicode_codepoints():
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors

    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "café": 3, "😀": 4},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(
        [AddedToken("[CLS]", special=True), AddedToken("[SEP]", special=True)]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    text = "caf\u00e9 \U0001f600"
    encoded = tokenizer.encode(text)
    offsets = encoded.offsets

    assert len(text) == 6
    assert offsets[1] == (0, 4)
    assert offsets[2] == (5, 6)
    assert encoded.special_tokens_mask == [1, 0, 0, 1]


@pytest.mark.parametrize(
    "malformation",
    [
        "negative_id",
        "boolean_id",
        "noninteger_id",
        "invalid_attention_mask",
        "boolean_special_mask",
        "inconsistent_lengths",
        "malformed_offset",
        "boolean_offset",
        "out_of_bounds_offset",
        "zero_width_content_offset",
        "unordered_offsets",
    ],
)
def test_malformed_tokenizer_encodings_are_rejected(malformation):
    if malformation == "unordered_offsets":
        encoding = _Encoding(
            ids=(1, 3, 4, 2),
            attention_mask=(1, 1, 1, 1),
            offsets=((0, 0), (3, 5), (0, 2), (0, 0)),
            special_tokens_mask=(1, 0, 0, 1),
        )
        text = "ab cd"
    else:
        encoding = _Encoding(
            ids=(1, 3, 2),
            attention_mask=(1, 1, 1),
            offsets=((0, 0), (0, 3), (0, 0)),
            special_tokens_mask=(1, 0, 1),
        )
        text = "abc"

        if malformation == "negative_id":
            encoding = replace(encoding, ids=(1, -3, 2))
        elif malformation == "boolean_id":
            encoding = replace(encoding, ids=(1, True, 2))
        elif malformation == "noninteger_id":
            encoding = replace(encoding, ids=(1, 3.5, 2))
        elif malformation == "invalid_attention_mask":
            encoding = replace(encoding, attention_mask=(1, 2, 1))
        elif malformation == "boolean_special_mask":
            encoding = replace(encoding, special_tokens_mask=(True, 0, 1))
        elif malformation == "inconsistent_lengths":
            encoding = replace(encoding, attention_mask=(1, 1))
        elif malformation == "malformed_offset":
            encoding = replace(encoding, offsets=((0, 0), (0,), (0, 0)))
        elif malformation == "boolean_offset":
            encoding = replace(encoding, offsets=((0, 0), (False, 3), (0, 0)))
        elif malformation == "out_of_bounds_offset":
            encoding = replace(encoding, offsets=((0, 0), (0, 4), (0, 0)))
        elif malformation == "zero_width_content_offset":
            encoding = replace(encoding, offsets=((0, 0), (1, 1), (0, 0)))

    with pytest.raises(ValueError):
        chunk_document(
            document_id=11,
            revision_id=7,
            source_path="guides/invalid.txt",
            text=text,
            media_type="text/plain",
            config=ChunkingConfig(max_tokens=3),
            tokenizer=_StaticTokenizer(encoding),
        )


def test_token_aware_chunking_requires_consistent_configuration():
    with pytest.raises(ValueError, match="requires max_tokens"):
        ChunkingConfig(overlap_tokens=1)

    with pytest.raises(ValueError, match="requires a tokenizer"):
        _chunk(
            "text",
            config=ChunkingConfig(max_tokens=10),
        )


def test_existing_positional_construction_and_character_only_calls_remain_compatible():
    config = ChunkingConfig(12, 0)
    record = DocumentChunk("chunk-id", 11, 7, "guide.txt", None, 0, "body", 4)
    chunks = chunk_document(
        document_id=11,
        revision_id=7,
        source_path="guide.txt",
        text="body",
        media_type="text/plain",
        config=config,
    )

    assert config.max_characters == 12
    assert config.overlap_characters == 0
    assert config.max_tokens is None
    assert config.overlap_tokens == 0
    assert record.token_count is None
    assert chunks[0].text == "body"
    assert chunks[0].token_count is None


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
