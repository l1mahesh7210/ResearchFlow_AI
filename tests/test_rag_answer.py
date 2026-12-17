import pytest

import src.rag_answer as rag


# =========================================================
# TEST DATA
# =========================================================

@pytest.fixture
def sample_citations():
    return [
        {
            "source_label": "Source 1",
            "file": "paper.pdf",
            "page": 3,
            "chunk": 2
        },
        {
            "source_label": "Source 2",
            "file": "paper.pdf",
            "page": 5,
            "chunk": 4
        }
    ]


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "chunk_1",
            "text": "Generative AI creates new content.",
            "cross_encoder_score": 0.85
        },
        {
            "chunk_id": "chunk_2",
            "text": "Generative AI can generate text and images.",
            "cross_encoder_score": 0.72
        }
    ]


# =========================================================
# TEST 1 - RETRIEVAL EVIDENCE
# =========================================================

def test_check_retrieval_evidence(sample_chunks):
    result = rag.check_retrieval_evidence(sample_chunks)

    assert result["supported"] is True
    assert result["highest_score"] == 0.85
    assert result["threshold"] == rag.RELEVANCE_THRESHOLD


def test_check_retrieval_evidence_with_empty_chunks():
    result = rag.check_retrieval_evidence([])

    assert result["supported"] is False
    assert result["highest_score"] is None


def test_check_retrieval_evidence_with_invalid_scores():
    chunks = [
        {"cross_encoder_score": None},
        {"cross_encoder_score": "invalid"},
        {"cross_encoder_score": float("nan")},
        {"cross_encoder_score": float("inf")}
    ]

    result = rag.check_retrieval_evidence(chunks)

    assert result["supported"] is False
    assert result["highest_score"] is None


def test_check_retrieval_evidence_uses_highest_score():
    chunks = [
        {"cross_encoder_score": 0.25},
        {"cross_encoder_score": 0.91},
        {"cross_encoder_score": 0.60}
    ]

    result = rag.check_retrieval_evidence(chunks)

    assert result["highest_score"] == 0.91


def test_check_retrieval_evidence_with_negative_score(monkeypatch):
    monkeypatch.setattr(rag, "RELEVANCE_THRESHOLD", 0.0)

    chunks = [
        {"cross_encoder_score": -0.25}
    ]

    result = rag.check_retrieval_evidence(chunks)

    assert result["supported"] is False


# =========================================================
# TEST 2 - VALID SOURCE LABELS
# =========================================================

def test_get_valid_source_labels(sample_citations):
    result = rag.get_valid_source_labels(sample_citations)

    assert result == {"Source 1", "Source 2"}


def test_get_valid_source_labels_rejects_invalid_labels():
    citations = [
        {"source_label": "Source 1"},
        {"source_label": "Invalid"},
        {"source_label": "Source A"},
        {"source_label": 123},
        None
    ]

    result = rag.get_valid_source_labels(citations)

    assert result == {"Source 1"}


def test_get_valid_source_labels_with_invalid_input():
    assert rag.get_valid_source_labels(None) == set()
    assert rag.get_valid_source_labels("invalid") == set()


def test_get_valid_source_labels_ignores_surrounding_spaces():
    citations = [
        {"source_label": "  Source 3  "}
    ]

    result = rag.get_valid_source_labels(citations)

    assert result == {"Source 3"}


# =========================================================
# TEST 3 - INLINE CITATION VALIDATION
# =========================================================

def test_validate_single_inline_citation(sample_citations):
    answer = "Generative AI creates new content. [Source 1]"

    cleaned, used = rag.validate_inline_citations(
        answer,
        sample_citations
    )

    assert cleaned == "Generative AI creates new content. [Source 1]"
    assert len(used) == 1
    assert used[0]["source_label"] == "Source 1"


def test_validate_grouped_inline_citations(sample_citations):
    answer = "Generative AI creates content. [Source 1, Source 2]"

    cleaned, used = rag.validate_inline_citations(
        answer,
        sample_citations
    )

    assert cleaned == (
        "Generative AI creates content. [Source 1, Source 2]"
    )

    assert len(used) == 2


def test_validate_removes_invalid_source_labels(sample_citations):
    answer = "Generative AI creates content. [Source 1, Source 9]"

    cleaned, used = rag.validate_inline_citations(
        answer,
        sample_citations
    )

    assert cleaned == "Generative AI creates content. [Source 1]"
    assert len(used) == 1


def test_validate_removes_group_with_only_invalid_sources(
    sample_citations
):
    answer = "Generative AI creates content. [Source 9]"

    cleaned, used = rag.validate_inline_citations(
        answer,
        sample_citations
    )

    assert "[Source 9]" not in cleaned
    assert used == []


def test_validate_parentheses_citations(sample_citations):
    answer = "Generative AI creates content (Source 1)."

    cleaned, used = rag.validate_inline_citations(
        answer,
        sample_citations
    )

    assert cleaned == "Generative AI creates content [Source 1]."
    assert len(used) == 1


def test_validate_removes_duplicate_citations(sample_citations):
    answer = (
        "Generative AI creates content. "
        "[Source 1, Source 1]"
    )

    cleaned, used = rag.validate_inline_citations(
        answer,
        sample_citations
    )

    assert cleaned == "Generative AI creates content. [Source 1]"
    assert len(used) == 1


def test_validate_non_string_answer(sample_citations):
    cleaned, used = rag.validate_inline_citations(
        None,
        sample_citations
    )

    assert cleaned == ""
    assert used == []


# =========================================================
# TEST 4 - FORMAT CITATIONS
# =========================================================

def test_format_used_citations(sample_citations):
    result = rag.format_used_citations(sample_citations)

    assert len(result) == 2

    assert result[0] == {
        "source_label": "Source 1",
        "file": "paper.pdf",
        "page": 3,
        "chunk": 2
    }


def test_format_used_citations_with_empty_list():
    assert rag.format_used_citations([]) == []


# =========================================================
# TEST 5 - GENERATE RAG ANSWER
# =========================================================

def test_generate_rag_answer_rejects_empty_question():
    with pytest.raises(ValueError):
        rag.generate_rag_answer("")


def test_generate_rag_answer_skips_llm_without_evidence(
    monkeypatch,
    sample_chunks
):
    rag_result = {
        "retrieved_chunks": [],
        "context": "",
        "citations": []
    }

    monkeypatch.setattr(
        rag,
        "generate_rag_response",
        lambda **kwargs: rag_result
    )

    def unexpected_llm_call(**kwargs):
        pytest.fail("LLM should not be called without evidence.")

    monkeypatch.setattr(
        rag,
        "generate_with_ollama",
        unexpected_llm_call
    )

    result = rag.generate_rag_answer(
        question="What is generative AI?"
    )

    assert result["generation_completed"] is False
    assert result["llm_generation_skipped"] is True
    assert result["citations"] == []


def test_generate_rag_answer_skips_llm_without_context(
    monkeypatch,
    sample_chunks,
    sample_citations
):
    rag_result = {
        "retrieved_chunks": sample_chunks,
        "context": "",
        "citations": sample_citations
    }

    monkeypatch.setattr(
        rag,
        "generate_rag_response",
        lambda **kwargs: rag_result
    )

    def unexpected_llm_call(**kwargs):
        pytest.fail("LLM should not be called without context.")

    monkeypatch.setattr(
        rag,
        "generate_with_ollama",
        unexpected_llm_call
    )

    result = rag.generate_rag_answer(
        question="What is generative AI?"
    )

    assert result["generation_completed"] is False
    assert result["llm_generation_skipped"] is True


def test_generate_rag_answer_success(
    monkeypatch,
    sample_chunks,
    sample_citations
):
    rag_result = {
        "retrieved_chunks": sample_chunks,
        "context": (
            "Generative AI creates new content. "
            "[Source 1] It can generate text and images. "
            "[Source 2]"
        ),
        "citations": sample_citations
    }

    llm_result = {
        "response": (
            "Generative AI creates new content. [Source 1]"
        ),
        "prompt_eval_count": 100,
        "eval_count": 30,
        "total_duration": 1500000000
    }

    monkeypatch.setattr(
        rag,
        "generate_rag_response",
        lambda **kwargs: rag_result
    )

    monkeypatch.setattr(
        rag,
        "generate_with_ollama",
        lambda **kwargs: llm_result
    )

    result = rag.generate_rag_answer(
        question="What is generative AI?"
    )

    assert result["generation_completed"] is True
    assert result["llm_generation_skipped"] is False

    assert result["answer"] == (
        "Generative AI creates new content. [Source 1]"
    )

    assert len(result["citations"]) == 1
    assert result["citations"][0]["source_label"] == "Source 1"

    assert result["statistics"]["retrieved_chunks"] == 2
    assert result["statistics"]["valid_citations"] == 1


def test_generate_rag_answer_handles_empty_llm_response(
    monkeypatch,
    sample_chunks,
    sample_citations
):
    rag_result = {
        "retrieved_chunks": sample_chunks,
        "context": "Generative AI creates new content.",
        "citations": sample_citations
    }

    monkeypatch.setattr(
        rag,
        "generate_rag_response",
        lambda **kwargs: rag_result
    )

    monkeypatch.setattr(
        rag,
        "generate_with_ollama",
        lambda **kwargs: {"response": ""}
    )

    result = rag.generate_rag_answer(
        question="What is generative AI?"
    )

    assert result["generation_completed"] is True
    assert "did not generate a usable answer" in result["answer"]


# =========================================================
# TEST 6 - DISPLAY ANSWER
# =========================================================

def test_display_rag_answer(capsys, sample_citations):
    result = {
        "answer": "Generative AI creates new content. [Source 1]",
        "formatted_citations": sample_citations[:1],
        "statistics": {
            "retrieved_chunks": 2
        }
    }

    rag.display_rag_answer(result)

    output = capsys.readouterr().out

    assert "GENERATED ANSWER" in output
    assert "Generative AI creates new content." in output
    assert "SOURCE CITATIONS" in output
    assert "paper.pdf" in output
    assert "retrieved_chunks: 2" in output