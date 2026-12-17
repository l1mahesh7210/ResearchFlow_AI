
import re
import math

from src.rag_pipeline import generate_rag_response
from src.llm_client import generate_with_ollama


# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_MODEL = "qwen2.5:3b"

RELEVANCE_THRESHOLD = 0.0

INSUFFICIENT_INFORMATION = (
    "The provided research paper does not contain enough "
    "information to answer this question."
)


# =========================================================
# SYSTEM INSTRUCTIONS
# =========================================================

SYSTEM_INSTRUCTIONS = """
You are ResearchFlow AI, a research paper assistant.

Your task is to answer questions using ONLY the supplied
research paper context.

STRICT RULES:

1. Use only information from the supplied context.
2. Do not use outside knowledge.
3. Do not invent facts, statistics, or explanations.
4. Write clear and grammatically correct English.
5. Answer the user's question directly.
6. Keep the answer concise but informative.
7. Every factual paragraph must contain an inline citation.
8. Use exactly the citation format [Source N].
9. Only use source labels explicitly provided in the context.
10. Never invent source numbers.
11. Put citations at the end of relevant paragraphs.
12. Do not produce a reference list unless requested.
13. Citations must support the statements they accompany.

If the context does not contain enough information,
respond exactly:

The provided research paper does not contain enough
information to answer this question.
"""


# =========================================================
# STEP 1 - CHECK RETRIEVAL EVIDENCE
# =========================================================

def check_retrieval_evidence(retrieved_chunks):
    """Check whether retrieved chunks contain relevant evidence."""

    if not retrieved_chunks:
        return {
            "supported": False,
            "highest_score": None,
            "threshold": RELEVANCE_THRESHOLD,
            "reason": "No retrieved chunks found."
        }

    valid_scores = []

    for chunk in retrieved_chunks:

        score = chunk.get("cross_encoder_score")

        try:
            score = float(score)

            if math.isfinite(score):
                valid_scores.append(score)

        except (TypeError, ValueError):
            continue

    if not valid_scores:
        return {
            "supported": False,
            "highest_score": None,
            "threshold": RELEVANCE_THRESHOLD,
            "reason": "No valid Cross-Encoder scores found."
        }

    highest_score = max(valid_scores)

    supported = highest_score >= RELEVANCE_THRESHOLD

    return {
        "supported": supported,
        "highest_score": highest_score,
        "threshold": RELEVANCE_THRESHOLD,
        "reason": (
            "Relevant retrieval evidence found."
            if supported
            else "Retrieved evidence is below the relevance threshold."
        )
    }


# =========================================================
# STEP 2 - GET VALID SOURCE LABELS
# =========================================================

def get_valid_source_labels(citations):
    """Extract valid source labels from citation metadata."""

    if not isinstance(citations, list):
        return set()

    labels = set()

    for citation in citations:

        if not isinstance(citation, dict):
            continue

        label = citation.get("source_label")

        if isinstance(label, str) and re.fullmatch(
            r"Source\s+\d+",
            label.strip(),
            flags=re.IGNORECASE
        ):
            labels.add(label.strip())

    return labels


# =========================================================
# STEP 3 - VALIDATE INLINE CITATIONS
# =========================================================

def validate_inline_citations(answer, citations):
    """
    Validate individual and grouped citations.

    Supported formats:

        [Source 1]
        [Source 1, Source 2]
        (Source 1)
        (Source 1, Source 2, Source 3)

    Invalid source labels are removed.
    Valid source labels are preserved.
    """

    if not isinstance(answer, str):
        answer = ""

    valid_labels = get_valid_source_labels(citations)

    # Normalize labels for case-insensitive matching.
    normalized_valid_labels = {
        label.lower(): label
        for label in valid_labels
    }

    used_labels = set()

    # Match complete citation groups.
    citation_pattern = (
        r"\[\s*((?:Source\s+\d+\s*,?\s*)+)\]"
        r"|\(\s*((?:Source\s+\d+\s*,?\s*)+)\)"
    )

    def replace_citation_group(match):

        citation_content = match.group(1) or match.group(2)

        found_numbers = re.findall(
            r"Source\s+(\d+)",
            citation_content,
            flags=re.IGNORECASE
        )

        valid_group_labels = []

        for number in found_numbers:

            requested_label = f"Source {number}"

            actual_label = normalized_valid_labels.get(
                requested_label.lower()
            )

            if actual_label:

                if actual_label not in valid_group_labels:
                    valid_group_labels.append(actual_label)

                used_labels.add(actual_label)

        if not valid_group_labels:
            return ""

        # Standardize all valid citations to square brackets.
        return "[" + ", ".join(valid_group_labels) + "]"

    cleaned_answer = re.sub(
        citation_pattern,
        replace_citation_group,
        answer,
        flags=re.IGNORECASE
    )

    # Remove extra spaces.
    cleaned_answer = re.sub(
        r"[ \t]{2,}",
        " ",
        cleaned_answer
    )

    # Fix spaces before punctuation.
    cleaned_answer = re.sub(
        r" +([.,;:!?])",
        r"\1",
        cleaned_answer
    )

    cleaned_answer = cleaned_answer.strip()

    citations_used = [
        citation
        for citation in citations
        if isinstance(citation, dict)
        and citation.get("source_label") in used_labels
    ]

    return cleaned_answer, citations_used


# =========================================================
# STEP 4 - FORMAT USED CITATIONS
# =========================================================

def format_used_citations(citations):
    """Format source information for display."""

    formatted = []

    for citation in citations:

        formatted.append({
            "source_label": citation.get("source_label"),
            "file": citation.get("file"),
            "page": citation.get("page"),
            "chunk": citation.get("chunk")
        })

    return formatted


# =========================================================
# STEP 5 - GENERATE RAG ANSWER
# =========================================================

def generate_rag_answer(
    question,
    top_k=5,
    max_words=3000,
    model=DEFAULT_MODEL,
    temperature=0.1,
    num_predict=700
):
    """Generate an answer using retrieved research paper context."""

    print("\n" + "=" * 70)
    print("RESEARCHFLOW AI - RAG ANSWER GENERATION")
    print("=" * 70)

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    # -----------------------------------------------------
    # STEP 1 - RETRIEVE CONTEXT
    # -----------------------------------------------------

    print("\nSTEP 1 - RETRIEVING RESEARCH PAPER CONTEXT")

    rag_result = generate_rag_response(
        query=question,
        top_k=top_k,
        max_words=max_words
    )

    retrieved_chunks = rag_result.get(
        "retrieved_chunks",
        []
    )

    print("Retrieved chunks:", len(retrieved_chunks))

    # -----------------------------------------------------
    # STEP 2 - CHECK RELEVANCE
    # -----------------------------------------------------

    print("\nSTEP 2 - CHECKING RETRIEVAL RELEVANCE")

    evidence = check_retrieval_evidence(retrieved_chunks)

    print(
        "Highest Cross-Encoder score:",
        evidence["highest_score"]
    )

    print(
        "Relevance threshold:",
        evidence["threshold"]
    )

    print("Evidence status:", evidence["reason"])

    if not evidence["supported"]:

        print("\nINSUFFICIENT INFORMATION")
        print(INSUFFICIENT_INFORMATION)

        return {
            "question": question,
            "answer": INSUFFICIENT_INFORMATION,
            "model": model,
            "sources": [],
            "citations": [],
            "formatted_citations": [],
            "retrieved_chunks": retrieved_chunks,
            "evidence": evidence,
            "llm_generation_skipped": True,
            "generation_completed": False
        }

    # -----------------------------------------------------
    # STEP 3 - PREPARE GROUNDED PROMPT
    # -----------------------------------------------------

    print("\nSTEP 3 - PREPARING GROUNDED PROMPT")

    context = rag_result.get("context", "")

    if not isinstance(context, str) or not context.strip():

        return {
            "question": question,
            "answer": INSUFFICIENT_INFORMATION,
            "model": model,
            "sources": [],
            "citations": [],
            "formatted_citations": [],
            "retrieved_chunks": retrieved_chunks,
            "evidence": evidence,
            "llm_generation_skipped": True,
            "generation_completed": False
        }

    final_prompt = f"""
RESEARCH PAPER CONTEXT:

{context}

USER QUESTION:

{question}

INSTRUCTIONS:

Answer using only the supplied research paper context.

1. Give a direct and accurate answer.
2. Use clear and simple English.
3. Do not introduce outside information.
4. Do not invent facts.
5. Cite every factual paragraph.
6. Use only source labels provided in the context.
7. Use the exact format [Source N].
8. Multiple citations must use this format:
   [Source 1, Source 2]
9. Never invent source numbers.
10. Do not use parentheses for citations.
11. Place citations at the end of relevant paragraphs.
12. If the context is insufficient, say so clearly.

Generate the answer now.
"""

    # -----------------------------------------------------
    # STEP 4 - GENERATE WITH OLLAMA
    # -----------------------------------------------------

    print("\nSTEP 4 - GENERATING ANSWER WITH LOCAL LLM")

    llm_result = generate_with_ollama(
        prompt=final_prompt,
        model=model,
        system=SYSTEM_INSTRUCTIONS,
        temperature=temperature,
        num_predict=num_predict,
        timeout=300
    )

    answer = llm_result.get("response", "")

    # Debugging: inspect the original model response.
    print("\nRAW LLM ANSWER:")
    print(answer)

    # -----------------------------------------------------
    # STEP 5 - VALIDATE CITATIONS
    # -----------------------------------------------------

    print("\nSTEP 5 - VALIDATING INLINE CITATIONS")

    source_metadata = rag_result.get("citations", [])

    answer, citations_used = validate_inline_citations(
        answer,
        source_metadata
    )

    print("Valid citations used:", len(citations_used))

    # -----------------------------------------------------
    # STEP 6 - CHECK ANSWER
    # -----------------------------------------------------

    if not answer.strip():

        answer = (
            "The model did not generate a usable answer. "
            "Please try the question again."
        )

    # -----------------------------------------------------
    # STEP 7 - FORMAT CITATIONS
    # -----------------------------------------------------

    formatted_citations = format_used_citations(
        citations_used
    )

    # -----------------------------------------------------
    # STEP 8 - STATISTICS
    # -----------------------------------------------------

    statistics = {
        "model": model,
        "temperature": temperature,
        "num_predict": num_predict,
        "prompt_tokens": llm_result.get("prompt_eval_count"),
        "generated_tokens": llm_result.get("eval_count"),
        "generation_duration": llm_result.get("total_duration"),
        "retrieved_chunks": len(retrieved_chunks),
        "context_words": len(context.split()),
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "highest_relevance_score": evidence["highest_score"],
        "valid_citations": len(citations_used)
    }

    # -----------------------------------------------------
    # STEP 9 - RETURN RESULT
    # -----------------------------------------------------

    return {
        "question": question,
        "answer": answer,
        "model": model,
        "sources": citations_used,
        "citations": citations_used,
        "formatted_citations": formatted_citations,
        "retrieved_chunks": retrieved_chunks,
        "evidence": evidence,
        "statistics": statistics,
        "llm_generation_skipped": False,
        "generation_completed": True
    }


# =========================================================
# STEP 10 - DISPLAY ANSWER
# =========================================================

def display_rag_answer(result):

    print("\n" + "=" * 70)
    print("GENERATED ANSWER")
    print("=" * 70)

    print(result["answer"])

    print("\nSOURCE CITATIONS")

    citations = result.get("formatted_citations", [])

    if citations:

        for citation in citations:

            print("\n[" + str(citation["source_label"]) + "]")
            print("File:", citation["file"])
            print("Page:", citation["page"])
            print("Chunk:", citation["chunk"])

    else:
        print("No valid inline citations were generated.")

    print("\nSTATISTICS")

    for key, value in result.get("statistics", {}).items():
        print(f"{key}: {value}")


# =========================================================
# STEP 11 - MAIN TEST
# =========================================================

def main():

    question = "What is generative AI?"

    result = generate_rag_answer(
        question=question,
        top_k=5,
        temperature=0.1,
        num_predict=700
    )

    display_rag_answer(result)

    assert result["answer"], "Answer is empty."

    assert result["evidence"]["supported"], (
        "Relevant evidence was not found."
    )

    assert result["generation_completed"], (
        "LLM generation did not complete."
    )

    print("\nANSWER GENERATION TEST PASSED!")


if __name__ == "__main__":
    main()
