"""RAG composer — retrieve → assemble → generate → cite → grounding check.

Per the Evaluation Methodology Rule, the grounding criterion is:
`len(citations) > 0` is required when `answer` is not the empty-
retrieval sentinel. Every cited `chunk_id` must correspond to a
chunk in the top-`k` retrieved from Weaviate.

The generator call uses `do_sample=False` so retrieval and metric
reproducibility hold across runs.
"""
import re
from typing import Tuple

PROMPT_TEMPLATE = """\
You are answering a recipe question. Use ONLY the numbered sources below.
Cite each claim with the source number in square brackets, e.g. [1].
If the sources do not contain the answer, say: I cannot answer this from the available sources.

Sources:
{sources}

Question: {question}
Answer:"""

SENTINEL = "I cannot answer this from the available sources"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _clip_score(score: float) -> float:
    """Clip a score into [0.0, 1.0]."""
    return max(0.0, min(1.0, float(score)))


def _chunk_score(chunk: dict) -> float:
    """Convert Weaviate distance into similarity score."""
    additional = chunk.get("_additional", {})
    distance = additional.get("distance")

    if distance is None:
        return 0.0

    return _clip_score(1.0 - float(distance))


def _generator_text(output) -> str:
    """Normalize generator output into a plain answer string."""
    if isinstance(output, str):
        return output.strip()

    if isinstance(output, list) and output:
        first = output[0]

        if isinstance(first, dict):
            if "generated_text" in first:
                return str(first["generated_text"]).strip()

            if "text" in first:
                return str(first["text"]).strip()

        return str(first).strip()

    if isinstance(output, dict):
        if "generated_text" in output:
            return str(output["generated_text"]).strip()

        if "text" in output:
            return str(output["text"]).strip()

    return str(output).strip()


def assemble_prompt(question: str, chunks: list[dict]) -> Tuple[str, dict[int, dict]]:
    """Number the retrieved chunks 1..k and substitute into the prompt template.

    Returns (prompt_str, {citation_index: chunk_dict}).
    """
    numbered: dict[int, dict] = {}
    source_lines = []

    for index, chunk in enumerate(chunks, start=1):
        numbered[index] = chunk
        source_lines.append(f"[{index}] {chunk['text']}")

    sources = "\n".join(source_lines)

    prompt = PROMPT_TEMPLATE.format(
        sources=sources,
        question=question,
    )

    return prompt, numbered


def extract_citations(answer: str, numbered: dict[int, dict]) -> list[dict]:
    """Pull [N]-style markers from `answer` and resolve to retrieved chunks.

    Each return value is shaped {"chunk_id": int, "score": float}. Only
    indices that are present in `numbered` are returned; duplicates are
    de-duplicated.
    """
    citations = []
    seen_indices = set()

    for match in CITATION_PATTERN.finditer(answer):
        citation_index = int(match.group(1))

        if citation_index in seen_indices:
            continue

        if citation_index not in numbered:
            continue

        chunk = numbered[citation_index]

        citations.append(
            {
                "chunk_id": int(chunk["chunk_id"]),
                "score": _chunk_score(chunk),
            }
        )

        seen_indices.add(citation_index)

    return citations


def _sentinel_response() -> dict:
    """Return the grounded refusal response."""
    return {
        "answer": SENTINEL,
        "citations": [],
        "confidence": 0.0,
    }


def _retrieve_chunks(question: str, embedder, weaviate_client, k: int) -> list[dict]:
    """Retrieve top-k chunks from Weaviate using external embeddings."""
    vector = embedder.encode(question)

    if hasattr(vector, "tolist"):
        vector = vector.tolist()

    result = (
        weaviate_client.query
        .get("Chunk", ["text", "chunk_id"])
        .with_near_vector({"vector": vector})
        .with_additional(["distance"])
        .with_limit(k)
        .do()
    )

    return result.get("data", {}).get("Get", {}).get("Chunk", [])


def compose_rag(question: str, embedder, weaviate_client, generator, k: int = 4) -> dict:
    """Run the four-stage RAG pipeline.

    Returns a dict {"answer": str, "citations": list[dict], "confidence": float}.

    Grounding contract:
    - If Weaviate returns zero chunks → return SENTINEL with citations=[]
      and confidence=0.0.
    - If the generator returns text with no resolvable citation
      markers → also return SENTINEL with citations=[] and
      confidence=0.0.
    """
    retrieved = _retrieve_chunks(
        question=question,
        embedder=embedder,
        weaviate_client=weaviate_client,
        k=k,
    )

    if not retrieved:
        return _sentinel_response()

    prompt, numbered = assemble_prompt(question, retrieved)

    raw_output = generator(
        prompt,
        max_new_tokens=256,
        do_sample=False,
    )

    answer = _generator_text(raw_output)
    # flan-t5-base sometimes returns only a citation marker such as "[1]".
    # Keep the response grounded by expanding that marker into the cited chunk text.
    if CITATION_PATTERN.fullmatch(answer.strip()):
        citation_index = int(answer.strip()[1:-1])

        if citation_index in numbered:
            answer = f"{numbered[citation_index]['text']} [{citation_index}]"

    citations = extract_citations(answer, numbered)

    if not citations:
        return _sentinel_response()

    confidence = sum(citation["score"] for citation in citations) / len(citations)
    confidence = _clip_score(confidence)

    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
    }