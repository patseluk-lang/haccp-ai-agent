"""Answer questions about the indexed documents (RAG).

For each question: embed it, find the most similar chunks in index/,
add their neighbouring chunks, and ask Gemini to answer using only them.
"""

import json
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

INDEX_DIR = Path(__file__).resolve().parent / "index"
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash"
DIMENSIONS = 768
TOP_K = 10
NEIGHBOURS = 1
REQUEST_TIMEOUT_MS = 120_000
MAX_RETRIES = 5
# 429: rate limit, 503: model overloaded, 504: server timeout. All are temporary.
RETRY_CODES = (429, 503, 504)

PROMPT_TEMPLATE = """You are an assistant for food safety (HACCP) regulations.
Answer the question using ONLY the context below.
If the context does not contain the answer, say that the documents do not cover it.
Answer in the language of the question and name the clause numbers you rely on.

Context:
{context}

Question: {question}"""


def load_index() -> tuple[np.ndarray, list[dict]]:
    if not (INDEX_DIR / "vectors.npy").exists():
        raise SystemExit("Index not found. Run first: python build_index.py")
    vectors = np.load(INDEX_DIR / "vectors.npy")
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    return vectors, chunks


def with_retries(call):
    """Run an API call, waiting and retrying on temporary errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return call()
        except errors.APIError as error:
            # A daily quota is not reset by waiting a minute, so do not retry it.
            daily_quota = "PerDay" in str(error)
            if error.code not in RETRY_CODES or daily_quota or attempt == MAX_RETRIES:
                raise
            wait = 15 * attempt
            print(f"Gemini API error {error.code}, retrying in {wait} s...")
            time.sleep(wait)


def embed_question(client: genai.Client, question: str) -> np.ndarray:
    result = with_retries(lambda: client.models.embed_content(
        model=EMBED_MODEL,
        contents=[question],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=DIMENSIONS,
        ),
    ))
    vector = np.array(result.embeddings[0].values)
    return vector / np.linalg.norm(vector)


def find_relevant(question_vector, vectors, chunks) -> list[dict]:
    """Return the TOP_K most similar chunks, each with its score and position."""
    scores = vectors @ question_vector
    best = np.argsort(scores)[::-1][:TOP_K]
    return [{**chunks[i], "index": int(i), "score": float(scores[i])} for i in best]


def expand_with_neighbours(found: list[dict], chunks: list[dict]) -> list[dict]:
    """Add NEIGHBOURS chunks before and after every hit, in document order.

    Clauses that belong together (e.g. a list of principles) often sit next to
    each other, so a hit on one clause also brings in its neighbours.
    """
    positions = set()
    for hit in found:
        for i in range(hit["index"] - NEIGHBOURS, hit["index"] + NEIGHBOURS + 1):
            if 0 <= i < len(chunks) and chunks[i]["source"] == hit["source"]:
                positions.add(i)
    return [chunks[i] for i in sorted(positions)]


def answer(client: genai.Client, question: str, found: list[dict]) -> None:
    """Stream the answer to the console as it is generated."""
    context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in found)
    stream = client.models.generate_content_stream(
        model=CHAT_MODEL,
        contents=PROMPT_TEMPLATE.format(context=context, question=question),
    )
    for part in stream:
        if part.text:
            print(part.text, end="", flush=True)
    print()


def main() -> None:
    load_dotenv()
    client = genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    vectors, chunks = load_index()
    print("Ask a question (empty line to exit).")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        try:
            found = find_relevant(embed_question(client, question), vectors, chunks)
            print("\nSearching done, generating the answer...\n")
            answer(client, question, expand_with_neighbours(found, chunks))
        except errors.APIError as error:
            print(f"\nGemini API error: {error}")
            continue
        print("\nSources: " + ", ".join(
            f"{c['source']} ({c['score']:.2f})" for c in found
        ))


if __name__ == "__main__":
    main()
