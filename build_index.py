"""Build a vector index from the text documents in the data/ folder.

Each document is split into chunks by clauses, every chunk is embedded with
Gemini (gemini-embedding-001), and the result is saved to index/:
  index/vectors.npy  - normalized embedding vectors
  index/chunks.json  - chunk texts with their source file names
"""

import json
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
INDEX_DIR = PROJECT_DIR / "index"
MODEL = "gemini-embedding-001"
DIMENSIONS = 768
MAX_CHUNK_CHARS = 1500
BATCH_SIZE = 20
MAX_RETRIES = 5


# Section numbers in the source use the Cyrillic letter "І" as the Roman one.
SECTION_RE = re.compile(r"^[IVXІ]+\.\s")
CLAUSE_RE = re.compile(r"^\d+\.\d+\.\s")


def split_into_clauses(text: str) -> list[tuple[str, list[str]]]:
    """Group lines into clauses (e.g. "3.24. ...") with their section heading."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    clauses: list[tuple[str, list[str]]] = []
    section = ""
    current: list[str] = []
    for line in lines:
        if SECTION_RE.match(line):
            if current:
                clauses.append((section, current))
                current = []
            section = line
            continue
        if CLAUSE_RE.match(line) and current:
            clauses.append((section, current))
            current = []
        current.append(line)
    if current:
        clauses.append((section, current))
    return clauses


def split_into_chunks(text: str) -> list[str]:
    """Split text by clauses; every chunk starts with its section and clause heading.

    A clause longer than MAX_CHUNK_CHARS is split into parts, and each part
    repeats the beginning of the clause so the search still finds it.
    """
    chunks: list[str] = []
    for section, lines in split_into_clauses(text):
        head = f"{section}\n" if section else ""
        body = ""
        for line in lines:
            while len(line) > MAX_CHUNK_CHARS:
                chunks.append(head + line[:MAX_CHUNK_CHARS])
                line = line[MAX_CHUNK_CHARS:]
            if body and len(head) + len(body) + len(line) + 1 > MAX_CHUNK_CHARS:
                chunks.append(head + body)
                body = lines[0][:200] + " (continued)"
            body = f"{body}\n{line}" if body else line
        chunks.append(head + body)
    return chunks


def embed_batch(client: genai.Client, texts: list[str]) -> np.ndarray:
    """Embed a batch of texts, retrying when the free-tier rate limit is hit."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = client.models.embed_content(
                model=MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=DIMENSIONS,
                ),
            )
            vectors = np.array([e.values for e in result.embeddings])
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        except errors.APIError as error:
            if error.code != 429 or attempt == MAX_RETRIES:
                raise
            wait = 15 * attempt
            print(f"Rate limit reached, waiting {wait} s...")
            time.sleep(wait)


def main() -> None:
    load_dotenv()
    client = genai.Client()

    chunks: list[dict] = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for chunk in split_into_chunks(text):
            chunks.append({"source": path.name, "text": chunk})
    if not chunks:
        raise SystemExit(f"No .txt files found in {DATA_DIR}/")
    print(f"Chunks to embed: {len(chunks)}")

    batches = []
    for start in range(0, len(chunks), BATCH_SIZE):
        texts = [c["text"] for c in chunks[start:start + BATCH_SIZE]]
        batches.append(embed_batch(client, texts))
        print(f"Embedded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", np.vstack(batches))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Index saved to {INDEX_DIR}/")


if __name__ == "__main__":
    main()
