# HACCP AI Agent

An AI agent that answers questions about Ukrainian food safety regulations (HACCP)
using Retrieval-Augmented Generation (RAG) over the official regulation text,
and exposes the search as an MCP tool for any MCP-compatible client.

The agent answers only from the regulation text and cites clause numbers.
If the retrieved clauses do not contain the answer, it says so instead of guessing.

## How it works

1. `build_index.py` splits each document in `data/` by its clauses (`3.24.`, `3.25.` ...),
   keeps the section heading with every chunk and embeds the chunks with
   `gemini-embedding-001`. Vectors go to `index/vectors.npy`, texts to `index/chunks.json`.
2. A question is embedded the same way and compared with all chunks
   (cosine similarity, NumPy). The 10 closest chunks are taken.
3. Each found chunk is extended with its neighbours. Clauses that belong together
   (for example the seven HACCP principles, 3.20 - 3.26) stand next to each other,
   so a question like "what are all the principles" gets the whole list.
4. The context goes to Gemini:
   - `ask.py` always searches once and streams the answer;
   - `agent.py` gives Gemini the search as a tool, and the model decides when to
     search, with which query and how many times (up to 5 per message);
   - `server.py` publishes the same search as an MCP tool, `search_haccp_regulations`.

Embedding and chat requests are retried when the free-tier rate limit (HTTP 429) is hit.

## Project structure

| File | Purpose |
| --- | --- |
| `check_api.py` | Checks that the Gemini API key works |
| `build_index.py` | Splits documents into clause-based chunks and builds the vector index |
| `ask.py` | Command-line RAG Q&A: retrieval + streamed answer |
| `agent.py` | Chat agent with automatic tool calling |
| `server.py` | MCP server exposing `search_haccp_regulations` |

## Requirements

- Python 3.10+ (developed on 3.14)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
- Node.js, only for testing the MCP server with MCP Inspector

## Setup (Windows, cmd)

```
git clone https://github.com/patseluk-lang/haccp-ai-agent.git
cd haccp-ai-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GEMINI_API_KEY=your_key_here
```

### Source document

The regulation text is not stored in this repository. Save it yourself as
`data/nakaz_590.txt` (UTF-8 plain text):

- Order of the Ministry of Agrarian Policy and Food of Ukraine No. 590 of 01.10.2012,
  "Requirements for the development, implementation and application of permanent
  procedures based on HACCP principles":
  https://zakon.rada.gov.ua/laws/show/z1704-12

Any other `.txt` documents placed in `data/` are indexed as well.

## Usage

Build the index (run again after changing documents):

```
python build_index.py
```

Ask questions with a single retrieval step:

```
python ask.py
```

Talk to the agent, which decides on its own when and how to search:

```
python agent.py
```

Each tool call is printed as `[tool] search_haccp_regulations: <query>`.

### MCP server

Test the server in MCP Inspector:

```
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe server.py
```

Connect a desktop MCP client by adding the server to its configuration
(use absolute paths):

```json
{
  "mcpServers": {
    "haccp-regulations": {
      "command": "D:\\path\\to\\haccp-ai-agent\\.venv\\Scripts\\python.exe",
      "args": ["D:\\path\\to\\haccp-ai-agent\\server.py"]
    }
  }
}
```

## Limitations

- On the Gemini API free tier, requests may be used by Google to improve its
  products. Do not index confidential documents on the free tier.
- Diagrams in the regulation appendices are images on the source website, so only
  their titles are included in the text.
- The index is a NumPy array searched in memory, which fits a few documents;
  a vector database would be the next step for a larger corpus.

## Tech stack

Python, Google Gemini API (`google-genai`), NumPy, Model Context Protocol
(`mcp` Python SDK), python-dotenv.
