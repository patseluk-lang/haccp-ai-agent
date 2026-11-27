"""MCP server that exposes the HACCP regulations search as a tool.

An MCP client (e.g. the Claude desktop app or MCP Inspector) calls
`search_haccp_regulations`, gets the relevant clauses, and its own
model writes the answer.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp.server import MCPServer

from ask import (
    REQUEST_TIMEOUT_MS,
    embed_question,
    expand_with_neighbours,
    find_relevant,
    load_index,
)

# The client may start the server from another folder, so use absolute paths.
PROJECT_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_DIR)
load_dotenv(PROJECT_DIR / ".env")

client = genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
vectors, chunks = load_index()

mcp = MCPServer("haccp-regulations")


@mcp.tool()
def search_haccp_regulations(question: str) -> str:
    """Search Ukrainian HACCP regulations (Order No. 590 of the Ministry of
    Agrarian Policy) and return the clauses relevant to the question.

    Use it for questions about HACCP principles, prerequisite programmes,
    critical control points, verification and record keeping.
    """
    found = find_relevant(embed_question(client, question), vectors, chunks)
    context = expand_with_neighbours(found, chunks)
    return "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in context)


if __name__ == "__main__":
    mcp.run()
