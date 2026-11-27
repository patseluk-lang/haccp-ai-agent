"""Chat agent that decides on its own when to search the HACCP regulations.

Gemini gets the search as a tool (automatic function calling): for each
message it chooses whether to call the tool, with what query and how many
times, and then answers. The chat keeps context between messages.
"""

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from ask import (
    CHAT_MODEL,
    REQUEST_TIMEOUT_MS,
    embed_question,
    expand_with_neighbours,
    find_relevant,
    load_index,
    with_retries,
)

MAX_TOOL_CALLS = 5

SYSTEM_INSTRUCTION = """You are an assistant on Ukrainian food safety (HACCP) regulations.
For any question about HACCP requirements, call search_haccp_regulations first;
you may call it several times with different queries.
Answer only from the returned clauses and name the clause numbers.
If the clauses do not contain the answer, say so.
Answer in the language of the user.
Write plain text for a console: no Markdown, no asterisks or # headings;
use numbered lines and hyphens for lists; do not use the long dash, write a hyphen or a comma instead."""

load_dotenv()
client = genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
vectors, chunks = load_index()


def search_haccp_regulations(query: str) -> str:
    """Search Ukrainian HACCP regulations (Order No. 590) and return relevant clauses.

    Args:
        query: What to look for, e.g. "corrective actions for critical control points".
    """
    print(f"  [tool] search_haccp_regulations: {query}")
    found = find_relevant(embed_question(client, query), vectors, chunks)
    context = expand_with_neighbours(found, chunks)
    return "\n\n---\n\n".join(c["text"] for c in context)


def main() -> None:
    chat = client.chats.create(
        model=CHAT_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[search_haccp_regulations],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=MAX_TOOL_CALLS
            ),
        ),
    )
    print("HACCP agent. Ask a question (empty line to exit).")
    while True:
        message = input("\n> ").strip()
        if not message:
            break
        try:
            response = with_retries(lambda: chat.send_message(message))
        except errors.APIError as error:
            print(f"\nGemini API error: {error}")
            continue
        print("\n" + (response.text or ""))


if __name__ == "__main__":
    main()
