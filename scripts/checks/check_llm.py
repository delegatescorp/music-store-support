"""Phase 1 check 2: one OpenAI call with one tool attached; confirm the model calls it."""
import os

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


@tool
def get_tracks_by_artist(artist: str) -> str:
    """Look up tracks by an artist in the music store catalog."""
    return "[]"


llm = ChatOpenAI(
    model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=float(os.environ.get("OPENAI_TEMPERATURE", "0")),
    timeout=30,
)
reply = llm.bind_tools([get_tracks_by_artist]).invoke("Do you have any songs by AC/DC?")

print(f"Model: {reply.response_metadata.get('model_name')}")
print(f"Tool calls: {[(c['name'], c['args']) for c in reply.tool_calls]}")
print(f"Tokens: {reply.usage_metadata}")
ok = any(c["name"] == "get_tracks_by_artist" for c in reply.tool_calls)
print("CHECK 2 PASSED" if ok else "CHECK 2 FAILED")
