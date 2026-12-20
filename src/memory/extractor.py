"""Find explicit music preferences in what the customer wrote. Questions and requests are not preferences."""
from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.memory.schemas import PreferenceExtraction

PreferenceExtractor = Callable[[list[str]], list[str]]

PREFERENCE_PROMPT = """\
You read messages written by a customer of a digital music store and pick out EXPLICIT statements
of the customer's own music taste.

SAVE a preference only when the customer states, about themselves, that they like, love, enjoy,
prefer, are a fan of, or mostly listen to a genre, artist, album or song. Examples:
- "I really love jazz and AC/DC." -> ["jazz", "AC/DC"]
- "AC/DC is my favourite band." -> ["AC/DC"]
- "I'm a big Miles Davis fan, and I listen to a lot of blues." -> ["Miles Davis", "blues"]

DO NOT SAVE:
- Questions: "Do you have jazz?", "What rock albums do you have?", "Is there any Queen?" -> []
- Requests or searches: "Show me songs by Metallica", "Recommend something", "Find Yesterday" -> []
- Dislikes: "I can't stand country" -> []
- Other people's taste: "My brother loves metal" -> []
- Anything that is not music taste: IDs, emails, phone numbers, invoices, greetings -> []
- A preference stated only inside a question: "I love jazz, do you have any?" -> ["jazz"] (the
  statement "I love jazz" counts; the question does not add anything else).

Write each preference as a short name only (the genre, artist, album or song), spelled as the
customer wrote it. Never add anything the customer did not say. If there is nothing to save,
return an empty list.
"""


def llm_preference_extractor(model: BaseChatModel) -> PreferenceExtractor:
    structured = model.with_structured_output(PreferenceExtraction)

    def extract(texts: list[str]) -> list[str]:
        if not texts:
            return []
        numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
        result = structured.invoke(
            [SystemMessage(PREFERENCE_PROMPT), HumanMessage(f"Customer messages:\n{numbered}")]
        )
        return list(result.music_preferences) if result else []

    return extract
