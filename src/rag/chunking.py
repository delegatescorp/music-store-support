"""Split the help articles (Markdown) into one chunk per '## ' section."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
MAX_CHUNK_CHARS = 1200  # longer sections are split at paragraph breaks


@dataclass(frozen=True)
class Chunk:
    id: str        # "<file stem>#<n>", stable while the article's sections stay the same
    article: str   # the article's "# " title
    section: str   # the section's "## " heading
    source: str    # the file name
    text: str      # the section body

    @property
    def indexed_text(self) -> str:
        """What gets embedded and keyword-indexed: title and heading carry most of the meaning."""
        return f"{self.article}. {self.section}. {self.text}"


def _split_long(body: str) -> list[str]:
    if len(body) <= MAX_CHUNK_CHARS:
        return [body]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        if current and len(current) + len(para) + 2 > MAX_CHUNK_CHARS:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    return parts + ([current] if current else [])


def chunk_markdown(markdown: str, source: str) -> list[Chunk]:
    title_match = re.search(r"^# (.+)$", markdown, re.M)
    article = title_match.group(1).strip() if title_match else Path(source).stem.replace("-", " ").capitalize()
    stem = Path(source).stem
    chunks: list[Chunk] = []
    for match in re.finditer(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", markdown, re.M | re.S):
        section, body = match.group(1).strip(), match.group(2).strip()
        for part in _split_long(body):
            if part:
                chunks.append(Chunk(f"{stem}#{len(chunks)}", article, section, source, part))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), path.name))
    if not chunks:
        raise ValueError(f"No help articles found in {docs_dir}")
    return chunks


def corpus_hash(chunks: list[Chunk]) -> str:
    """Changes whenever any chunk changes, so the vector index knows to rebuild."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.id}\x00{chunk.indexed_text}\x00".encode())
    return digest.hexdigest()[:16]
