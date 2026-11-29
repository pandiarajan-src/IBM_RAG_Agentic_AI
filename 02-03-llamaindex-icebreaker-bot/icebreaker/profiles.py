"""Step 1 - Turn a profile (plain text) into LlamaIndex Documents, one per section.

Analogy: a mailroom clerk who opens each envelope, splits the contents into labelled
index cards (About, Experience, Interests...) and writes the person's name on every card,
so a card still makes sense when it is pulled out of the pile on its own.
"""
import re
from pathlib import Path

from llama_index.core import Document

MAX_CHARS = 20_000                                   # guard against someone pasting a whole book
FIELD_RE = re.compile(r"^(Name|Headline|Location):\s*(.+)$", re.IGNORECASE)
SECTION_RE = re.compile(r"^([A-Z][A-Za-z &]{1,30}):\s*$")    # a line like "Interests:"


class ProfileError(ValueError):
    """A profile we cannot use. The message is safe to show to the user."""


def parse_profile(text: str, name: str | None = None, source: str = "pasted") -> list[Document]:
    """Parse 'Name:/Headline:' fields and 'Section:' blocks. Free text becomes one 'Profile' section."""
    if len(text) > MAX_CHARS:
        raise ProfileError(f"That profile is too long ({len(text):,} characters; the limit is {MAX_CHARS:,}).")

    fields: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if current is None and (m := FIELD_RE.match(line)):
            fields[m.group(1).lower()] = m.group(2).strip()
        elif m := SECTION_RE.match(line):
            current = m.group(1).strip().title()
            sections.setdefault(current, [])
        else:
            sections.setdefault(current or "Profile", []).append(line)

    person = (name or fields.get("name") or "").strip()
    if not person:
        raise ProfileError("Add a name: either a 'Name: ...' line in the text or the name box.")
    sections = {title: lines for title, lines in sections.items() if lines}
    if not sections:
        raise ProfileError(f"The profile for {person} has no content.")

    details = ", ".join(v for v in (fields.get("headline"), fields.get("location")) if v)
    who = f"{person} ({details})" if details else person

    return [
        Document(
            # Self-contained card: the person is named on every chunk.
            text=f"{who} - {title}:\n" + "\n".join(lines),
            metadata={"person": person, "section": title, "source": source},
            excluded_embed_metadata_keys=["source"],
            excluded_llm_metadata_keys=["source"],
        )
        for title, lines in sections.items()
    ]


def load_profile_dir(folder: str | Path) -> list[list[Document]]:
    """One list of Documents per *.txt file in the folder (one file = one person)."""
    files = sorted(Path(folder).glob("*.txt"))
    if not files:
        raise ProfileError(f"No .txt profiles found in {folder}")
    return [parse_profile(f.read_text(encoding="utf-8"), source=f.name) for f in files]
