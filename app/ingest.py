"""Turn policy Markdown files into chunks we can search and cite."""

import re
from dataclasses import dataclass
from pathlib import Path

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"

# Matches "## 4. Accommodation": group 1 is the number, group 2 is the heading.
SECTION_HEADING = re.compile(r"^## +(\d+)\. +(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    doc_id: str     # file name without .md, e.g. "04_business_travel_policy"
    doc_title: str  # text of the "# ..." line
    section: str    # top-level section number as a string, e.g. "4"
    heading: str    # section heading without the number, e.g. "Accommodation"
    text: str       # section body, copied exactly from the source


def parse_policy(doc_id: str, raw: str) -> list[Chunk]:
    """Split one policy document into one Chunk per "## N. Heading" section."""
    doc_title = ""
    for line in raw.splitlines():
        if line.startswith("# "):
            doc_title = line.removeprefix("# ").strip()
            break

    if not doc_title:
        raise ValueError("Policy document is missing a Markdown title")

    matches = list(SECTION_HEADING.finditer(raw))

    chunks = []
    for i, match in enumerate(matches):
        # The body runs from the end of this heading to the start of the next one.
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)

        chunks.append(Chunk(
            doc_id=doc_id,
            doc_title=doc_title,
            section=match.group(1),
            heading=match.group(2).strip(),
            text=raw[body_start:body_end].strip(),
        ))
    return chunks


def load_policies(policies_dir: Path = POLICIES_DIR) -> list[Chunk]:
    """Read every .md file in policies_dir, in name order, and return all chunks."""
    chunks = []
    for file_path in sorted(policies_dir.glob("*.md")):
        doc_id = file_path.stem
        raw_content = file_path.read_text(encoding="utf-8")
        chunks.extend(parse_policy(doc_id, raw_content))

    if not chunks:
        raise ValueError("No policy chunks found in the specified directory.")
    return chunks


if __name__ == "__main__":
    for chunk in load_policies():
        print(f"{chunk.doc_id}#{chunk.section}  {chunk.heading}  ({len(chunk.text)} chars)")
