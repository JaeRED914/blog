#!/usr/bin/env python3
"""Supply stable creation dates to Quartz for pages without an explicit date."""

import re
import subprocess
from pathlib import Path


def add_creation_date(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    frontmatter = re.match(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", text, re.DOTALL)
    if frontmatter and re.search(r"(?m)^created\s*:", frontmatter.group(1)):
        return

    history = subprocess.run(
        ["git", "log", "--follow", "--format=%aI", "--", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not history:
        raise RuntimeError(f"No Git history found for {path}")

    created = history[-1]
    field = f'created: "{created}"\n'
    if frontmatter:
        text = text[:4] + field + text[4:]
    else:
        text = f"---\n{field}---\n\n" + text
    path.write_text(text, encoding="utf-8")
    print(f"{path}: {created}")


for markdown_file in sorted(Path("content").rglob("*.md")):
    add_creation_date(markdown_file)
