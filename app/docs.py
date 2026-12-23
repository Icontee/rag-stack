"""Download the Kubernetes docs, clean them and split them into chunks."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

DOCS_DIR = "content/en/docs/concepts"
GLOSSARY_DIR = "content/en/docs/reference/glossary"
EXAMPLES_DIR = "content/en/examples"

# The embedding model reads at most 512 tokens, so chunks must stay short.
MAX_CHARS = 1200

HEADINGS = {
    "whatsnext": "What's next",
    "prerequisites": "Before you begin",
    "seealso": "See also",
}


@dataclass(frozen=True)
class Chunk:
    title: str    # page title
    section: str  # headings above the text, e.g. "Pod lifetime > Pod phase"
    url: str      # link to the exact section, used for citations
    part: int     # position within the section
    text: str

    @property
    def embed_text(self) -> str:
        """Text to embed. The headings tell the model what the text is about."""
        header = f"{self.title} > {self.section}" if self.section else self.title
        return f"{header}\n\n{self.text}"


# ---------- download ----------

def download(repo: str, ref: str, dest: Path) -> None:
    """Fetch one commit, and only the folders we need."""

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(dest), *args], check=True)

    dest.mkdir(parents=True, exist_ok=True)
    git("init", "--quiet")
    git("remote", "add", "origin", repo)
    git("sparse-checkout", "set", DOCS_DIR, GLOSSARY_DIR, EXAMPLES_DIR)
    git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", ref)
    git("-c", "advice.detachedHead=false", "checkout", "--quiet", "FETCH_HEAD")


# ---------- clean ----------

def split_front_matter(raw: str) -> tuple[dict, str]:
    """Separate the YAML block at the top of a page from its body."""
    match = re.match(r"---\s*\n(.*?)\n---\s*(?:\n|$)", raw, re.S)
    if not match:
        return {}, raw
    return yaml.safe_load(match[1]) or {}, raw[match.end():]


class Cleaner:
    """Turns Hugo shortcodes such as {{< note >}} into plain Markdown."""

    SHORTCODE = re.compile(r"\{\{[<%]\s*(/?)\s*([\w-]+)(.*?)/?\s*[>%]\}\}", re.S)

    def __init__(self, root: Path):
        self.root = root
        match = re.search(r'^version = "v([\d.]+)"', (root / "hugo.toml").read_text(), re.M)
        if not match:
            raise ValueError("Kubernetes version not found in hugo.toml")
        self.version = match[1]

    def clean(self, text: str, depth: int = 0) -> str:
        # Diagram source and editor comments don't help answer questions.
        for name in ("mermaid", "comment"):
            text = re.sub(
                rf"\{{\{{[<%]\s*{name}\b.*?[>%]\}}\}}.*?\{{\{{[<%]\s*/\s*{name}\s*[>%]\}}\}}",
                "", text, flags=re.S,
            )
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        text = self.SHORTCODE.sub(lambda m: self._replace(m, depth), text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _replace(self, match: re.Match, depth: int) -> str:
        closing, name, raw = match.groups()
        if closing:
            return "\n```\n" if name == "highlight" else ""

        args = dict(re.findall(r'([\w-]+)="([^"]*)"', raw))
        words = raw.replace('"', "").split()
        first = words[0] if words else ""

        if name == "glossary_tooltip":
            return args.get("text") or args.get("term_id", "").replace("-", " ")
        if name == "glossary_definition":
            return self._glossary(args, depth)
        if name in ("code_sample", "example"):
            return self._example(args.get("file", ""))
        if name == "heading":
            return HEADINGS.get(first, first.capitalize())
        if name == "param" and first == "version":
            return f"v{self.version}"
        if name == "skew":
            return self.version
        if name == "highlight":
            return f"\n```{first}\n"
        if name in ("note", "caution", "warning"):
            return f"{name.capitalize()}: "
        if name == "alert":
            return f"{args.get('title', 'Note')}: "
        if name == "tab":
            return f"{args.get('name', '')}:\n"
        if name == "table":
            return args.get("caption", "")
        if name == "details":
            return args.get("summary", "")
        if name == "link":
            return args.get("text", "")
        return ""  # layout only, e.g. feature-state, figure, tabs

    def _glossary(self, args: dict, depth: int) -> str:
        path = self.root / GLOSSARY_DIR / f"{args.get('term_id', '')}.md"
        if depth > 2 or not path.is_file():
            return ""
        _, body = split_front_matter(path.read_text())
        if args.get("length") == "short":
            body = body.split("<!--more-->")[0]
        text = self.clean(body, depth + 1)
        prepend = args.get("prepend")
        return f"{prepend} {text[:1].lower()}{text[1:]}" if prepend else text

    def _example(self, file: str) -> str:
        path = self.root / EXAMPLES_DIR / file.lstrip("/")
        if not path.is_file():
            return ""
        return f"\n```{path.suffix.lstrip('.')}\n{path.read_text().strip()}\n```\n"


# ---------- split ----------

def page_url(path: Path) -> str:
    """content/en/docs/a/b.md -> https://kubernetes.io/docs/a/b/"""
    parts = list(path.with_suffix("").parts[2:])
    if parts[-1] in ("_index", "index"):
        parts.pop()
    return f"https://kubernetes.io/{'/'.join(parts)}/"


def slugify(heading: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", heading.lower())
    return re.sub(r"\s", "-", slug.strip())


def split_sections(body: str) -> list[tuple[str, str, str]]:
    """Split a page at its headings into (heading path, anchor, text)."""
    sections, lines = [], []
    trail: list[tuple[int, str]] = []
    anchor, fence = "", ""

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append((" > ".join(name for _, name in trail), anchor, text))
        lines.clear()

    for line in body.splitlines():
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and not fence:
            fence = mark[1]
        elif mark and line.strip().startswith(fence) and not line.strip(" `~"):
            fence = ""

        # "#" inside a code block is a comment, not a heading.
        heading = None if fence else re.match(r"(#{1,6})\s+(.+?)\s*#*$", line)
        if not heading:
            lines.append(line)
            continue

        flush()
        level, name = len(heading[1]), heading[2]
        custom = re.search(r"\s*\{#([\w.-]+)[^}]*\}", name)
        if custom:
            name = name.replace(custom[0], "")
        name = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", name)
        name = name.replace("`", "").replace("*", "").strip()
        anchor = custom[1] if custom else slugify(name)
        trail = [item for item in trail if item[0] < level] + [(level, name)]

    flush()
    return sections


def split_blocks(text: str) -> list[str]:
    """Split into paragraphs, keeping each code block in one piece."""
    blocks, current, fence = [], [], ""
    for line in text.splitlines():
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and not fence:
            fence = mark[1]
        elif mark and line.strip().startswith(fence) and not line.strip(" `~"):
            fence = ""
        if line.strip() or fence:
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def split_long(block: str, limit: int) -> list[str]:
    """Break one oversized block at line ends, then at spaces if needed."""
    pieces, current = [], ""
    for line in block.splitlines():
        while len(line) > limit:
            cut = line.rfind(" ", 1, limit)
            cut = cut if cut > 0 else limit
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:cut])
            line = line[cut:].lstrip()
        if current and len(current) + len(line) + 1 > limit:
            pieces.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current.strip():
        pieces.append(current)
    return pieces


def pack(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Join neighbouring paragraphs until a chunk is full."""
    chunks, current = [], ""
    for block in split_blocks(text):
        pieces = [block] if len(block) <= limit else split_long(block, limit)
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > limit:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def load_chunks(root: Path) -> list[Chunk]:
    """Turn every page under DOCS_DIR into chunks."""
    cleaner, chunks = Cleaner(root), []
    for path in sorted((root / DOCS_DIR).rglob("*.md")):
        meta, body = split_front_matter(path.read_text())
        url = page_url(path.relative_to(root))
        title = str(meta.get("title") or path.stem)
        for section, anchor, text in split_sections(cleaner.clean(body)):
            link = f"{url}#{anchor}" if anchor else url
            for part, piece in enumerate(pack(text)):
                chunks.append(Chunk(title, section, link, part, piece))
    return chunks
