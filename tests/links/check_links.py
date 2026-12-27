"""Check local Markdown links and reject links that pin this repository's history."""
from html import unescape
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
INLINE = re.compile(r'\]\(\s*(?:<([^>\n]+)>|((?:[^\s()\\]|\\.|\([^()\n]*\))+))(?:\s+["\'][^\n]*?["\'])?\s*\)')
REFERENCE = re.compile(r'^ {0,3}\[[^\]\n]+\]:\s*(?:<([^>\n]+)>|(\S+))', re.M)
HTML = re.compile(r'<(?:img|a)\b[^>]*?\b(?:src|href)=["\']([^"\']+)["\']', re.I)
COMMIT_LINK = re.compile(
    r"(?:(?:www\.)?github\.com/rislanov/qwenstein/(?:blob|tree|commit|raw|blame)/"
    r"|raw\.githubusercontent\.com/rislanov/qwenstein/)[0-9a-f]{7,40}(?:/|$)", re.I)


def visible(text):
    fence = None
    for line in re.sub(r"<!--.*?-->", "", text, flags=re.S).splitlines():
        marker = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if fence:
            if marker and marker[1].startswith(fence) and not line[marker.end():].strip():
                fence = None
        elif marker:
            fence = marker[1]
        else:
            yield line


def anchors(text):
    result = set(re.findall(r'<[a-zA-Z][^>]*?\b(?:name|id)=["\']([^"\']+)["\']', text))
    previous = ""
    for line in text.splitlines():
        heading = re.match(r"^ {0,3}#{1,6}\s+(.+)", line)
        title = heading[1] if heading else previous if re.fullmatch(r" {0,3}(?:=+|-+)\s*", line) else ""
        previous = line
        if title.strip():
            title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
            title = unescape(re.sub(r"<[^>]+>", "", title))
            slug = re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-")
            key = slug
            count = 0
            while key in result:
                count += 1
                key = f"{slug}-{count}"
            result.add(key)
    return result


def check(docs, tracked):
    paths = set(tracked)
    for name in tracked:
        paths.update(str(parent) for parent in PurePosixPath(name).parents)
    pages = {name: "\n".join(visible(text)) for name, text in docs.items()}
    ids = {name: anchors(text) for name, text in pages.items()}
    failures = []
    for source, text in pages.items():
        text = re.sub(r"(`+)[^`\n]*?\1", "", text)
        for pattern in (INLINE, REFERENCE, HTML):
            for match in pattern.finditer(text):
                link = next(group for group in match.groups() if group)
                url = urlsplit(unescape(re.sub(r"\\([()])", r"\1", link)))
                path = unquote(url.path)
                if url.scheme in {"http", "https", "mailto", "tel", "data"} or url.netloc:
                    if url.hostname and COMMIT_LINK.match(url.hostname + path):
                        failures.append(f"{source}: {link}")
                    continue
                if path.startswith("/"):
                    path = path.lstrip("/") or "."
                elif path:
                    path = posixpath.join(posixpath.dirname(source), path)
                dest = posixpath.normpath(path or source)
                if (url.scheme or dest not in paths
                        or (url.fragment and dest in ids and unquote(url.fragment) not in ids[dest])):
                    failures.append(f"{source}: {link}")
    return failures


if __name__ == "__main__":
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")[:-1]
    docs = {name: (ROOT / name).read_text(encoding="utf-8-sig")
            for name in tracked if name.lower().endswith(".md")}
    if not docs:
        raise SystemExit("No tracked Markdown")
    issues = check(docs, tracked)
    if issues:
        raise SystemExit("\n".join(issues))
    print(f"Checked links in {len(docs)} tracked Markdown files")
