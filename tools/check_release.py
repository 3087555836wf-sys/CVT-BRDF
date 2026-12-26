"""Offline, conservative file and text review. Run from a clean candidate tree."""

import re
import sys
from pathlib import Path

ALLOWED = {".py", ".md", ".csv", ".xml", ".json", ".toml", ".yml", ".txt"}
EXTRA = {".gitignore", "LICENSE"}
BLOCKED = {"Release_Audit", "__pycache__", ".venv", "build", "dist", ".env", "private"}
RULES = {
    "drive or home directory": r"(?i)(?:[a-z]:[\\/]+(?:[^/\\\s]+[\\/])|/(?:users|home|root|mnt|tmp)/[\w.-]+/)",
    "private-key header": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "credential": r"(?i)(?:github_pat_|gh[pousr]_|sk-proj-|AKIA)[A-Za-z\d_-]{14,}",
    "assignment": r'(?i)(?:password|access_token|client_secret|api_key)\s*[:=]\s*["\x27]?[A-Za-z0-9+/_.-]{6,}',
    "remote target": r"(?i)\b(?:ssh|sftp|ftp)://|https?://[^/\s]+:[^/\s@]+@",
    "numeric address": r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])",
}


def inspect(folder):
    problems = []
    for file in folder.rglob("*"):
        rel = file.relative_to(folder)
        if ".git" in rel.parts:
            continue
        if file.is_symlink():
            problems.append((rel, "link"))
            continue
        if not file.is_file():
            continue
        if (
            set(rel.parts) & BLOCKED
            or file.stat().st_size > 3_000_000
            or (file.suffix not in ALLOWED and file.name not in EXTRA)
        ):
            problems.append((rel, "unexpected file"))
            continue
        data = file.read_text(encoding="utf-8-sig")
        if "\x00" in data or not data.isascii():
            problems.append((rel, "unreviewed text encoding"))
        for i, line in enumerate(data.splitlines(), 1):
            for label, pattern in RULES.items():
                if label == "numeric address" and ("==" in line or "version =" in line):
                    continue
                if re.search(pattern, re.sub(r"https?://", "", line)):
                    problems.append((rel, i, label))
    return problems


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    problems = inspect(root)
    for item in problems:
        print(*item)
    if problems:
        raise SystemExit(1)
    print(
        "No blocked files or text patterns found. Manual rights review is still required."
    )
