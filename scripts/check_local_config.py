#!/usr/bin/env python3
"""Reject environment-specific data in tracked files.

Configuration that only works on one machine has a habit of arriving through
comments, docstrings, test fixtures, and config defaults, where it is invisible
in review and useless to everyone else. This check keeps it out.

    python scripts/check_local_config.py            # check tracked files
    python scripts/check_local_config.py --all      # include untracked

Rules are deliberately generic: developer home directories, IP literals,
private key paths, and credential assignments. If a value genuinely varies per
machine, read it from an environment variable or a config file the user
supplies, and point at an example template instead of hardcoding yours.

Exit status is 0 when clean and 1 otherwise, so this works as a CI step or a
pre-commit hook.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf",
    ".mp4", ".mov", ".webm", ".pth", ".safetensors", ".ckpt", ".bin", ".pt",
    ".whl", ".zip", ".tar", ".gz", ".so", ".pyc", ".db", ".sqlite3",
}

# Names that clearly stand in for "whatever your username is". A path under
# one of these is documentation, not someone's actual home directory.
PLACEHOLDER_USERS = (
    "user", "username", "USER", "you", "your", "youruser", "me", "myuser",
    "alice", "bob", "carol", "someone", "somebody", "example", "test",
    "testuser", "test-user", "foo", "bar", "name", "yourname", "login",
)
_PLACEHOLDER_ALT = "|".join(sorted(PLACEHOLDER_USERS, key=len, reverse=True))

RULES: list[tuple[str, re.Pattern, str]] = [
    (
        "home-directory",
        # A real person's home directory. Placeholder names and angle-bracket
        # or shell-variable forms are documentation and pass.
        re.compile(
            rf"/(?:home|home\d|Users)/(?!(?:{_PLACEHOLDER_ALT})/)"
            r"(?!\$|\{|<)[A-Za-z0-9._-]+/"
        ),
        "absolute path into someone's home directory; use a relative path, "
        "an environment variable, or a <placeholder>",
    ),
    (
        "ip-address",
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "IP literal; use a hostname or an ~/.ssh/config alias",
    ),
    (
        "private-key-path",
        # Only an absolute path to a specific person's key is a problem.
        # Referring to ~/.ssh/id_rsa in docs, or writing a throwaway ssh
        # config in a test, is normal and must not trip this.
        re.compile(
            rf"/(?:home|home\d|Users)/(?!(?:{_PLACEHOLDER_ALT})/)"
            r"[A-Za-z0-9._-]+/\.ssh/"
        ),
        "absolute path to a specific user's SSH key; let the SSH client "
        "resolve identities from ~/.ssh/config instead",
    ),
    (
        "credential",
        re.compile(
            r"""(?ix)
            \b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)
            \s*[:=]\s*
            ['"](?!your_|<|\$|\{\{|changeme|xxx)[^'"\s]{6,}['"]
            """
        ),
        "hardcoded credential",
    ),
    (
        "aws-key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "AWS access key id",
    ),
    (
        "github-token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "GitHub token",
    ),
]

# Files where a rule is legitimately present. Keep this short and justified.
EXEMPT: dict[str, set[str]] = {
    # Documents the rules themselves.
    "scripts/check_local_config.py": {"home-directory", "ip-address", "private-key-path",
                                      "credential", "aws-key", "github-token"},
    # Semantic versions and dependency pins read as IP literals.
    "CHANGELOG.md": {"ip-address"},
    "holocron/CHANGELOG.md": {"ip-address"},
    "requirements.txt": {"ip-address"},
    # Documents credential fields using placeholder values.
    "hyperdrive/docs/configuration.md": {"credential"},
}


def tracked_files(root: Path, include_untracked: bool) -> list[Path]:
    args = ["git", "-C", str(root), "ls-files", "--cached"]
    if include_untracked:
        args += ["--others", "--exclude-standard"]
    try:
        out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
        return [root / line for line in out.splitlines() if line]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--all", action="store_true", help="also check untracked files")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    findings = 0

    for path in tracked_files(root, args.all):
        if not path.is_file() or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        rel = str(path.relative_to(root))
        exempt = EXEMPT.get(rel, set())

        for line_no, line in enumerate(text.splitlines(), start=1):
            for name, rx, advice in RULES:
                if name in exempt:
                    continue
                m = rx.search(line)
                if m:
                    print(f"{rel}:{line_no}: [{name}] {advice}")
                    print(f"    matched {m.group(0)!r} in: {line.strip()[:140]}")
                    findings += 1

    if findings:
        print(f"\n{findings} finding(s). See CONTRIBUTING.md for how to fix these.",
              file=sys.stderr)
        return 1

    print("no environment-specific data found in tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
