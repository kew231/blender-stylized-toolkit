# SPDX-License-Identifier: GPL-3.0-or-later
"""Lightweight source-only privacy gate; inspect Git index blobs, not the worktree.
This is a heuristic, not a replacement for native secret scanning/push protection.
By default report categories and counts only, never file contents or paths.
"""
import argparse
import hashlib
import pathlib
import re
import subprocess
import sys
from collections import Counter

MAX_BYTES = 1024 * 1024
PRIVATE_DIRS = {"private", "personal", "secrets", "local", "exports", "renders",
                "backups", "ci-results", "artifacts", ".idea", ".vscode"}
PRIVATE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".ppk", ".kdbx", ".jks",
                    ".blend", ".vrm", ".psd", ".psb", ".kra", ".clip", ".fbx",
                    ".obj", ".gltf", ".glb", ".uasset", ".umap", ".zip", ".rar",
                    ".7z", ".tar", ".gz", ".png", ".jpg", ".jpeg", ".webp",
                    ".mp4", ".mov", ".wav", ".mp3", ".pdf", ".docx", ".xlsx"}
PATTERNS = {
    "credential-like token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|"
        r"sk-(?:proj-)?[A-Za-z0-9_-]{30,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
        r"xox[baprs]-[A-Za-z0-9-]{20,}|AIza[A-Za-z0-9_-]{35})\b"),
    "private key block": re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"),
    "absolute user-home path": re.compile(
        r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"'<>]+|"
        r"/(?:Users|home)/[^/\s\"'<>]+", re.I),
}
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)

def path_findings(path):
    p = pathlib.PurePosixPath(path.lower())
    name = p.name
    if (set(p.parts[:-1]) & PRIVATE_DIRS or p.suffix in PRIVATE_SUFFIXES
        or re.search(r"\.blend(?:\d+|@)$", name)
        or (name.startswith(".env") and name != ".env.example")
        or name.startswith(("id_rsa", "id_ed25519"))
        or re.fullmatch(r"(?:credentials|secrets).*\.json", name)):
        return {"private or non-source file"}
    return set()

def content_findings(data):
    if len(data) > MAX_BYTES:
        return {"oversize source file"}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return {"non-UTF-8 or binary file"}
    if "\x00" in text:
        return {"non-UTF-8 or binary file"}
    findings = {label for label, pattern in PATTERNS.items() if pattern.search(text)}
    for address in EMAIL.findall(text):
        domain = address.rsplit("@", 1)[1].lower()
        if domain not in {"example.com", "example.org", "example.net",
                          "users.noreply.github.com", "noreply.github.com"}:
            findings.add("email address in source")
    return findings

def git(*args):
    return subprocess.check_output(["git", *args])

def inspect_index():
    records = git("ls-files", "--stage", "-z").split(b"\0")
    for record in records:
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, oid, stage = metadata.decode("ascii").split()
        path = raw_path.decode("utf-8", "surrogateescape")
        findings = path_findings(path)
        if stage != "0" or mode not in {"100644", "100755"}:
            findings.add("non-regular or conflicted index entry")
        elif path == "character-kit/releases/character_kit-0.13.1.zip" and mode == "100644":
            if int(git("cat-file", "-s", oid)) == 240788:
                digest = hashlib.sha256(git("cat-file", "blob", oid)).hexdigest()
                if digest == "f372b9fa637195536e50dff54c60675a0c809aa60e248c7f02e46c75bfbf59d2":
                    findings.clear()
        elif path == "character-kit/releases/Character_Kit_0.12.2_Freeform.zip" and mode == "100644":
            # Only the audited source-only installer is allowed at this path.
            if int(git("cat-file", "-s", oid)) == 673363:
                digest = hashlib.sha256(git("cat-file", "blob", oid)).hexdigest()
                if digest == "81ad8cfcfdc747de0b9d597e6e57cd9bd1b4e70cafd44f97d9934fcfab778f69":
                    findings.clear()
        elif not findings:
            size = int(git("cat-file", "-s", oid))
            if size > MAX_BYTES:
                findings.add("oversize source file")
            else:
                findings.update(content_findings(git("cat-file", "blob", oid)))
        yield path, findings

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-details", action="store_true",
                        help="Show paths on a trusted local terminal only; never use in public CI.")
    args = parser.parse_args()
    counts = Counter()
    total = 0
    try:
        for path, findings in inspect_index():
            total += 1
            counts.update(findings)
            if findings and args.local_details:
                print(repr(path), ", ".join(sorted(findings)))
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Privacy gate could not inspect the index.", file=sys.stderr)
        return 2
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")
    print(f"Privacy gate inspected {total} tracked/staged entries.")
    if counts:
        print("Review flagged entries locally. No content is included in this report.")
        return 1
    print("PASS: no configured privacy patterns matched.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
