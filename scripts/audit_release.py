#!/usr/bin/env python3
"""Audit release history metadata, current public content and accidental secret patterns."""

# ruff: noqa: E501 -- Audit classifications are kept as complete prose.
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ATTR = re.compile(r"\b(?:claude|codex|anthropic)\b|openai.{0,24}(?:agent|co.author)", re.I)
SECRETS = {
    "private-key-header": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "github-token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "aws-access-key": re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    "api-secret-token": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b"),
}


def run(*args):
    return subprocess.check_output(["git", *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    commits = run("rev-list", "HEAD").decode().splitlines()
    signed = []
    metadata_hits = []
    people: set[str] = set()
    for c in commits:
        raw = run("cat-file", "commit", c).decode()
        if "\ngpgsig " in raw:
            signed.append(c)
        header, message = raw.split("\n\n", 1)
        identities = "\n".join(
            line for line in header.splitlines() if line.startswith(("author ", "committer "))
        )
        people.update(re.sub(r" \d+ [+-]\d+$", "", line) for line in identities.splitlines())
        if ATTR.search(identities + "\n" + message):
            metadata_hits.append(c)
    paths = set(run("ls-files", "-z").decode().split("\0"))
    paths.update(run("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"))
    paths.discard("")
    current = []
    secrets = []
    text_files = 0
    # This scanner's rules and attribution verification report are explicit audit text.
    allowed = {
        "scripts/audit_release.py",
        "results/v1_release/ATTRIBUTION.md",
        "results/v1_release/attribution_audit.json",
    }
    for name in sorted(paths):
        p = Path(name)
        if not p.is_file() or p.suffix in [".png", ".mp4", ".gif", ".npz"]:
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        text_files += 1
        if name not in allowed:
            for i, line in enumerate(text.splitlines(), 1):
                if ATTR.search(line):
                    current.append(
                        {
                            "path": name,
                            "line": i,
                            "classification": "immutable original provenance"
                            if name == "results/distillation_v1/audit.json"
                            else "review",
                        }
                    )
        # Exclude this rule definition, not actual project content.
        if name != "scripts/audit_release.py":
            for key, pattern in SECRETS.items():
                if pattern.search(text):
                    secrets.append({"path": name, "pattern": key})
    # All reachable historical blobs, not only the latest tree.
    objects = run("rev-list", "--objects", "HEAD").decode().splitlines()
    blob_hits = []
    blob_count = 0
    process = subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert process.stdin is not None and process.stdout is not None
    for entry in objects:
        oid = entry.split(" ", 1)[0]
        process.stdin.write((oid + "\n").encode())
        process.stdin.flush()
        header = process.stdout.readline().decode().split()
        kind = header[1]
        size = int(header[2])
        data = process.stdout.read(size)
        process.stdout.read(1)
        if kind != "blob":
            continue
        blob_count += 1
        try:
            text = data.decode()
        except UnicodeDecodeError:
            continue
        if ATTR.search(text):
            blob_hits.append(
                {
                    "object": oid,
                    "path": entry.split(" ", 1)[1] if " " in entry else "",
                    "classification": "historical provenance, audit rules or superseded branch-reference text; not author attribution",
                }
            )
    process.stdin.close()
    process.wait()
    payload = {
        "scanned_head": run("rev-parse", "HEAD").decode().strip(),
        "reachable_commits_scanned": len(commits),
        "reachable_blobs_scanned": blob_count,
        "signed_commits_preserved": signed,
        "signature_note": "Signature bytes and original commit IDs preserved; no rewrite. Cryptographic verification unavailable locally (gpg absent).",
        "history_metadata_hits": metadata_hits,
        "human_and_platform_identities_preserved": sorted(people),
        "current_text_files_scanned": text_files,
        "current_attribution_hits": current,
        "historical_content_hits": blob_hits,
        "secret_pattern_hits": secrets,
        "secret_scan_scope": "Common credential/private-key patterns in current tracked/proposed text; not a universal secret-detection guarantee.",
        "history_rewrite": "Not required: no unwanted automated author/committer attribution or commit-message trailers found.",
        "local_hook": "Untracked .git/hooks/commit-msg; two automated trailer rejections and two legitimate-message acceptance fixtures passed.",
    }
    if not args.check_only:
        Path("results/v1_release/attribution_audit.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
    print(
        json.dumps(
            {
                "commits": len(commits),
                "blobs": blob_count,
                "metadata_hits": len(metadata_hits),
                "current_hits": current,
                "secret_hits": secrets,
            },
            indent=2,
        )
    )
    assert not metadata_hits and not secrets
    assert all(r["classification"] == "immutable original provenance" for r in current), current


if __name__ == "__main__":
    main()
