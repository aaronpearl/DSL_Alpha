"""Fail only when the secret scan finds something nobody has reviewed.

Two things make a naive comparison wrong.

`detect-secrets` rewrites `generated_at` on every scan, so comparing the whole file fails
on a timestamp and says nothing about secrets. And an audited entry carries `is_secret`,
which a fresh scan does not emit — so comparing whole dictionaries marks every reviewed
finding as new, which is how a gate becomes noise and then gets deleted.

Findings are therefore identified by what actually distinguishes them: the file, the
detector that fired, and the hash of the matched string.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BEFORE = Path("/tmp/baseline.before")
AFTER = Path(".secrets.baseline")


def identities(path: Path) -> set[tuple[str, str, str]]:
    results = json.loads(path.read_text())["results"]
    return {
        (filename, item.get("type", ""), item.get("hashed_secret", ""))
        for filename, items in results.items()
        for item in items
    }


def main() -> int:
    reviewed = identities(BEFORE)
    found = identities(AFTER)
    unreviewed = sorted(found - reviewed)
    if unreviewed:
        print("unreviewed secret findings:")
        for filename, kind, digest in unreviewed:
            print(f"  {filename}: {kind} ({digest[:12]}…)")
        print(
            "\nReview each. If it is a real credential, remove and rotate it. If it is a "
            "fixture or a redaction pattern, run detect-secrets scan --baseline "
            ".secrets.baseline and commit the updated baseline."
        )
        return 1
    print(f"no new findings ({len(found)} reviewed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
