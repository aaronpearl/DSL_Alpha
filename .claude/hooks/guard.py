"""PreToolUse: refuse the few actions that can destroy evidence. Exit 2 blocks the call.

This is a guard rail against accidents, not a security boundary. The real protection for
the reserve is that no code path can read it (task EV-05).
"""

import json
import os
import re
import shlex
import sys
from pathlib import Path

#: Where a word ends, also when the command stands in quotes or is followed by another.
END = r"(?=[\s'\";&|)<>`]|$)"
#: The rest of one command.
REST = r"[^|;&\n]*"
BLOCKED_COMMANDS = [
    (r"--segment[= ]+['\"]?holdout", "The reserved segment is closed. Only the owner may open it."),
    (r"\blibrary\s+reset\b", "library reset erases evidence, including reserve-exposure records."),
    (
        r"\b(delete\s+from|truncate|drop\s+(table|database))\b",
        "Evidence rows are never deleted. Supersede them.",
    ),
    # The same rule as `library reset`: only a name ending in _test is a throwaway database.
    (
        rf"\bdropdb\b(?!(\s+--if-exists)?\s+['\"]?\w+_test{END})",
        "This deletes a whole database, and its name does not end in _test. The owner does that.",
    ),
    (rf"\bgit\s+push\b{REST}(--force\b|\s-f\b)", "No force pushes."),
    (
        rf"\bgit\s+push\b{REST}\s['\"]?\+?(\S*:)?(refs/heads/)?(main|master){END}",
        "Push a branch and open a PR. The owner merges.",
    ),
    (rf"\bgit\s+(add\s+(-A|--all|\./?){END}|commit\s+-\w*a)", "Stage named paths only."),
    (r"\bgit\s+(reset\s+--hard|clean\s+-\w*f)", "This discards work that may not be yours."),
    # Not only the rest of the command: a message before it may hold any character.
    (
        r"\bgit\s+(commit|push|pull|merge|rebase|revert|cherry-pick|am)\b[\s\S]*\s--no-verify\b",
        "Do not skip checks.",
    ),
]

WORD = r"(?:'[^']*'|\"[^\"]*\"|\$\([^)]*\)|\\.|\$(?!\()|[^\s'\"\\$;&|])+"
#: What may stand between `git` and what it is told to do, as in `git -C folder push`.
GIT_OPTIONS = re.compile(
    rf"\bgit(?:\s+(?:-[Cc]\s+{WORD}|--(?:git-dir|work-tree|namespace)\s+{WORD}"
    rf"|--?[\w-]+(?:={WORD})?))+\s+"
)
#: Commands that only show their arguments, or search for them.
SHOWS = {"cat", "cd", "cut", "echo", "gh", "grep", "head", "jq", "ls", "printf", "rg", "sort"}
SHOWS |= {"tail", "tr", "uniq", "wc"}
GIT_SHOWS = {"blame", "diff", "grep", "log", "show", "status"}
HEREDOC = re.compile(r"^(.*)<<-?\s*(['\"])(\w+)\2([^\n]*)\n(?:.*\n)*?\s*\3\b", re.MULTILINE)
#: A commit or a pull request whose text comes from the heredoc, directly or through `cat`.
TAKES_MESSAGE = re.compile(r"\s*(git (commit|tag)|gh)\b(?!.*\$\((?!\s*cat\b))")
OPERATORS = ";&|()<>\n"

#: Markdown that may exist. Anything else is how 249 KB of documents happened.
ALLOWED_MARKDOWN = re.compile(
    r"^(CLAUDE\.md|README\.md|MASTER_PLAN\.md|docs/(STATE|CONFORMANCE|OPERATIONS|DECISIONS)\.md"
    r"|docs/spec/(data|dsl)\.md|\.claude/.+\.md)$"
)
FROZEN = {
    "data/reference/thresholds.json": "Frozen legacy record. New calibrations are new rows.",
    "data/reference/quarantined_intervals.csv": "Owner-reviewed data decision. Propose it instead.",
    "docs/RESULTS.md": "Built from results/. Change a file there and run scripts/results.py.",
}


def deny(reason: str) -> None:
    print(f"Blocked: {reason}", file=sys.stderr)
    sys.exit(2)


def drop_message(match: re.Match) -> str:
    opening = re.split(r"[;&|]", match[1])[-1]
    is_text = TAKES_MESSAGE.match(opening) and not re.search(r"[|>]", match[4])
    return match[1] + match[4] if is_text else match[0]


def pipelines(command: str) -> list:
    """Each pipeline as a list of its commands, and whether it writes to a file."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=OPERATORS)
    lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, ""
    words = list(lexer)
    found, current, writes = [], [[]], False
    for word, following in zip(words, [*words[1:], ""]):  # noqa: B905 - runs on any python3
        if not word or set(word) - set(OPERATORS):
            current[-1].append(word)
        elif "(" in word or ")" in word:
            raise ValueError("a command inside a command")
        elif "<" in word or ">" in word:
            to_a_stream = word.endswith(">&") and following.isdigit()
            writes |= ">" in word and following != "/dev/null" and not to_a_stream
        elif word.strip("\n") in ("|", "|&"):
            current.append([])
        else:
            found.append((current, writes))
            current, writes = [[]], False
    return [*found, (current, writes)]


def only_shows(words: list) -> bool:
    if words[:1] == ["git"]:
        return len(words) > 1 and words[1] in GIT_SHOWS
    return not words or words[0] in SHOWS


def without_message(words: list) -> list:
    if words[:2] not in (["git", "commit"], ["git", "tag"]):
        return words
    kept = []
    for before, word in zip(["", *words], words):  # noqa: B905 - runs on any python3
        if not re.fullmatch(r"-\w*m|--message", before):
            kept.append(re.sub(r"^(-m|--message=).+", r"\1", word, flags=re.DOTALL))
    return kept


def what_it_does(command: str) -> list:
    """The parts of a command that act, without text that is only shown or recorded.

    One with a command, a comment or input text inside it cannot be read with certainty, and
    is kept whole.
    """
    command = GIT_OPTIONS.sub("git ", command.replace("\\\n", " "))
    command = HEREDOC.sub(drop_message, command)
    unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", "", command)
    if re.search(r"\$\(|`|<<", command) or re.search(r"\s#", unquoted):
        return [command]
    try:
        found = pipelines(command)
    except ValueError:
        return [command]
    return [
        " | ".join(" ".join(without_message(words)) for words in commands)
        for commands, writes in found
        if writes or not all(only_shows(words) for words in commands)
    ]


def main() -> None:
    event = json.load(sys.stdin)
    tool, given = event.get("tool_name"), event.get("tool_input", {})
    if tool == "Bash":
        for part in what_it_does(given.get("command", "")):
            for pattern, reason in BLOCKED_COMMANDS:
                if re.search(pattern, part, re.IGNORECASE):
                    deny(reason)
        return
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    path = Path(given.get("file_path", "")).resolve()
    if not path.is_relative_to(root):
        return
    relative = path.relative_to(root).as_posix()
    if relative in FROZEN:
        deny(FROZEN[relative])
    new_document = tool == "Write" and path.suffix == ".md" and not path.exists()
    if new_document and not ALLOWED_MARKDOWN.match(relative):
        deny(f"{relative} is not one of the project's documents. Results go in the run store.")


main()
