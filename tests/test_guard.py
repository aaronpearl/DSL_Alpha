"""The guard hook: what it must stop, and the ordinary commands it must leave alone."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def verdict(tool, **given):
    """Exit code of the hook, fed what Claude Code sends: 2 blocks the call, 0 lets it run."""
    done = subprocess.run(
        [sys.executable, str(ROOT / ".claude/hooks/guard.py")],
        input=json.dumps({"tool_name": tool, "tool_input": given}),
        capture_output=True,
        text=True,
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(ROOT)},
        cwd=ROOT,
        timeout=5,
    )
    assert done.returncode in (0, 2), done.stderr
    assert bool(done.stderr) == (done.returncode == 2), "a block has to say why"
    return done.returncode


MUST_STOP = [
    "python -m research strategy --segment holdout",
    "python -m research strategy --segment='holdout'",
    "python -m library reset --yes",
    "psql -c 'DELETE FROM verdict'",
    "psql -c 'truncate alpha'",
    "psql -c 'drop table alpha'",
    "echo 'delete from verdict' | psql dsl_alpha",
    "psql dsl_alpha <<'EOF'\nDELETE FROM verdict;\nEOF",
    "cat <<'EOF' | psql dsl_alpha\nDELETE FROM verdict;\nEOF",
    "echo 'delete from verdict' > wipe.sql",
    "python -c \"conn.execute('DELETE FROM verdict')\"",
    "echo \"$(psql -c 'delete from verdict')\"",
    "dropdb dsl_alpha",
    "/opt/homebrew/bin/dropdb --if-exists dsl_alpha",
    "ls; dropdb dsl_alpha",
    "psql -c 'DROP DATABASE dsl_alpha'",
    "git push --force origin task/x",
    "git push -f origin task/x",
    "git push --force-with-lease origin task/x",
    "git push origin main",
    "git push origin HEAD:main",
    "git push origin HEAD:refs/heads/main",
    "git -C . push origin main",
    "git -C '/a folder' push origin main",
    "git -c credential.helper='!gh auth git-credential' push origin main",
    "git --git-dir=.git push -f origin task/x",
    "git status\ngit push origin main",
    "git status && git -C . push origin main",
    'bash -c "git -C . push origin main"',
    "git add .",
    "git add -A",
    "git -C . add -A",
    "git commit -am x",
    "git reset --hard HEAD~1",
    "git clean -fd",
    "git commit --no-verify -m x",
    "git push --no-verify origin task/x",
    "git commit -m 'unclosed && git push origin main",
    # After a message, on the line that opens it or on the one that closes it.
    "git commit -q -F - <<'EOF' && git push origin main\nFix the cut\nEOF",
    "git commit -q -F - <<'EOF'; git push -f origin task/x\nFix the cut\nEOF",
    "git commit -q -F - <<'EOF' && git reset --hard HEAD~1\nFix the cut\nEOF",
    "git commit -q -F - <<'EOF'\nFix the cut\nEOF\ngit push origin main",
    "gh pr create --body-file - <<'EOF' && dropdb dsl_alpha\nText\nEOF",
    "git commit -m \"$(cat <<'EOF'\nFix the cut\nEOF\n)\" --no-verify",
    'git commit -m "Fix A & B $(date)" --no-verify',
    # Quotes, line ends and characters that end a word.
    "psql dsl_alpha <<'EOF'\nDELETE\nFROM verdict;\nEOF",
    'git push origin "main" && echo "$(date)"',
    'echo "$(date)"; git push origin main>log',
    "echo `git push origin main`",
    "ls  # what's here\ngit push origin main\necho done  # that's all",
    "echo 'delete from verdict' >& wipe.sql",
    "git -C $(git rev-parse --show-toplevel) push origin main",
    "git -C a\\ b push origin main",
    "git -C /x;dropdb dsl_alpha",
    "git add ./",
    "git pull --no-verify origin task/x",
    # Only a name that ends in _test is a throwaway database.
    "dropdb dsl_alpha_test_copy",
    "dropdb dsl_alpha_x_test && dropdb dsl_alpha",
    "dropdb dsl_alpha  # not dsl_alpha_x_test",
    "dropdb --if-exists $DB dsl_alpha_x_test",
    'dropdb "${NAME}_test"',
    "echo dsl_alpha_x_test dsl_alpha | xargs dropdb",
    "psql -c 'drop database dsl_alpha_x_test'",
]
MUST_ALLOW = [
    "detect-secrets scan --baseline .secrets.baseline --no-verify",
    "grep -rn 'delete from' library",
    "rg 'drop table' library | head -5",
    "git log --grep 'library reset'",
    "git grep -n 'git push origin main'",
    "echo 'never run dropdb'",
    "git commit -m 'Explain why nobody may delete from verdict'",
    "git commit -q -F - <<'EOF'\nBlock dropdb and git push origin main\nEOF",
    "git commit -m \"$(cat <<'EOF'\nBlock drop table\nEOF\n)\"",
    "gh pr create --title 'Block dropdb' --body 'No more git push --force'",
    "git push -u origin task/main-loop",
    "git push -u origin task/x && git checkout main",
    "git push -u origin task/P0-02",
    "git add .gitignore CLAUDE.md",
    "git commit -m 'a message'",
    "python -m research strategy --segment validation",
    "createdb dsl_alpha_x_test",
    "git add a.py && git commit -q -F - <<'EOF' && git push -u origin task/x\nBlock dropdb\nEOF",
    "grep -rn 'drop table' library 2>&1 | head",
    "git ls-files -z | xargs -0 detect-secrets-hook --baseline .secrets.baseline --no-verify",
    "git commit -m 'Block dropdb (see #37)'",
    "gh pr create --title 'Follow #37: block dropdb' --body-file body.txt",
    "git add ./library/store.py",
    "git -C " + "$(a)" * 26,
    "dropdb dsl_alpha_x_test",
    "dropdb --if-exists 'dsl_alpha_x_test' 2>/dev/null; git status",
    'createdb dsl_alpha_x_test; echo "$(date)"; dropdb dsl_alpha_x_test',
]


@pytest.mark.parametrize("command", MUST_STOP)
def test_it_stops(command):
    assert verdict("Bash", command=command) == 2


@pytest.mark.parametrize("command", MUST_ALLOW)
def test_it_leaves_alone(command):
    assert verdict("Bash", command=command) == 0


@pytest.mark.parametrize(
    ("tool", "path", "expected"),
    [
        ("Write", "docs/NEW_REVIEW.md", 2),
        ("Edit", "data/reference/thresholds.json", 2),
        ("Edit", "data/reference/quarantined_intervals.csv", 2),
        ("Edit", "docs/RESULTS.md", 2),
        ("Write", "docs/RESULTS.md", 2),
        ("Write", "results/GATE-A.json", 0),
        ("Write", "docs/STATE.md", 0),
        ("Edit", "backtesting/engine.py", 0),
        ("Write", "/private/tmp/outside.md", 0),
    ],
)
def test_files_it_protects(tool, path, expected):
    assert verdict(tool, file_path=str(ROOT / path)) == expected


def test_the_settings_and_the_hooks_folder_agree():
    settings = json.loads((ROOT / ".claude/settings.json").read_text())
    entries = [entry for group in settings["hooks"].values() for entry in group]
    commands = [hook["command"] for entry in entries for hook in entry["hooks"]]
    named = {command.split("$CLAUDE_PROJECT_DIR/")[1].rstrip('"') for command in commands}
    assert named == {f".claude/hooks/{p.name}" for p in (ROOT / ".claude/hooks").glob("*.py")}
