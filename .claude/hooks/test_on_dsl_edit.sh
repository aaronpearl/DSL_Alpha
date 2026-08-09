#!/usr/bin/env bash
# PostToolUse(Edit|Write) hook: run the test suite when DSL-related files change.
#
# Claude Code passes hook context as JSON on stdin, not as environment variables
# ($CLAUDE_FILE_PATH does not exist). Only CLAUDE_PROJECT_DIR and friends are
# exported, so the edited path has to be read from .tool_input.file_path.
set -uo pipefail

file_path=$(jq -r '.tool_input.file_path // empty')
[[ -z "$file_path" ]] && exit 0

root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"

# Match the repo-relative path, case-sensitively: the project directory is itself
# named DSL_Alpha, so a case-insensitive match on the absolute path fires on every
# file in the repo.
rel="${file_path#"$root"/}"
grep -qE '(dsl|operator|parser)' <<<"$rel" || exit 0

pytest="$root/.venv/bin/pytest"
[[ -x "$pytest" ]] || pytest="pytest"

cd "$root" || exit 0
"$pytest" tests/ -x -q
