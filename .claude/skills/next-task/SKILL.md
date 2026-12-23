---
name: next-task
description: Do exactly one task from tasks.json, from failing test to reviewed PR. Use when the owner says "next task" or names a task id.
argument-hint: "[task-id]"
---

Task requested: $ARGUMENTS (if empty, take the first task whose `needs` are all done).

1. **Read.** That task in `tasks.json`, then only its section in `MASTER_PLAN.md`
   (search for the heading `### <task id>`). Then the code it names. Nothing else yet.
2. **Say** in five lines or fewer: what is wrong, the test that will show it, the files
   you expect to touch, what you will not touch. If the task has `"owner": true`, stop and
   ask for the decision it names.
3. **Branch** `task/<id>` from an up-to-date main. Set `status` to `"doing"`.
4. **Fail first.** Write the test. Run it. It must fail for the expected reason. Copy the
   failing line into the task's `evidence`.
5. **Fix** the production path, with the smallest change that works. Delete what it
   replaces in the same change.
6. **Measure.** Record one before/after number in `evidence`, not only "tests pass".
7. **Check** with `bash scripts/check.sh full`. Report anything skipped.
8. **Review** with the `evidence-reviewer` subagent. Fix real findings, answer the others.
   If the task tried something that failed, add one entry to "Tried and rejected" in
   `docs/DECISIONS.md`: at most three lines, with the number.
9. **Close.** Set `status` to `"done"`, update `docs/STATE.md` only if a decision, blocker
   or next step changed, commit named paths, push the branch, open a PR. Do not merge.
10. **Stop.** Tell the owner in plain words what changed, what was measured, what was not
    checked, and which task is next. Do not start it.
