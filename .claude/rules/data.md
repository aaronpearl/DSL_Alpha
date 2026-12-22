---
paths:
  - "data/**/*.py"
  - "data/reference/**"
---

# Rules for data

- Read `docs/spec/data.md` before changing anything here.
- Three separate questions, three separate masks: is this price valid, may this name be
  ranked today, can it be traded. Never blank a valid price because a name left the index.
- Nothing that happens after session t may change a value, a mask or a row for session t.
- Published snapshots are immutable. A fix means a new snapshot.
- Reference tables are curated by the owner. Never fill a gap with a guess.
