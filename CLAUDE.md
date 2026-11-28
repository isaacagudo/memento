# memento — notes for Claude

- Photo/video catalog on top of archivero. Start from `docs/DESIGN.md`; open only the feature file
  (`docs/features/`) and ADRs (`docs/adr/`) the task needs.
- Conversation with the owner (Isaac) is in Spanish; code, docs, commits and PRs are in English.
- Never write to the backups or to archivero's database (ADR 0007). memento's own state lives in `memento.db`.
- A new or changed decision gets a new ADR (copy `docs/adr/0000-template.md`, next number, add it to the index);
  never rewrite an accepted one — supersede it.
- One PR per milestone; README, DESIGN.md and the feature file are updated in the same PR.
- Commits as `Isaac Agudo <isaacagudo@users.noreply.github.com>`.
