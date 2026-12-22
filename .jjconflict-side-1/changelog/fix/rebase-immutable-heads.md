When selecting commits to rebase, Jujutsu does not evaluate immutable-head
content filters outside the descendants of the rebase roots. This avoids
reading unrelated file contents when importing changes from Git.
