Git ref export no longer resolves the `HEAD` targets of worktrees whose refs
are not being updated. This speeds up `jj status` in repositories with many
linked Git worktrees.
