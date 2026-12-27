`jj op diff` of an operation that repeats an earlier operation's change
exactly, such as a rewrite run again after `jj undo`, `jj redo`, or
`jj op restore` to the rewrite's operation, pairs each commit with the
predecessors that the earlier operation recorded instead of guessing one by
change ID.
