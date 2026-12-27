`jj op diff` of an operation that makes rewritten commits visible again, such as
a rewrite repeated after `jj undo`, `jj op restore` or `jj redo`, lists each
commit with its recorded predecessors instead of guessing one by change ID. Such
a diff no longer pairs divergent commits with each other or drops the sources
that a squash folded in.
