`jj op diff` of an operation that makes the result of an earlier rewrite
visible again, such as the rewrite repeated after `jj undo`, `jj op restore`
or `jj redo`, lists each such commit with its recorded predecessors instead of
guessing one by change ID. Such a diff no longer pairs divergent commits with
each other or drops the sources that a squash folded in.
