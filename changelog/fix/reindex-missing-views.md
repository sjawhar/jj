`jj debug reindex`, and the index rebuild after an index format change, no
longer fail when the view of an old operation is missing. They skip that view
with a warning, and still index the commit predecessors that the operation
records.
