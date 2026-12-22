`jj util gc --views-only` deletes the views of old operations and keeps every
operation. The new `gc.auto-trim-op-views` setting runs this trim
automatically. `jj util gc --expire` now also accepts a duration such as
`24h`.
