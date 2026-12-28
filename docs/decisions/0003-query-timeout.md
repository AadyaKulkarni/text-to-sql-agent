# 0003 - Per-query timeout

**Status:** accepted, Phase 1
**Code:** `src/t2sql/db.py::execute_select`
**Test:** `tests/test_db.py::test_timeout_interrupts_a_runaway_query`

## Why did you do it that way?

A generated query can fail to terminate in practice. A missing join condition
across two large BIRD tables is a cross join; a malformed recursive CTE never
finishes. Without a timeout, one bad query stalls the whole evaluation, and a
200-question run that hangs at question 40 produces no number at all.

**Default: 30 seconds.** Gold queries on these benchmarks return in
milliseconds, so 30s is far above any legitimate query and well below "the run
is stuck". Long enough that a slow-but-correct query on a large database is not
wrongly recorded as a failure.

**Implemented with `sqlite3.Connection.interrupt()` called from a
`threading.Timer`.** The obvious alternative, `signal.alarm`, was rejected
because it only works on the main thread on Unix and not at all on Windows -
and this project is developed on Windows. `interrupt()` works from any thread
on any platform, which also leaves the door open to a threaded runner later
without rewriting the timeout.

A timeout is reported as its own outcome (`Outcome.TIMEOUT`) rather than folded
into a generic execution error, because "the model wrote a query that cannot
finish" is a distinct and interesting failure mode - it is the one that schema
linking is most likely to fix, by cutting the number of tables the model can
wrongly join.

The interrupt is distinguished from a genuine error by a `threading.Event` set
before `interrupt()` is called. SQLite surfaces an interrupt as a normal
`OperationalError` whose message is "interrupted", and matching on that string
alone would misclassify any query that happened to contain the word.

## Related limit: `max_rows`

A query can also return far too much rather than take too long - a cross join
that completes but yields millions of rows would exhaust memory when
materialised for comparison. `execute_select` stops reading at `max_rows`
(default 100,000) and sets `truncated`. Gold answers on these benchmarks are
small, so a truncated result is itself evidence the prediction is wrong.
