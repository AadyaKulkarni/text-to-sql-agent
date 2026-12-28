# 0002 - Why prompt instructions are not an acceptable safety control

**Status:** accepted, Phase 1
**Code:** `src/t2sql/db.py` (layers 1, 3), `src/t2sql/safety.py` (layer 2)
**Tests:** `tests/test_db.py::TestReadOnlyConnection`, `tests/test_safety.py`

## Why did you do it that way?

The requirement is that the agent is *structurally incapable* of writing to the
database, not that it has been asked not to.

Telling a model "only generate SELECT statements" is a request, not a control.
It fails in three ordinary ways, none of them adversarial: the model
misunderstands an ambiguous question and emits a `DELETE`; a self-correction
loop pastes an error message back and the model "fixes" the query into
something destructive; or a future prompt change quietly drops the instruction.
In a self-correcting agent the model's output is fed back into the model, so
one bad generation is enough. A control that depends on the component it is
protecting against is not a control.

So the model's output is treated as untrusted input, and three independent
mechanisms stand between it and the data:

**Layer 1 - the connection is opened read-only.** `sqlite3.connect` with a
`file:...?mode=ro` URI. SQLite refuses writes at the VFS level and will not
create a database file that does not exist.

**Layer 2 - every statement is parsed and must be a single SELECT.**
`safety.assert_single_select` parses with sqlglot and rejects anything whose
root is not a read, anything containing a write node anywhere in the tree
(including inside a CTE), and any input containing more than one statement.

**Layer 3 - `PRAGMA query_only = ON` on the connection.** A statement-level
refusal even if the file were somehow writable.

## Why three and not one

They fail differently, which is the point.

Layers 1 and 3 are guarantees made by *SQLite*. If this harness is ever pointed
at another engine, or at a build where the URI flag is handled differently, they
are gone. Layer 2 is ours and travels with the code.

Layer 2 alone is also not enough: a parser can be wrong, and sqlglot's SQLite
grammar does not have to be perfect for a `DELETE` to reach a writable
connection. `assert_single_select` therefore **fails closed** - a statement that
cannot be parsed is rejected rather than passed through, because an unparsed
statement cannot be shown to be a read.

Layer 2 also buys something layers 1 and 3 cannot: a clean, countable refusal.
A blocked write shows up as `rejected_not_select` in the error breakdown
instead of an opaque engine error, so "how often does the model try to write?"
is a number this project can report.

### Statement batching

`SELECT 1; DROP TABLE singer` is the classic way past a check that only looks at
whether the string starts with `SELECT`. Python's `sqlite3.execute` runs a
single statement and would reject it anyway, but the parser refuses it
explicitly, with a message naming the statement count.

### What is specifically refused

`PRAGMA`, `ATTACH` and `DETACH` are refused by name, not just by being
non-SELECT. `PRAGMA query_only = OFF` would undo layer 3, and attaching a second
database would sidestep the read-only path entirely. Both are in the rejected
set in `tests/test_safety.py`.

## How it is proven rather than asserted

`tests/test_db.py::test_writes_fail_even_bypassing_the_parser` deliberately
skips layer 2 and issues `INSERT`, `UPDATE`, `DELETE`, `DROP` and `CREATE`
straight at the connection, asserting each raises.
`test_database_is_unchanged_after_write_attempts` then reopens the file
normally and confirms the row count is intact. That is the test that
demonstrates the word "structurally".
