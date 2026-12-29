# 0007 - Few-shot retrieval: TF-IDF, and where the examples come from

**Status:** accepted, Phase 3
**Code:** `src/t2sql/retrieval.py`, `src/t2sql/tokenize.py`
**Tests:** `tests/test_retrieval.py`

## Why not embeddings, which the spec asked for?

The spec said to embed the training questions. This uses hand-written TF-IDF
cosine similarity instead. Three reasons, in order of weight:

1. **It has to run on no budget and in CI.** An embedding model means either an
   API call per question - which there is no budget for - or a model download,
   which CI cannot do and which was unavailable in the environment this was
   built in.
2. **The project's stated goal is code whose every line can be explained in an
   interview.** TF-IDF over an inverted index is about eighty lines and no
   dependencies. "I wrote the retrieval" is a better answer than "I called
   `.encode()`".
3. **The task is question-to-question matching inside one narrow domain**, where
   the questions share vocabulary with each other and with the schema. Lexical
   overlap is a strong signal here in a way it would not be on open-domain text.

`ExampleRetriever` is a Protocol, so an embedding retriever drops in behind it
without touching the pipeline, if a future run has the budget for one.

**The honest cost:** a question phrased with entirely different vocabulary from
its nearest neighbour will retrieve nothing useful. `retrieve` returns an empty
list rather than forcing low-similarity examples, and
`test_no_shared_vocabulary_returns_nothing` pins that. Measuring the gap against
an embedding retriever would be a good follow-up experiment, and it is not one
this project has run.

## A bug this uncovered

Questions are written in the plural; schemas are written in the singular.
"Titles of songs" has no token in common with `song.title`. Before stemming,
lexical matching scored zero on most real questions - which meant schema
linking silently fell back to the full schema on nearly everything and the
"schema linking" ablation would have measured nothing at all, while appearing
to work. `src/t2sql/tokenize.py` now applies a deliberately crude suffix
stemmer to both sides. Over-stemming costs a little precision; under-stemming
made a whole ablation a no-op.

## Where the examples come from, and the leakage hazard

BIRD Mini-Dev ships no separate training split. The example pool is therefore
**the split minus the evaluation subset**.

This is the single most dangerous part of the project. If an evaluation
question ends up in the pool, the retriever hands the model the gold SQL for
the exact question being asked, and accuracy goes through the roof while
measuring nothing whatsoever. It would look like a triumph.

`TfIdfExamplePool.from_split` therefore takes the evaluation questions and
**excludes them by ID**, counts what it excluded, and raises `LeakageError` if
the exclusion empties the pool. The guard is an exception rather than a silent
filter, because a silent filter can be defeated by a later refactor that passes
the wrong list, and nothing would ever report it.

Three tests pin this: exclusion happens, the excluded question is never
retrieved, and total overlap raises.
