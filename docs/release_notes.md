# Release notes

## Unreleased

### New

- **Vocabulary views** ([#133](https://github.com/precisiondata/aatm/issues/133)):
  named, restricted copies of the vocabulary, each with its own index and database, to
  evaluate or train a mapping system without showing it the answers.
  `aatm view build <yaml>` chooses the vocabularies, the kinds of names to index and the
  relationships to keep, and leaves out lists of concepts and names. What is left out
  is absent from the files. Embeddings are copied from an index already built with the
  same model. `load_view("<name>")` opens a view from Python. `aatm init` and the
  default index are unchanged. See
  [Vocabulary views](getting-started/vocabulary_views.md).
- **Vocabulary views with PostgreSQL.** A view copies its embeddings from an index in
  PostgreSQL when there is no local one, and `--vector-db pgvector` keeps a view's index
  there, in a table of its own. `aatm view delete <name>` deletes a view and its table.
  See [Views in PostgreSQL](getting-started/vocabulary_views.md#views-in-postgresql).
- **Limits on the concept search tools, and notice of incomplete lists**
  ([#134](https://github.com/precisiondata/aatm/issues/134)). When a hierarchy or a
  lexical search finds more concepts than it returns, the agent is told
  (`Showing 20 of 50.`), the trace records `shown` and `total`, and the list
  (`CandidateList`) has a `total`. `hierarchy` takes an `offset`, which the agent can
  set too, to read the rest. `ConceptSearchTools(enabled_actions=[...])` keeps only some
  tools, and `show_mappings=False` hides mappings and the source names that matched from
  their output. With the defaults, only the notice is new. See
  [Limiting the agent's tools](getting-started/coding_text.md#limiting-the-agents-tools).
- **Rows from child mentions, linked to their parent's row**
  ([#131](https://github.com/precisiondata/aatm/issues/131)). A child entity
  (`has_parent: true`) can now have an `omop` block: each child mention becomes a row
  of its own, built next to its parent's row. The new column source
  `{from: parent.row_id}` gives the id of the parent's row, for the CDM 5.4 event
  columns, e.g. the laterality of a cancer as an `observation` with
  `observation_event_id: {from: parent.row_id}` and
  `obs_event_field_concept_id: {value: 1147127}` (its `condition_occurrence`).
  Loading checks that the parent has an `omop` block and that the field concept names
  the parent's table; a child whose parent has no row is reported as `no_parent_row`.
  Child `omop` blocks work at any depth, and `{from: ancestor.row_id}` links to the
  nearest ancestor with an `omop` block when the parent has none, e.g. a biomarker of
  a tumour focus (no row) linked to the cancer's `condition_occurrence`.
  With `row_ids="note"`, child mentions are numbered after the top-level ones, so
  existing ids do not change. See
  [Rows from child mentions](getting-started/omop_tables.md#rows-from-child-mentions).
- **Task instructions for the concept search agent**
  ([#127](https://github.com/precisiondata/aatm/issues/127)). `AgenticCoder`,
  `AgenticSelector` and `ConceptSearchAgent` take `instructions`, rules for every text
  of a task such as ICD-10-CM coding guidelines. They are appended to the system prompt
  under *Task instructions*, after the built-in text, for standard and source searches.
  They are part of the coder's cache identity; without them, cache keys are unchanged.
- **Any change to the concept search agent starts a new cache.** The cache identity of
  `AgenticCoder` and `AgenticSelector` now holds a hash of the agent's code (prompts,
  tool descriptions, messages and search rules) instead of the standard system prompt
  alone. Edits to the ICD-10-CM (`standard=False`) prompt, the user prompt or the
  feedback on rejected answers no longer reuse results of the old text. Comments and
  docstrings are left out of the hash. Existing cached agent results are not reused
  after this upgrade.
- **PostgreSQL with pgvector** as a vector database (`AATM_VECTOR_DB=pgvector`,
  [#111](https://github.com/precisiondata/aatm/issues/111)), with the
  `aatm[pgvector]` extra. Each embedding model gets a table, with an HNSW index on the
  embeddings and a GIN index on the metadata, built after the load. Domain and
  vocabulary filters are applied during the search, with iterative index scans, so
  `PgVectorRetriever` needs no over-fetch. `aatm init --vector-db pgvector` builds the
  index, `aatm vector-db upload --to pgvector` copies a local one without re-embedding,
  and `aatm vector-db check --vector-db pgvector` reports the server, the pgvector
  version and each model's table. See
  [PostgreSQL with pgvector](getting-started/env.md#postgresql-with-pgvector).
- **`aatm init` asks where to build the search index**, when `--vector-db` is not
  given, preselecting `AATM_VECTOR_DB`. Each backend lists the models already built in
  it, and one that misses a setting or package is shown greyed out with what it needs.
  The embedding model question then marks the models already built there.
- **`aatm init` can start PostgreSQL for you.** When PostgreSQL is chosen and no server
  answers, it offers to start PostgreSQL with pgvector in Docker (container
  `aatm-pgvector`, reachable from this machine only) and to save `AATM_PG_DSN`, and
  optionally `AATM_VECTOR_DB=pgvector`, to `.env`. Or you set `AATM_PG_DSN` yourself.
- **Faster PostgreSQL index builds, with progress.** Building the search indexes shows a
  progress bar from PostgreSQL's own report, and warns when `maintenance_work_mem` is
  too small for the HNSW graph. `AATM_PG_BUILD_WORKERS` sets the parallel workers. The
  container `aatm init` starts gets shared memory, build memory and workers sized from
  Docker's resources instead of PostgreSQL's defaults (64 MB, 2 workers).
- **`aatm init` guides you through Docker and the container's size.** When Docker is not
  installed, not running or not usable, it says how to fix that on your platform, can
  open Docker Desktop for you, and checks again. It then shows the memory and CPUs the
  container can use (Docker's limits and the machine's free memory), suggests index
  build memory and workers, and lets you change them. An existing container with too
  little shared memory for them can be recreated, keeping its data.
- **`aatm vector-db sync`** records the indexes `.aatm/config.yaml` does not list, such
  as those built before 0.4.0, which `aatm vector-db check` now marks *not recorded*.
  `--default <model>` chooses which one retrievers use when none is given, and
  `--prune` drops records of indexes that are gone.
- **Denser HNSW indexes for PostgreSQL.** New pgvector indexes are built with `m=24` and
  `ef_construction=128` instead of pgvector's defaults (16 and 64). On the full
  `embeddinggemma-300M` index, filtered searches find 0.925 (Measurement) and 0.967
  (Condition) of the true 20 nearest records instead of 0.877 and 0.955, still in 8 to
  16 ms (ChromaDB's default: 0.953 and 0.968, in about 50 ms), for a build about a third
  longer and an index of the same size. The container `aatm init` starts may now give
  index builds up to 20 GB, which the 3,072-dimension models need. Existing indexes keep
  their settings until rebuilt. See `benchmarks/vector_db_backends`.
- **`AATM_PG_HNSW_M` and `AATM_PG_HNSW_EF_CONSTRUCTION`** set the density of the HNSW
  graph `aatm init` and `aatm vector-db upload` build (default 24 and 128), checked
  against pgvector's limits before the build starts.
- **An indexed vocabulary database.** `aatm init` indexes `.aatm/omop.db` (concept ids
  and codes, relationships, synonyms and ancestors), and adds the indexes a database
  you keep lacks; `aatm index-vocab` adds them on their own. On a full download with
  ICD-10-CM, a "Maps to" or hierarchy lookup took 0.7 to 10 s and now takes under a
  millisecond, which made the concept search agent several times faster. Lookups warn
  once about a database without them.
- **Coding to source vocabularies such as ICD-10-CM.**
  `ConceptSearchAgent.search(..., vocabularies=["ICD10CM"], standard=False)` finds a
  code of vocabularies whose concepts are not standard, for billing extracts or
  `*_source_concept_id` columns. Semantic search returns the ICD-10-CM names in the
  index and the codes that map to the standard concepts it finds, hierarchy follows
  the vocabulary's own parents and children, and the agent is asked for the most
  specific code the context supports: a code with children, such as an ICD-10-CM
  category, is sent back once with them listed. Standard searches are unchanged.
  On ACI-bench's 120 test encounters with ICD-10-CM annotations, extraction and
  coding with `gpt-5-mini` reach an exact-code F1 of 77.6 ± 1.1 over 5 runs; see
  `benchmarks/icd10cm_coding`.
  `AgenticCoder(..., standard=False)`, or `code(..., standard=False)`, does the same
  for a list of texts, and `CodedText.standard` now says whether the concept is
  standard instead of always `True`. See
  [Quick start: ICD-10-CM coding](getting-started/quick_start_icd10cm.md),
  [Coding to classification vocabularies](getting-started/coding_text.md#coding-to-classification-vocabularies)
  and the runnable `examples/icd10cm_coding.py`
  ([#121](https://github.com/precisiondata/aatm/issues/121)).
- **Every code of a source vocabulary is in the search index**
  ([#123](https://github.com/precisiondata/aatm/issues/123)). With `standard=False`,
  semantic search could not reach 4,268 of the 98,403 valid ICD-10-CM codes: those
  whose name is also a standard concept's name (A00 "Cholera"), those mapped only to
  OMOP Extension concepts (Z85.828) and those with no "Maps to" (Y92.009). The index
  now has a row for each, and records the vocabulary and domain of each name
  (`expression_vocabulary_id`, `expression_domain_id`). Searches of source
  vocabularies are filtered on them, so they return only codes of the vocabularies
  asked for, ranked by their own names, instead of keeping the few in-scope hits of an
  unfiltered search. A name shared by several concepts is embedded once. With the
  default standard vocabularies on a full Athena download, the codes that map to none
  of them add about 1.35 million rows (540,000 distinct names), most of them SPL and
  NDC drug products, so the build takes longer. Rows of codes
  that map to no standard concept are left out of unfiltered searches, so the
  standard mapping pipeline is unchanged. After the datasets are built, `aatm init`
  reports any valid concept of a source vocabulary that the index would miss.
- **`aatm init --rate-limit`, `--no-rate-limit` and `--chunk-size`** tune how fast the
  vector database is built. With an API model such as `gemini-embedding-001`, the build
  was held to the model's default of 3000 texts per minute in requests of 100 texts,
  about 18 hours for the default vocabularies. `--rate-limit` raises that limit to
  match your quota, `--no-rate-limit` removes it, and `--chunk-size` sets the texts
  sent per embeddings request.
- **Concurrent embeddings requests for API models**, with `aatm init --concurrency N`.
  Gemini and OpenAI embedding functions split each call into requests within the
  provider's limit on inputs per request (100 texts for Gemini, 2048 for OpenAI), so
  `--chunk-size` above 100 no longer fails with Gemini, and send up to `N` of them at
  a time. Requests go through the limiter of `aatm.llm.limits`: rate-limit (429),
  server and connection errors are retried with backoff instead of stopping the build,
  and limits set with `set_rate_limits("gemini", ...)` apply. The default chunk of an
  API model is 100 texts per concurrent request. With `gemini-embedding-001`,
  `--concurrency 4` embedded about 2.5 times as many texts per second as one request
  at a time.

- **Query and document prompts for local embedding models**
  ([#125](https://github.com/precisiondata/aatm/issues/125)). EmbeddingGemma now embeds
  indexed names with its `document` prompt and queries with its `query` prompt, and
  Qwen3 Embedding uses its instruction for queries only, as the models were trained.
  Over all ICD-10-CM names, `Hypertension` finds I10 among the ten nearest names, which
  were not among the thirty nearest before; on 20 clinical notes, 23 of their 43 codes
  were among the ten nearest names of a mention instead of 20. The vector database
  records the prompts (`aatm_document_prompt`, `aatm_query_prompt`), searches use the
  ones it records, and a retriever whose query prompt differs from them logs a warning.
  Local embedding functions have an `embed_query` method for queries. See
  [Embedding prompts](getting-started/env.md#embedding-prompts).

### Fixes

- **`aatm init` with a single standard vocabulary.** The dataset queries listed the
  vocabularies as a Python tuple, `('SNOMED',)`, which SQLite rejects.

- **Code lookups in source vocabularies leave out deleted codes.** With
  `standard=False`, `code_lookup` returned invalid concepts, which the agent could then
  answer with. Standard lookups still return them, since a deprecated code can map to
  a standard concept.
- **`aatm init` no longer runs out of memory building the vocabulary database.** Each
  vocabulary file was read whole into memory before being written: on a full Athena
  download, `CONCEPT_RELATIONSHIP.csv` (2 GB) took about 17 GB and the process was
  killed. Files are now imported 500,000 rows at a time; the same download builds with
  a peak of 1.3 GB.

### Upgrading

- **Bring the search index up to date** to search source vocabularies such as
  ICD-10-CM with every code: run `aatm init`, choose *Overwrite* for the datasets and
  *Repair* for the vector database. The repair rewrites the metadata of the records the
  index holds, without embedding them again, and embeds only the codes it lacked. An
  index you keep as it is still works: source-vocabulary searches fall back to the
  earlier behaviour.
- **Rebuild EmbeddingGemma and Qwen3 Embedding indexes** to search them with the
  prompts: run `aatm init` and choose *Overwrite* for the vector database, which embeds
  every name again. *Repair* keeps the prompts the index was built with, since mixing
  them would make its embeddings incomparable. An index you keep is still searched as
  it was built, with a warning. API models (Gemini, OpenAI) are unchanged.

## 0.4.0

0.4.0 takes the notes-to-OMOP pipeline from a few notes in memory to full datasets:
resumable runs, batch pricing, sharding, a dry run with a cost estimate, a pilot
workspace and a command line for all of it. It also adds an agent that searches the
vocabularies, decision models, and two hosted vector databases.

### Upgrading from 0.3

Most code runs unchanged. Check these:

- **`mapper=` is now `coder=`** on `OmopTableBuilder` and `OmopExtractionPipeline`.
  `mapper=` still works with a `DeprecationWarning`, and will be removed in a later
  minor version.
- **The retriever defaults to the index `aatm init` built.** `TerminologyMapper()`,
  `load_retriever()`, `AgenticCoder(model)` and `aatm map` without a retriever use the
  embedding model recorded in `.aatm/config.yaml`. Naming a model whose index is not
  built raises `VectorDatabaseNotBuiltError`, which lists the indexes that are. Indexes
  built with 0.3 are not recorded: if you have several, pass `retriever=` or run
  `aatm init --embedding-model <model>` and choose *Skip* to record one.
- **Extraction concurrency.** `SimpleLLMExtractor` used to make one call at a time
  (`max_concurrency=1`). It now sets no cap of its own and relies on
  `aatm.llm.set_rate_limits`, with retries on rate-limit and transient errors for every
  call. A chunked run keeps 16 calls in flight with a hosted API and 4 with a local
  server unless you set `max_concurrency`.
- **Coded concepts are checked against the vocabulary.** A `map` result that is not a
  standard concept is stored as `0` and reported `unmapped`, and one of the wrong
  domain is reported `domain_mismatch`, whatever the coder says.
- **`pyarrow`** is a declared dependency (it was already installed through `datasets`).

### Notes to OMOP tables at scale

- **Chunked runs** with `pipeline.run(source, output_dir)`: notes are read in chunks
  from CSV, Parquet, DataFrames, lists or SQL (`notes_from_sql`), and tables are written
  as Parquet. A ledger records every extraction, so a run resumes where it stopped,
  retries failed notes, and never pays for a model call twice. Extraction streams across
  chunks, without waiting for each chunk to finish.
- **Rebuilds** with `pipeline.rebuild(output_dir)`: rebuild the tables from the stored
  extractions after editing an `omop` block or changing coder, with no model call.
- **Observability**: a progress line with throughput, time left, tokens and cost, and a
  summary per run broken down by stage, saved as JSON in `runs/`.
- **Batch extraction** with `batch=True` through the OpenAI, Anthropic and Gemini batch
  APIs, at about half the price. Pending jobs survive a stopped run.
- **Sharding** with `shard=(index, count)` and `run_sharded`, across processes,
  machines or scheduler jobs. Row ids are derived from the note id, so shards never
  clash.
- **`pipeline.plan(...)`**: a dry run that shows the settings a run would use, the notes
  left, an estimate of calls, tokens, cost and time from a pilot, and warnings with a
  fix.
- **`Pilot`**: versioned runs on a fixed sample, with `pilot.compare(...)` showing the
  rows, issues, mentions, codes and cost that changed between versions.
- **Command line**: `aatm omop run`, `rebuild`, `status`, `failures`, and
  `aatm omop pilot log` / `compare`, with options in a YAML file and exit codes for
  schedulers.

### Coding extracted text

- **Concept search agent**: `AgenticCoder` (OMOP tables) and `AgenticSelector`
  (terminology mapping) search the vocabularies with semantic and lexical search, code
  lookups, concept details and the hierarchy, and read the note's context. On a lab
  benchmark it coded 29 of 30 tests correctly, against 14 for an LLM selector.
- **Coding cache**: `cache=True` stores each coding result on disk and reuses it for
  identical inputs across chunks, runs and rebuilds. `aatm cache info` and
  `aatm cache clear` manage it.
- **Coder protocols**: `TextCoder`, `ContextualTextCoder` and `CacheableCoder` define
  what a coder of your own needs.

### Decision models

- `DecisionModel` answers closed-set questions with probabilities, with OpenAI, Gemini
  and Jev backends.
- `DecisionSelector` picks among retrieved candidates with one.
- `DecisionAttributeLabeller` labels or verifies entity attributes with one
  (`attribute_labeller=`, or `--labeller` on the command line).

### Setup and infrastructure

- **`aatm init --vocab-zip`** sets up the vocabularies from the link Athena emails, or
  the downloaded zip.
- **Chroma Cloud and Pinecone** as alternatives to a local ChromaDB index
  (`AATM_VECTOR_DB=cloud` or `pinecone`), with `aatm vector-db check` and
  `aatm vector-db upload`.
- **Faster retrieval and builds**: filtered queries over-fetch without the filter
  instead of using ChromaDB's slow filtered search; large queries are split into
  batches; local embeddings are batched by token budget and use free GPU memory.
- **Rate limits and retries** for every LLM call, set once with `set_rate_limits`, and
  `on_error="record"` to keep a batch going when one note fails.
- **JSON Schema for entity definitions**: completion and inline errors in your editor.

### Fixes

- `TerminologyMapper.map` and `amap` wrote their results to the mapper's own folder
  and ignored the `output_dir` argument. They now write to the folder given.
- `pipeline.plan()` estimated the notes left from counts alone, so new notes next to an
  earlier run could show as "0 to extract". It now matches note ids with the run's
  ledger when they are cheap to read (lists, DataFrames, Parquet), and
  `RunPlan.by_note_id` says which method was used. A sharded plan counts the notes of
  its shard exactly.
- `Pilot.compare` with the same version twice crashed; it now says so.
- `aatm amap`, which was never implemented, is hidden from the command line help.

### Documentation

- Versioned documentation (latest, previous and dev).
- A [command line reference](reference/cli.md) generated from the CLI, with every
  command, argument and option; clearer `--help` texts for `init`, `map`, `search-ui`
  and `serve`.
- New pages: [Start here](getting-started/index.md),
  [Set up the vocabularies](getting-started/setup.md), a
  [notes-to-OMOP quick start](getting-started/quick_start_omop.md), a
  [high-level guide](getting-started/high_level.md) and a
  [low-level guide](getting-started/low_level.md). The OMOP guide is split into
  [the tables](getting-started/omop_tables.md),
  [coding extracted text](getting-started/coding_text.md) and
  [processing large datasets](getting-started/large_datasets.md).
