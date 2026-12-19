# Vocabulary views

`aatm init` builds one index and one database, and both contain the answers to many
mapping tasks. The index holds the names of source concepts next to the standard concept
they map to, so a search for an ICD-10-CM description can match that same description and
return its mapping. The database holds the *Maps to* relationships.

That is right for production, where earlier mappings should be used. It makes results
misleading on a mapping benchmark built from OMOP.

A **view** is a named, restricted copy of the vocabulary with its own index and database.
What you leave out is **absent from its files**, not filtered when searching, so a
missing filter can't expose it.

## Build a view

You need the vocabulary database of `aatm init` (`.aatm/omop.db`). Describe the view in a
YAML file:

```yaml
# views/benchmark.yaml
name: benchmark
standard_vocabularies: [SNOMED]
source_vocabularies: []                     # e.g. [ICD10CM]
names: [standard_concept, standard_concept_synonym]
relationships: [Is a, Subsumes]
exclude_concepts: reserved_concept_ids.txt  # optional, relative to this file
exclude_names: reserved_names.txt           # optional
```

```bash
aatm view build views/benchmark.yaml
```

This writes `.aatm/views/benchmark/`, with `index/`, `omop.db` and `manifest.json`. The
command never asks a question. It fails if the view exists, unless you pass
`--overwrite`; a build that fails leaves the existing view as it was.

| Setting | What it does |
|---|---|
| `name` | The name of the view and of its folder |
| `standard_vocabularies` | The valid standard concepts of these vocabularies are in the view: `SNOMED`, `RxNorm`, `LOINC` |
| `source_vocabularies` | The other valid concepts of these vocabularies are in the view, e.g. `ICD10CM`, if `names` has a kind of source name |
| `names` | The kinds of names to index, in any combination: `standard_concept`, `standard_concept_synonym`, `source_concept`, `source_concept_synonym` |
| `relationships` | The relationships to keep. A relationship is kept only when both concepts are in the view |
| `exclude_concepts` | A file with the concept ids to leave out, one per line |
| `exclude_names` | A file with the names to leave out, one per line |
| `embedding_model` | The embedding model of the index. By default, the one of the local index built last or, without one, of the PostgreSQL index if `AATM_VECTOR_DB=pgvector` |
| `vector_db` | Where to keep the index: `local` (the default) or `pgvector`, see [Views in PostgreSQL](#views-in-postgresql) |

`names` chooses what the **index** holds. The database always holds the names and
synonyms of the concepts in the view, for lexical search.

## Open a view

```python
from aatm.concept_search import ConceptSearchAgent, ConceptSearchTools
from aatm.vocabulary_views import load_view

view = load_view("benchmark")
tools = ConceptSearchTools(view.retriever, view.vocabulary)
agent = ConceptSearchAgent("openai/gpt-5-mini", tools)
```

A view is only used when you open it by name. It is never the default retriever. Pass
both its retriever and its vocabulary: a component given only the retriever may fall back
to `.aatm/omop.db`, which has everything.

## Mappings

Mapping relationships are kept only if you list them.

- **With `Maps to`**, source names are indexed with the standard concept they map to, as
  `aatm init` does.
- **Without it**, source names are indexed only as names of their own concept, with no
  trace of a mapping in the index or the database.

So a view can make ICD-10-CM the target without giving away its SNOMED mappings:

```yaml
name: icd10cm
source_vocabularies: [ICD10CM]
names: [source_concept, source_concept_synonym]
relationships: [Is a, Subsumes]
```

Search it with `standard=False`:

```python
view = load_view("icd10cm")
tools = ConceptSearchTools(view.retriever, view.vocabulary)
tools.semantic_search("left knee osteoarthritis", vocabularies=["ICD10CM"], standard=False)
```

A direct call to a retriever leaves out names without a standard concept unless it has a
filter, so give it one, e.g. `where={"expression_vocabulary_id": "ICD10CM"}`.

!!! note "Views remove data; `show_mappings=False` only hides text"
    `ConceptSearchTools(show_mappings=False)` (see
    [Limiting the agent's tools](coding_text.md#limiting-the-agents-tools)) leaves
    mappings out of what the tools print. The source names in the index still affect
    which concepts are found. Use a view when the data itself must not be there.

## Leaving out concepts and names

Excluded concepts and names are in no index record and no database table. Both are
written from nothing, and the index by a separate process that gets only the view's
records, because ChromaDB saves memory it didn't clear in its files. Names are compared
after Unicode normalization, ignoring case and repeated spaces.

- **Excluding a concept doesn't exclude its name elsewhere.** Another concept can have
  the same name or synonym, e.g. an ICD-10-CM code named like a SNOMED concept. To
  remove a name everywhere, list it in `exclude_names`.
- **A name that is the main name of a concept that stays** stops the build: a concept
  can't be kept without its name. Exclude the concept too.
- **The hierarchy can have gaps.** A concept whose only parent is excluded no longer has
  a direct parent. The manifest counts these, and no replacement link is added. The
  distances in `concept_ancestor` are the original ones, so a distance of 2 without a
  concept in between shows that one was left out, but not which.

## Embeddings

Vectors are copied from the index `aatm init` built with the same model, and only the
names it lacks are embedded. The local index is used if there is one. Otherwise, with
`AATM_VECTOR_DB=pgvector`, it is the one in PostgreSQL, and the build stops if the server
can't be reached.

`--reuse-from` chooses another index:

| `--reuse-from` | Copies from |
|---|---|
| `.aatm/views/<other>` | Another view, wherever its index is |
| `pgvector` | The index `aatm init` built in PostgreSQL |
| Any other folder | The local index in it |

An index is only read, and is reused only if its precision is the one you ask for. New
names are embedded with its precision and prompts.

Without an index to copy from, every name is embedded, which costs money with an API
model. Indexes in Chroma Cloud or Pinecone are not read.

## Views in PostgreSQL

With `vector_db: pgvector` in the YAML file, or `--vector-db pgvector`, the index is a
table in the PostgreSQL database of `AATM_PG_DSN` (see
[Environment variables](env.md#postgresql-with-pgvector)):

```bash
aatm view build views/benchmark.yaml --vector-db pgvector
```

`omop.db` and `manifest.json` stay in the view's folder, and the manifest names the
table. `load_view` opens it like any other view. `AATM_VECTOR_DB` doesn't decide where
views go: they are local unless you ask.

Every build makes a new table, which only ever gets the view's names. The table of a view
that is replaced is deleted once the new one is complete.

!!! warning "The same login may read the full index"
    The table of a view has nothing that was left out, but the index of `aatm init` can be
    in the same database, with every mapping. Whoever has the connection string can read
    it. If the system you evaluate has access to it, use a local view, or a separate
    database with its own login.

A build that is killed can leave its table behind. Its name has `_view_<name>_` in it,
and no manifest names it.

## Delete a view

```bash
aatm view delete benchmark
```

This deletes the folder and, for a view in PostgreSQL, its table. Deleting only the folder
would leave the table. Add `--yes` to skip the question. From Python, use
`delete_view("benchmark")`.

## The manifest

`manifest.json` records how the view was built: its settings, the versions of AATM and of
the vocabularies, the embedding model, the number of rows, records, excluded concepts
and hierarchy gaps, the PostgreSQL table if there is one, and the SHA-256 of each file.
It gives only the *number* of excluded
concepts and names, so keep the lists, outside the view, if you need them.

The same inputs give the same record ids, row counts and database. To compare two
builds, use `index.records_sha256` and the hash of `omop.db`. The other hashes of the
index differ between builds, and ChromaDB changes its `chroma.sqlite3` when the view is
opened.
