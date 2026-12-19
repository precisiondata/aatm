"""Vocabulary views: named, restricted copies of the vocabulary and its index.

``aatm init`` builds one index and one database for production, where earlier mappings
should be used. Both hold the answers to many mapping tasks: source names are indexed
with the standard concept they map to, and the database has the ``Maps to``
relationships. Results on a mapping benchmark built from OMOP are then misleading.

A **view** has its own index and database, with only the names, relationships and
concepts chosen. What is left out is absent from the files, not filtered when searching,
so a missing filter can't expose it.

```yaml
# views/benchmark.yaml
name: benchmark
standard_vocabularies: [SNOMED]
source_vocabularies: []                     # e.g. [ICD10CM]
names: [standard_concept, standard_concept_synonym]
relationships: [Is a, Subsumes]
exclude_concepts: reserved_concept_ids.txt  # optional
exclude_names: reserved_names.txt           # optional
```

```bash
aatm view build views/benchmark.yaml
```

```python
from aatm.concept_search import ConceptSearchTools
from aatm.vocabulary_views import load_view

view = load_view("benchmark")
tools = ConceptSearchTools(view.retriever, view.vocabulary)
```

A view is a folder, ``.aatm/views/<name>/``, with ``index/`` (a local ChromaDB
database), ``omop.db`` and ``manifest.json``. It is built from the vocabulary database
of ``aatm init``, and its embeddings are copied from an index already built with the
same model when there is one.

With ``vector_db: pgvector``, the index is a new PostgreSQL table instead. It holds only
the view's names, but it can be next to the table of ``aatm init``, which the same login
can read.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol, get_args

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aatm.concept_search.tools import VocabularySearch
from aatm.data_models.data_models import (
    ExpressionMetadata,
    ExpressionOrigin,
    StandardVocabulary,
)
from aatm.logs import get_logger
from aatm.omop.vocabulary import DEFAULT_VOCABULARY_DB, index_vocabulary_database

if TYPE_CHECKING:
    from aatm.vector_db import PgVectorConnection

logger = get_logger(__name__)

VIEWS_DIR = Path(".aatm/views")
"""Where views are built, one folder each."""

INDEX_DIR = "index"
DATABASE_FILE = "omop.db"
MANIFEST_FILE = "manifest.json"

MANIFEST_VERSION = 1

NameKind = Literal[
    "standard_concept",
    "standard_concept_synonym",
    "source_concept",
    "source_concept_synonym",
]
"""The kinds of names a view can index.

``standard_concept`` and ``standard_concept_synonym`` are the names and synonyms of the
standard concepts of ``standard_vocabularies`` (the targets of a mapping);
``source_concept`` and ``source_concept_synonym`` those of the other concepts, of
``source_vocabularies``.
"""

ViewVectorDb = Literal["local", "pgvector"]
"""Where the index of a view can be."""

PGVECTOR = "pgvector"
"""As ``reuse_from``: the index ``aatm init`` built in PostgreSQL."""

_STANDARD_KINDS = ("standard_concept", "standard_concept_synonym")
_SOURCE_KINDS = ("source_concept", "source_concept_synonym")

_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ViewError(ValueError):
    """A view can't be built or opened as asked."""


def normalize_name(name: Optional[str]) -> str:
    """A name as ``exclude_names`` compares it.

    Unicode compatibility forms, case and whitespace don't matter.
    """
    if name is None:
        return ""
    folded = unicodedata.normalize("NFKC", str(name)).casefold()
    return " ".join(unicodedata.normalize("NFKC", folded).split())


# --- the configuration --------------------------------------------------------------


def _check_view_name(name: str) -> str:
    # The name is a folder's: no separators, and no leading dot.
    if not _NAME_PATTERN.fullmatch(name) or name.endswith("."):
        raise ViewError(
            f"{name!r} is not a valid view name: use letters, digits, '.', '_' and '-'"
        )
    return name


class ViewConfig(BaseModel):
    """What a vocabulary view holds.

    Attributes:
        name: Name of the view, and of its folder.
        standard_vocabularies: Vocabularies whose valid standard concepts are in the
            view: SNOMED, RxNorm or LOINC.
        source_vocabularies: Vocabularies whose other valid concepts are in the view,
            e.g. ICD10CM. Used only when `names` has a kind of source name; otherwise
            the view holds no source concept at all.
        names: The kinds of names to index, see `NameKind`.
        relationships: Relationships to keep between the concepts of the view, e.g.
            ``Is a``. With ``Maps to``, the source names are indexed with the standard
            concept they map to, as ``aatm init`` does. Without it, they are indexed
            as names of their own concept only.
        exclude_concepts: File with the concept ids to leave out, one per line.
        exclude_names: File with the names to leave out, one per line.
        embedding_model: Embedding model of the index, by its registry name. Defaults
            to the model of the local index built last or, without one, of the
            PostgreSQL index if ``AATM_VECTOR_DB`` is ``pgvector``.
        vector_db: Where to keep the index: ``local`` (ChromaDB files in the view's
            folder) or ``pgvector`` (a new table in the PostgreSQL database of
            ``AATM_PG_DSN``). ``AATM_VECTOR_DB`` doesn't change it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    standard_vocabularies: list[str] = Field(default_factory=list)
    source_vocabularies: list[str] = Field(default_factory=list)
    names: list[NameKind]
    relationships: list[str] = Field(default_factory=list)
    exclude_concepts: Optional[Path] = None
    exclude_names: Optional[Path] = None
    embedding_model: Optional[str] = None
    vector_db: ViewVectorDb = "local"

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _check_view_name(value)

    @field_validator(
        "standard_vocabularies", "source_vocabularies", "names", "relationships"
    )
    @classmethod
    def _without_repeats(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def _consistent(self) -> ViewConfig:
        supported = [v.value for v in StandardVocabulary]
        unknown = [v for v in self.standard_vocabularies if v not in supported]
        if unknown:
            raise ValueError(
                f"standard_vocabularies can be {', '.join(supported)}, not "
                f"{', '.join(unknown)}. List other vocabularies in source_vocabularies"
            )
        if not self.names:
            raise ValueError(
                f"names needs at least one of {', '.join(get_args(NameKind))}"
            )
        for kinds, vocabularies in (
            (_STANDARD_KINDS, "standard_vocabularies"),
            (_SOURCE_KINDS, "source_vocabularies"),
        ):
            chosen = [kind for kind in self.names if kind in kinds]
            if chosen and not getattr(self, vocabularies):
                raise ValueError(f"names has {chosen[0]}, which needs {vocabularies}")
        return self

    @property
    def has_source_names(self) -> bool:
        """Whether the view has source concepts."""
        return any(kind in _SOURCE_KINDS for kind in self.names)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ViewConfig:
        """Read a view's YAML file. Paths in it are relative to the file.

        Raises:
            ViewError: If the file can't be read or is not a valid configuration.
        """
        path = Path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as e:
            raise ViewError(f"Can't read {path}: {e}") from e
        except yaml.YAMLError as e:
            raise ViewError(f"{path} is not valid YAML: {e}") from e
        if not isinstance(data, dict):
            raise ViewError(f"{path} must hold the settings of a view")
        try:
            config = cls.model_validate(data)
        except ValueError as e:
            raise ViewError(f"{path}: {e}") from e
        for name in ("exclude_concepts", "exclude_names"):
            value = getattr(config, name)
            if value is not None:
                setattr(config, name, path.parent / value)
        return config


def _read_lines(path: Path) -> list[str]:
    try:
        # utf-8-sig: spreadsheets and Windows editors add a byte order mark.
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise ViewError(f"Can't read {path}: {e}") from e
    return [line.strip() for line in text.split("\n") if line.strip()]


def _read_ids(path: Optional[Path]) -> set[str]:
    ids = set()
    for line in _read_lines(path) if path else []:
        if not re.fullmatch(r"[0-9]+", line):
            raise ViewError(f"{path}: {line!r} is not a concept id. Write one per line")
        ids.add(str(int(line)))
    return ids


def _read_names(path: Optional[Path]) -> set[str]:
    return {normalize_name(line) for line in _read_lines(path)} if path else set()


# --- the database -------------------------------------------------------------------

# The tables and columns copied. Other tables are left out: `source_to_concept_map`
# holds mappings, `drug_strength` refers to concepts outside the view, and the rows of
# `domain`, `concept_class` and `relationship` are concepts themselves, as are those of
# `vocabulary` (hence no `vocabulary_concept_id`).
_TABLE_COLUMNS = {
    "concept": (
        "concept_id",
        "concept_name",
        "domain_id",
        "vocabulary_id",
        "concept_class_id",
        "standard_concept",
        "concept_code",
        "valid_start_date",
        "valid_end_date",
        "invalid_reason",
    ),
    "concept_synonym": ("concept_id", "concept_synonym_name", "language_concept_id"),
    "concept_relationship": (
        "concept_id_1",
        "concept_id_2",
        "relationship_id",
        "valid_start_date",
        "valid_end_date",
        "invalid_reason",
    ),
    "concept_ancestor": (
        "ancestor_concept_id",
        "descendant_concept_id",
        "min_levels_of_separation",
        "max_levels_of_separation",
    ),
    "vocabulary": (
        "vocabulary_id",
        "vocabulary_name",
        "vocabulary_reference",
        "vocabulary_version",
    ),
}


def _marks(values: Sequence[str]) -> str:
    return f"({','.join('?' * len(values))})"


def _in(column: str, table: str) -> str:
    # The cast compares ids as text whatever the source's column type, and keeps
    # SQLite on one scan of the table: an index lookup per id is slower here.
    return f"CAST({column} AS TEXT) IN (SELECT id FROM temp.{table})"


_EXCLUDED_NAMES = "(SELECT name FROM temp.excluded_names)"


class _ViewDatabase:
    """Builds a view's database: a new file that only ever gets the view's rows.

    Nothing is deleted from it, so no trace of what is left out remains in free pages.
    The lists of excluded ids and names are in temporary tables, outside the file.
    """

    def __init__(self, config: ViewConfig, source: Path, path: Path):
        self.config = config
        self.path = path
        self.excluded_ids = _read_ids(config.exclude_concepts)
        self.excluded_names = _read_names(config.exclude_names)
        self.con = sqlite3.connect(path.resolve().as_uri(), uri=True)
        self.con.execute("PRAGMA main.secure_delete = ON")
        self.con.create_function(
            "normalize_name", 1, normalize_name, deterministic=True
        )
        self.con.execute(
            "ATTACH DATABASE ? AS src", (f"{source.resolve().as_uri()}?mode=ro",)
        )
        self.source_tables = {
            table
            for (table,) in self.con.execute(
                "SELECT name FROM src.sqlite_master WHERE type = 'table'"
            )
        }

    def close(self) -> None:
        self.con.close()

    def build(self) -> dict[str, Any]:
        """Copy the view's rows, and return what the manifest says about them."""
        missing = {"concept", "concept_relationship"} - self.source_tables
        if missing:
            raise ViewError(
                f"The vocabulary database has no table {', '.join(sorted(missing))}"
            )
        self._check_relationships()
        self._choose_concepts()
        self._check_names()

        relationships = self.config.relationships
        self._copy("concept", _in("t.concept_id", "view_ids"))
        self._copy(
            "concept_synonym",
            f"{_in('t.concept_id', 'view_ids')} "
            f"AND normalize_name(t.concept_synonym_name) NOT IN {_EXCLUDED_NAMES}",
            # The language is a concept too, e.g. SNOMED's "English language".
            language_concept_id="CASE WHEN "
            f"{_in('t.language_concept_id', 'excluded_ids')} "
            "THEN NULL ELSE t.language_concept_id END",
        )
        self._copy(
            "concept_relationship",
            f"t.relationship_id IN {_marks(relationships)} "
            "AND t.invalid_reason IS NULL "
            f"AND {_in('t.concept_id_1', 'view_ids')} "
            f"AND {_in('t.concept_id_2', 'view_ids')}",
            relationships,
        )
        self._copy(
            "concept_ancestor",
            f"{_in('t.ancestor_concept_id', 'view_ids')} "
            f"AND {_in('t.descendant_concept_id', 'view_ids')}",
        )
        self._copy(
            "vocabulary",
            "t.vocabulary_id IN (SELECT vocabulary_id FROM main.concept)",
            vocabulary_name="CASE WHEN normalize_name(t.vocabulary_name) "
            f"IN {_EXCLUDED_NAMES} THEN NULL ELSE t.vocabulary_name END",
        )
        self.con.commit()
        index_vocabulary_database(self.path)
        return self._contents()

    def _contents(self) -> dict[str, Any]:
        return {
            "vocabulary_versions": dict(
                self.con.execute(
                    "SELECT vocabulary_id, vocabulary_version FROM main.vocabulary "
                    "ORDER BY vocabulary_id"
                )
            ),
            "database": {
                "rows": {
                    table: self._count(f"SELECT COUNT(*) FROM main.{table}")
                    for table in _TABLE_COLUMNS
                },
                "concepts_by_vocabulary": dict(
                    self.con.execute(
                        "SELECT vocabulary_id, COUNT(*) FROM main.concept "
                        "GROUP BY vocabulary_id ORDER BY vocabulary_id"
                    )
                ),
                "relationships": {
                    relationship: self._count(
                        "SELECT COUNT(*) FROM main.concept_relationship "
                        "WHERE relationship_id = ?",
                        [relationship],
                    )
                    for relationship in self.config.relationships
                },
            },
            "excluded": {
                "concept_ids_given": len(self.excluded_ids),
                "concepts_removed": self._count("SELECT COUNT(*) FROM temp.removed"),
                "names_given": len(self.excluded_names),
            },
            "hierarchy_gaps": self._hierarchy_gaps(),
        }

    def _count(self, sql: str, params: Sequence[Any] = ()) -> int:
        return int(self.con.execute(sql, params).fetchone()[0])

    def _check_relationships(self) -> None:
        """Refuse a misspelt relationship, which would keep no row."""
        if "relationship" not in self.source_tables:
            return
        known = {
            name
            for (name,) in self.con.execute(
                "SELECT relationship_id FROM src.relationship"
            )
        }
        unknown = [r for r in self.config.relationships if r not in known]
        if unknown:
            raise ViewError(
                f"The vocabulary has no relationship {', '.join(map(repr, unknown))}"
            )

    def _choose_concepts(self) -> None:
        """Fill the temporary tables of concept ids.

        ``view_ids`` are the concepts of the view, ``source_ids`` those of them that
        are source concepts, and ``removed`` those in scope but excluded.
        """
        con, config = self.con, self.config
        for table in ("scope", "excluded_ids", "view_ids", "source_ids", "removed"):
            con.execute(
                f"CREATE TEMP TABLE {table} (id TEXT PRIMARY KEY) WITHOUT ROWID"
            )
        con.execute(
            "CREATE TEMP TABLE excluded_names (name TEXT PRIMARY KEY) WITHOUT ROWID"
        )
        con.executemany(
            "INSERT INTO temp.excluded_ids VALUES (?)",
            [(i,) for i in self.excluded_ids],
        )
        con.executemany(
            "INSERT INTO temp.excluded_names VALUES (?)",
            [(name,) for name in self.excluded_names],
        )
        standard = config.standard_vocabularies
        source = config.source_vocabularies if config.has_source_names else []
        select = (
            "SELECT CAST(concept_id AS TEXT) FROM src.concept "
            "WHERE invalid_reason IS NULL AND "
        )
        is_target = f"(standard_concept = 'S' AND vocabulary_id IN {_marks(standard)})"
        con.execute(f"INSERT OR IGNORE INTO temp.scope {select}{is_target}", standard)
        con.execute(
            f"INSERT OR IGNORE INTO temp.source_ids {select}"
            # The flag is NULL for most source concepts: IS NOT TRUE covers it.
            f"vocabulary_id IN {_marks(source)} AND {is_target} IS NOT TRUE",
            [*source, *standard],
        )
        for kind, vocabularies, table in (
            ("standard", standard, "scope"),
            ("source", source, "source_ids"),
        ):
            found = {
                vocabulary
                for (vocabulary,) in con.execute(
                    "SELECT DISTINCT vocabulary_id FROM src.concept "
                    f"WHERE {_in('concept_id', table)}"
                )
            }
            if empty := [v for v in vocabularies if v not in found]:
                raise ViewError(
                    f"The vocabulary database has no valid {kind} concept of "
                    f"{', '.join(empty)}"
                )
        con.execute("INSERT OR IGNORE INTO temp.scope SELECT id FROM temp.source_ids")
        excluded = "(SELECT id FROM temp.excluded_ids)"
        con.execute(
            f"INSERT INTO temp.removed SELECT id FROM temp.scope WHERE id IN {excluded}"
        )
        con.execute(
            "INSERT INTO temp.view_ids SELECT id FROM temp.scope "
            f"WHERE id NOT IN {excluded}"
        )
        con.execute(f"DELETE FROM temp.source_ids WHERE id IN {excluded}")

    def _check_names(self) -> None:
        """Refuse an excluded name that is the main name of a concept that stays."""
        if not self.excluded_names:
            return
        rows = self.con.execute(
            "SELECT concept_id, vocabulary_id, concept_name FROM src.concept "
            f"WHERE {_in('concept_id', 'view_ids')} "
            f"AND normalize_name(concept_name) IN {_EXCLUDED_NAMES}"
        ).fetchall()
        if rows:
            examples = "; ".join(f"{i} {v} {name!r}" for i, v, name in rows[:5])
            more = "; ..." if len(rows) > 5 else ""
            raise ViewError(
                f"{len(rows)} concept(s) that stay in the view have an excluded name "
                f"as their main name: {examples}{more}. Exclude these concepts too, "
                "with exclude_concepts, or keep the names"
            )

    def _copy(
        self, table: str, where: str, params: Sequence[Any] = (), **replace: str
    ) -> None:
        """Create a table of the view with the source's rows that match `where`.

        `replace` gives the SQL of the columns that aren't copied as they are. A table
        or column the source lacks is left empty.
        """
        columns = _TABLE_COLUMNS[table]
        self.con.execute(
            f"CREATE TABLE main.{table} ({', '.join(f'{c} TEXT' for c in columns)})"
        )
        if table not in self.source_tables:
            return
        present = {
            row[1] for row in self.con.execute(f"PRAGMA src.table_info({table})")
        }
        values = ", ".join(
            replace.get(c, f"t.{c}") if c in present else "NULL" for c in columns
        )
        self.con.execute(
            f"INSERT INTO main.{table} SELECT {values} FROM src.{table} t "
            f"WHERE {where}",
            params,
        )

    def _hierarchy_gaps(self) -> dict[str, dict[str, int]]:
        """How many concepts lost all their direct parents, or children, to exclusion.

        For each source of the hierarchy: ``concept_ancestor``, and the "Is a" and
        "Subsumes" relationships the view keeps.
        """

        def count(table: str, this: str, other: str, condition: str) -> int:
            if table not in self.source_tables:
                return 0
            return self._count(
                f"SELECT COUNT(DISTINCT t.{this}) FROM src.{table} t "
                f"WHERE {condition.format('t')} AND {_in(f't.{other}', 'removed')} "
                f"AND {_in(f't.{this}', 'view_ids')} "
                f"AND NOT EXISTS (SELECT 1 FROM main.{table} k "
                f"WHERE k.{this} = CAST(t.{this} AS TEXT) AND {condition.format('k')})"
            )

        ancestor, descendant = "ancestor_concept_id", "descendant_concept_id"
        direct = "{0}.min_levels_of_separation = '1'"
        gaps = {
            "concept_ancestor": {
                "without_direct_parent": count(
                    "concept_ancestor", descendant, ancestor, direct
                ),
                "without_direct_child": count(
                    "concept_ancestor", ancestor, descendant, direct
                ),
            }
        }
        for relationship, key in (
            ("Is a", "without_direct_parent"),
            ("Subsumes", "without_direct_child"),
        ):
            if relationship in self.config.relationships:
                gaps.setdefault("concept_relationship", {})[key] = count(
                    "concept_relationship",
                    "concept_id_1",
                    "concept_id_2",
                    f"{{0}}.relationship_id = '{relationship}' "
                    "AND {0}.invalid_reason IS NULL",
                )
        return gaps

    # --- the names to index ---

    def names(self) -> Iterator[tuple[ExpressionOrigin, pd.DataFrame]]:
        """The names to index, by origin, read from the view's own database.

        The queries are those of ``aatm init`` (``sql_commands.yaml``), run on a
        database without the concepts and relationships the view leaves out. Source
        names without a mapping in the view have an origin of their own, which says
        nothing of the mappings left out.
        """
        from aatm.local_database_utils import sql_string_list

        commands = yaml.safe_load(
            files("aatm").joinpath("sql_commands.yaml").read_text(encoding="utf-8")
        )
        vocabularies = sql_string_list(self.config.standard_vocabularies)
        mapped_origins = {
            "source_concept": ExpressionOrigin.NON_STANDARD_CONCEPT,
            "source_concept_synonym": ExpressionOrigin.NON_STANDARD_CONCEPT_SYNONYM,
        }

        def dataset(name: str) -> str:
            # Its tables are the view's: SQLite looks in `main` before `src`.
            return commands[name]["sql"].format(standard_vocabulary_list=vocabularies)

        for kind in get_args(NameKind):
            if kind not in self.config.names:
                continue
            if kind in _STANDARD_KINDS:
                yield ExpressionOrigin(kind), pd.read_sql(dataset(kind), self.con)
                continue
            if "Maps to" in self.config.relationships:
                origin = mapped_origins[kind]
                sql = (
                    f"SELECT * FROM ({dataset(origin.value)}) "
                    "WHERE expression_concept_id IN (SELECT id FROM temp.source_ids)"
                )
                yield origin, pd.read_sql(sql, self.con)
            sql = _unmapped_names_sql(kind == "source_concept_synonym", vocabularies)
            yield ExpressionOrigin(kind), pd.read_sql(sql, self.con)


def _unmapped_names_sql(synonyms: bool, standard_vocabularies: str) -> str:
    """Names of the source concepts that map to no standard concept in the view."""
    name = "s.concept_synonym_name" if synonyms else "c.concept_name"
    join = (
        "JOIN main.concept_synonym s ON s.concept_id = c.concept_id" if synonyms else ""
    )
    return f"""
        SELECT {name} AS expression,
            c.concept_id AS expression_concept_id,
            c.vocabulary_id AS expression_vocabulary_id,
            c.domain_id AS expression_domain_id
        FROM main.concept c {join}
        WHERE c.concept_id IN (SELECT id FROM temp.source_ids)
            AND NOT EXISTS (
                SELECT 1 FROM main.concept_relationship r
                JOIN main.concept t ON t.concept_id = r.concept_id_2
                WHERE r.concept_id_1 = c.concept_id
                    AND r.relationship_id = 'Maps to'
                    AND r.concept_id_1 != r.concept_id_2
                    AND t.standard_concept = 'S'
                    AND t.vocabulary_id IN {standard_vocabularies}
            )
    """


# --- the index ----------------------------------------------------------------------

_SCAN_PAGE = 20_000
"""Names read at a time from an index whose embeddings are reused."""

_WRITE_BATCH = 4096
"""Most names read, looked up and written at a time."""


def _close_client(client: Any) -> None:
    """Close a ChromaDB client, so its files can be moved (Windows locks open ones).

    Only this client: clearing ChromaDB's cache of clients would leave the others, such
    as a retriever the caller has open, without a way to close their files.
    """
    if hasattr(client, "close"):
        client.close()
    else:  # ChromaDB before `Client.close`.
        client._system.stop()


def _built_index(spec: Any) -> Path:
    """Where the local index ``aatm init`` built for a model is, or would be."""
    from aatm.built_stores import recorded_vector_databases

    for store in recorded_vector_databases("local"):
        if store.embedding_model == spec.name and Path(store.location).exists():
            return Path(store.location)
    return Path(spec.chromadb_path)


class _Source(Protocol):
    """An index to copy embeddings from. It is only read."""

    metadata: dict[str, Any]
    """What is recorded on the index, e.g. its precision."""

    def get(self, ids: list[str]) -> dict[str, tuple[Optional[str], Any]]:
        """The name and the embedding of each record there is."""

    def find(self, names: set[str]) -> dict[str, str]:
        """The id of a record for each of `names` there is."""

    def close(self) -> None:
        """Close the files or the connection."""


class _NoIndex(Exception):
    """There is no index to copy from here; says why."""


class _ChromaSource:
    """The ChromaDB index in a folder."""

    def __init__(self, path: Path, collection: str):
        from aatm.local_database_utils import get_existing_collection
        from aatm.vector_db import ChromaConnection

        # Opening a client would create the database.
        if not (path / "chroma.sqlite3").exists():
            raise _NoIndex("there is no index")
        self.client = ChromaConnection.local(str(path.resolve())).client()
        self.collection: Any = get_existing_collection(self.client, collection)
        if self.collection is None:
            self.close()
            raise _NoIndex(f"it has no collection '{collection}'")
        self.metadata = dict(self.collection.metadata or {})

    def get(self, ids: list[str]) -> dict[str, tuple[Optional[str], Any]]:
        page = self.collection.get(ids=ids, include=["embeddings", "documents"])
        return dict(zip(page["ids"], zip(page["documents"], page["embeddings"])))

    def find(self, names: set[str]) -> dict[str, str]:
        # Reads every name until all are found: ChromaDB has no index of them.
        found: dict[str, str] = {}
        for offset in range(0, self.collection.count(), _SCAN_PAGE):
            page = self.collection.get(
                limit=_SCAN_PAGE, offset=offset, include=["documents"]
            )
            for i, document in zip(page["ids"], page["documents"]):
                if document in names:
                    found.setdefault(document, i)
            if len(found) == len(names):
                break
        return found

    def close(self) -> None:
        self.collection = None
        _close_client(self.client)


class _PgSource:
    """An index table in PostgreSQL."""

    def __init__(self, connection: PgVectorConnection, table: str):
        from aatm.pgvector_store import pg_table_exists

        if not pg_table_exists(connection.dsn, table):
            raise _NoIndex("there is no such table")
        self.store = connection.open_store(table)
        self.metadata = self.store.index_metadata()

    def get(self, ids: list[str]) -> dict[str, tuple[Optional[str], Any]]:
        return self.store.get(ids)

    def find(self, names: set[str]) -> dict[str, str]:
        return self.store.find_documents(list(names))

    def close(self) -> None:
        self.store.close()


def _open_built_index(spec: Any) -> Optional[_Source]:
    """Open the index ``aatm init`` built for the model, or return ``None``.

    The local one or, if it can't be used, the one in PostgreSQL when
    ``AATM_VECTOR_DB`` is ``pgvector``.
    """
    from aatm.vector_db import resolve_vector_db_mode

    path = _built_index(spec)
    try:
        return _open_source(spec, path)
    except _NoIndex as e:
        problem = f"{path}: {e}"
    if resolve_vector_db_mode(None) == PGVECTOR:
        # A server that can't be reached is an error: without the index it has, every
        # name would be embedded again, which can cost money.
        try:
            return _open_source(spec, PGVECTOR)
        except _NoIndex as e:
            problem += f"; {_pg_table_text(*spec.pgvector_location())}: {e}"
    logger.warning(
        f"No embeddings to reuse for {spec.name} in {problem}. Every name is embedded"
    )
    return None


def _pg_table_text(connection: PgVectorConnection, table: str) -> str:
    return f"table '{table}' of PostgreSQL ({connection.location()})"


def _open_source(spec: Any, place: str | Path) -> _Source:
    """Open an index if its embeddings can be mixed with new ones.

    Args:
        spec: The registry entry of the embedding model.
        place: The folder of a local index or of a view, or `PGVECTOR`.

    Raises:
        _NoIndex: If there is no index, or its embeddings are not those of the model.
    """
    from aatm.precision import COLLECTION_DTYPE_KEY, requested_embedding_dtype
    from aatm.vector_db import PgVectorConnection

    source: _Source
    if place == PGVECTOR:
        source = _PgSource(*spec.pgvector_location())
    else:
        path = Path(place)
        manifest = _read_manifest(path)
        if manifest is None:
            source = _ChromaSource(path, spec.collection_name)
        else:
            if manifest["embedding"]["model"] != spec.name:
                raise _NoIndex(f"its model is {manifest['embedding']['model']}")
            if table := _view_table(manifest):
                source = _PgSource(PgVectorConnection.from_env(), table)
            else:
                source = _ChromaSource(path / INDEX_DIR, spec.collection_name)

    if getattr(spec.embedding_function_cls, "is_local", False):
        dtype = source.metadata.get(COLLECTION_DTYPE_KEY)
        requested = requested_embedding_dtype(None)
        problem = None
        if dtype is None:
            problem = "it doesn't record its embedding precision"
        elif requested is not None and requested != dtype:
            problem = f"its embedding precision is {dtype}, not {requested}"
        if problem is not None:
            source.close()
            raise _NoIndex(problem)
    return source


@dataclass
class _Embeddings:
    """Where a view's embeddings come from: an existing index, then the model.

    Attributes:
        spec: The registry entry of the embedding model.
        source: The index to copy embeddings from, if any.
        model_kwargs: The precision and prompts to embed with: those of the index when
            there is one.
        index_metadata: What to record on the view's index.
    """

    spec: Any
    source: Optional[_Source] = None
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    index_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(cls, spec: Any, reuse_from: str | Path | None) -> _Embeddings:
        """Open the index to copy from, if its embeddings can be mixed with new ones."""
        from aatm.local_database_utils import METADATA_VERSION, METADATA_VERSION_KEY

        if reuse_from is None:
            source = _open_built_index(spec)
        else:
            try:
                source = _open_source(spec, reuse_from)
            except _NoIndex as e:
                where = (
                    _pg_table_text(*spec.pgvector_location())
                    if reuse_from == PGVECTOR
                    else reuse_from
                )
                raise ViewError(f"Can't reuse the embeddings of {where}: {e}") from None
        result = cls(
            spec, source, index_metadata={METADATA_VERSION_KEY: METADATA_VERSION}
        )
        result._set_model_kwargs()
        return result

    def _set_model_kwargs(self) -> None:
        """Choose the precision and prompts of a local model, and record them."""
        from aatm.device import get_device
        from aatm.embedding_functions import prompt_metadata
        from aatm.precision import (
            COLLECTION_DTYPE_KEY,
            default_embedding_dtype,
            requested_embedding_dtype,
        )

        model = self.spec.embedding_function_cls
        if not getattr(model, "is_local", False):
            return
        reused = None if self.source is None else self.source.metadata
        dtype = (
            reused[COLLECTION_DTYPE_KEY]
            if reused is not None
            else requested_embedding_dtype(None)
            or default_embedding_dtype(self.spec.model_id, get_device())
        )
        self.model_kwargs["dtype"] = dtype
        self.index_metadata[COLLECTION_DTYPE_KEY] = dtype
        if hasattr(model, "prompts_of_index"):
            prompts = (
                model.default_prompts
                if reused is None
                else model.prompts_of_index(reused)
            )
            self.model_kwargs["prompts"] = prompts
            self.index_metadata.update(prompt_metadata(prompts))

    def close(self) -> None:
        if self.source is not None:
            self.source.close()

    def copy(self, names: Mapping[str, str]) -> dict[str, Any]:
        """The embeddings of the records `names` (``id -> name``) the index has."""
        if self.source is None or not names:
            return {}
        return {
            i: embedding
            for i, (document, embedding) in self.source.get(list(names)).items()
            if document == names[i]
        }

    def find(self, names: set[str]) -> dict[str, str]:
        """The id of a record of the index for each of `names` it has.

        An embedding depends on the name alone. The record of an ICD-10-CM name, say,
        has an id that depends on its mapping, so a view without mappings finds it by
        name.
        """
        if self.source is None or not names:
            return {}
        return self.source.find(names)

    def compute(self, names: list[str]) -> Iterator[tuple[list[str], Any]]:
        """Embed distinct names with the model, a batch at a time."""
        from aatm.gpu_memory import encode_with_oom_backoff
        from aatm.local_database_utils import (
            API_MODEL_CHUNK_SIZE,
            LOCAL_MODEL_CHUNK_SIZE,
            ensure_cpu_embeddings,
            gpu_memory_cleanup,
            rate_limiter,
        )

        if not names:
            return
        logger.info(f"Embedding {len(names):,} names with {self.spec.name}")
        model = self.spec.embedding_function_cls(
            model=self.spec.model_id, **self.model_kwargs
        )
        is_local = getattr(model, "is_local", False)
        encode = partial(encode_with_oom_backoff, model) if is_local else model
        size = LOCAL_MODEL_CHUNK_SIZE if is_local else API_MODEL_CHUNK_SIZE
        next_allowed = time.monotonic()
        for start in range(0, len(names), size):
            batch = names[start : start + size]
            if self.spec.rate_limit:
                next_allowed, _ = rate_limiter(
                    len(batch), self.spec.rate_limit, next_allowed
                )
            vectors = np.asarray(ensure_cpu_embeddings(encode(batch)), dtype=np.float32)
            yield batch, vectors
        del model, encode
        if is_local:
            gpu_memory_cleanup()


_WRITER_ENVIRONMENT = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
)
"""What the process that writes an index gets of the environment: no API keys."""


class _IndexWriter:
    """Writes a new ChromaDB database in a process of its own.

    ChromaDB saves memory it didn't clear in the files of the vector index. This
    process reads the whole vocabulary, so it must not write them: see
    `aatm._view_index_writer`.
    """

    def __init__(self, path: Path, name: str, metadata: dict[str, Any]):
        path.mkdir()
        script = Path(__file__).with_name("_view_index_writer.py")
        environment = {k: os.environ[k] for k in _WRITER_ENVIRONMENT if k in os.environ}
        # Import what this process would import, from any folder.
        environment["PYTHONPATH"] = os.pathsep.join(
            str(Path(p).resolve()) for p in sys.path if p
        )
        # A file, because a full pipe nobody reads would block the writer.
        self._errors = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            # -P: the folder of the script has modules named like others.
            [sys.executable, "-P", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._errors,
            env=environment,
            # ChromaDB reads settings from a .env file in the current folder.
            cwd=path,
        )
        self._send({"path": str(path.resolve()), "name": name, "metadata": metadata})

    def _send(self, message: Any) -> None:
        assert self._process.stdin is not None
        try:
            pickle.dump(message, self._process.stdin)
            self._process.stdin.flush()
        except OSError as e:  # The process ended.
            raise self._failure() from e

    def _failure(self) -> ViewError:
        self._process.wait()
        self._errors.seek(0)
        errors = self._errors.read().decode(errors="replace").strip()
        return ViewError(f"The index could not be written: {errors[-2000:]}")

    def add(self, **records: Any) -> None:
        """Add records, given as the arguments of ``Collection.add``."""
        self._send(records)

    def finish(self) -> None:
        """Wait until every record is written."""
        self._send(None)
        if self._process.wait() != 0:
            raise self._failure()

    def close(self) -> None:
        """Stop the process, if it didn't finish."""
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:  # Data the process never read.
                pass
        self._errors.close()


class _PgIndexWriter:
    """Writes a new table in PostgreSQL, which only ever gets the view's records."""

    def __init__(
        self, connection: PgVectorConnection, table: str, metadata: dict[str, Any]
    ):
        self.connection = connection
        self.table = table
        self.metadata = metadata
        self._store: Any = None

    def add(
        self, ids: list[str], embeddings: Any, documents: list[str], metadatas: Any
    ) -> None:
        if self._store is None:
            from aatm.pgvector_store import create_pg_table

            create_pg_table(
                self.connection.dsn, self.table, len(embeddings[0]), self.metadata
            )
            self._store = self.connection.open_store(self.table)
        self._store.write(ids, embeddings, documents, metadatas)

    def finish(self) -> None:
        """Build the search indexes."""
        from aatm.pgvector_store import create_pg_indexes

        create_pg_indexes(
            self.connection.dsn,
            self.table,
            m=self.connection.hnsw_m,
            ef_construction=self.connection.hnsw_ef_construction,
            maintenance_work_mem=self.connection.maintenance_work_mem,
            workers=self.connection.build_workers,
        )

    def close(self) -> None:
        if self._store is not None:
            self._store.close()


def _new_table_name(connection: PgVectorConnection, view: str) -> str:
    """A table name no view or other index has.

    It is new for every build, so a view is replaced when its folder is: until then,
    its manifest names the old table. Projects can also share a database.
    """
    return connection.table_name(f"view_{view}_{secrets.token_hex(4)}")


def _drop_table(table: Optional[str]) -> bool:
    """Delete a view's table, and return whether it is gone. Never raises."""
    if table is None:
        return True
    from aatm.pgvector_store import drop_pg_table
    from aatm.vector_db import PgVectorConnection

    try:
        drop_pg_table(PgVectorConnection.from_env().dsn, table)
    except Exception as e:
        logger.warning(f"Could not delete the table '{table}' of PostgreSQL: {e}")
        return False
    return True


class _ViewIndex:
    """Builds a view's index, which only gets the view's names."""

    def __init__(self, writer: _IndexWriter | _PgIndexWriter, embeddings: _Embeddings):
        self.embeddings = embeddings
        self.writer = writer
        self.by_origin: dict[str, int] = {}
        self._digests: dict[str, str] = {}

    def close(self) -> None:
        self.writer.close()

    def build(
        self, names: Iterable[tuple[ExpressionOrigin, pd.DataFrame]]
    ) -> dict[str, Any]:
        """Index the names, and return what the manifest says about them."""
        # The same record: the same name of the same concept, mapped the same way.
        left: list[dict[str, Any]] = []
        for origin, frame in names:
            self.by_origin[origin.value] = 0
            for records in self._batches(_records(origin, frame)):
                vectors = self.embeddings.copy(
                    {r["expression_id"]: r["expression"] for r in records}
                )
                for record in records:
                    if record["expression_id"] not in vectors:
                        left.append(record)
                self._write(
                    (r, vectors[r["expression_id"]])
                    for r in records
                    if r["expression_id"] in vectors
                )

        # The same name, of another record.
        found = self.embeddings.find({r["expression"] for r in left})
        for records in self._batches(r for r in left if r["expression"] in found):
            vectors = self.embeddings.copy(
                {found[r["expression"]]: r["expression"] for r in records}
            )
            self._write((r, vectors[found[r["expression"]]]) for r in records)
        reused = len(self._digests)

        # A new name.
        by_name: dict[str, list[dict[str, Any]]] = {}
        for record in left:
            if record["expression"] not in found:
                by_name.setdefault(record["expression"], []).append(record)
        for batch, embeddings in self.embeddings.compute(sorted(by_name)):
            vectors = dict(zip(batch, embeddings))
            for records in self._batches(r for name in batch for r in by_name[name]):
                self._write((r, vectors[r["expression"]]) for r in records)

        if not self._digests:
            raise ViewError("The view has no names to index")
        self.writer.finish()
        return {
            "collection": self.embeddings.spec.collection_name,
            "records": len(self._digests),
            "records_by_origin": self.by_origin,
            "records_sha256": hashlib.sha256(
                "".join(self._digests[i] for i in sorted(self._digests)).encode()
            ).hexdigest(),
            "embeddings_reused": reused,
            "embeddings_computed": len(self._digests) - reused,
        }

    def _batches(
        self, records: Iterable[dict[str, Any]]
    ) -> Iterator[list[dict[str, Any]]]:
        batch: list[dict[str, Any]] = []
        for record in records:
            batch.append(record)
            if len(batch) == _WRITE_BATCH:
                yield batch
                batch = []
        if batch:
            yield batch

    def _write(self, items: Iterable[tuple[dict[str, Any], Any]]) -> None:
        pairs = list(items)
        if not pairs:
            return
        self.writer.add(
            ids=[record["expression_id"] for record, _ in pairs],
            embeddings=np.asarray([vector for _, vector in pairs], dtype=np.float32),
            documents=[record["expression"] for record, _ in pairs],
            metadatas=[record for record, _ in pairs],
        )
        for record, _ in pairs:
            self.by_origin[record["expression_origin"]] += 1
            text = json.dumps(record, sort_keys=True, ensure_ascii=False)
            digest = hashlib.sha256(text.encode()).hexdigest()
            self._digests[record["expression_id"]] = digest


def _records(origin: ExpressionOrigin, frame: pd.DataFrame) -> Iterator[dict[str, Any]]:
    """The metadata of each distinct name, as ``aatm init`` records it."""
    frame = frame.drop_duplicates().dropna(
        subset=["expression", "expression_concept_id"]
    )
    frame = frame.astype(object).where(frame.notna(), None)
    seen: set[str] = set()
    for row in frame.to_dict("records"):
        values = {str(key): value for key, value in row.items()}
        record = ExpressionMetadata(**values, expression_origin=origin).to_dict()
        if record["expression_id"] not in seen:
            seen.add(record["expression_id"])
            yield record


# --- building and opening -----------------------------------------------------------


def _aatm_version() -> str:
    try:
        return version("aatm")
    except PackageNotFoundError:  # pragma: no cover - running from a source tree
        return "unknown"


def _read_manifest(path: Path) -> Optional[dict[str, Any]]:
    """The manifest of the view in a folder, or ``None`` if it isn't one."""
    try:
        return json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _view_table(manifest: Mapping[str, Any]) -> Optional[str]:
    """The PostgreSQL table of a view's index, or ``None`` if it is local."""
    return (manifest.get("pgvector") or {}).get("table")


def _file_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        hashes[path.relative_to(directory).as_posix()] = digest
    return hashes


def _default_model() -> str:
    from aatm.built_stores import NoVectorDatabaseError, default_retriever_name
    from aatm.vector_db import resolve_vector_db_mode

    try:
        return default_retriever_name("local")
    except NoVectorDatabaseError:
        if resolve_vector_db_mode(None) != PGVECTOR:
            raise
        return default_retriever_name(PGVECTOR)


def _model_spec(name: Optional[str]) -> Any:
    from aatm.built_stores import VectorDatabaseNotBuiltError
    from aatm.registries.retrievers import CHROMADB_RETRIEVER_MODEL_REGISTRY

    if name is None:
        try:
            name = _default_model()
        except VectorDatabaseNotBuiltError as e:
            raise ViewError(
                "Choose the view's embedding model, with embedding_model in the YAML "
                f"file or --embedding-model. {e}"
            ) from e
    if name not in CHROMADB_RETRIEVER_MODEL_REGISTRY:
        available = ", ".join(sorted(CHROMADB_RETRIEVER_MODEL_REGISTRY))
        raise ViewError(f"Unknown embedding model '{name}'. Available: {available}")
    return CHROMADB_RETRIEVER_MODEL_REGISTRY[name]


def build_view(
    config: ViewConfig | str | Path,
    *,
    overwrite: bool = False,
    embedding_model: Optional[str] = None,
    vector_db: Optional[ViewVectorDb] = None,
    vocabulary: str | Path = DEFAULT_VOCABULARY_DB,
    reuse_from: str | Path | None = None,
    views_dir: str | Path = VIEWS_DIR,
) -> Path:
    """Build a vocabulary view. Never asks a question.

    The view is built in a temporary folder next to its own and moved into place when
    it is complete: a build that fails leaves nothing behind, and keeps the view it was
    to replace.

    Args:
        config: The view's settings, or the path of its YAML file.
        overwrite: Replace the view if it exists.
        embedding_model: Overrides the ``embedding_model`` of the settings.
        vector_db: Overrides the ``vector_db`` of the settings.
        vocabulary: The vocabulary database to copy from. It is opened read-only.
        reuse_from: An index to copy embeddings from, of the same embedding model:
            the folder of a local index built by ``aatm init``, the folder of another
            view, or ``"pgvector"`` for the index ``aatm init`` built in PostgreSQL.
            Defaults to the model's local index, else to the one in PostgreSQL if
            ``AATM_VECTOR_DB`` is ``pgvector``. Names it doesn't have are embedded.
        views_dir: The folder of the views.

    Returns:
        The view's folder.

    Raises:
        ViewError: If the view exists and `overwrite` is not set, or it can't be built
            from these settings.
        VectorDatabaseConfigError: If PostgreSQL is needed and can't be used.
    """
    if not isinstance(config, ViewConfig):
        config = ViewConfig.from_yaml(config)
    if vector_db is not None:
        if vector_db not in get_args(ViewVectorDb):
            raise ViewError(
                f"vector_db can be {' or '.join(get_args(ViewVectorDb))}, "
                f"not {vector_db!r}"
            )
        config = config.model_copy(update={"vector_db": vector_db})
    root = Path(views_dir)
    final = root / config.name
    if final.exists():
        if not overwrite:
            raise ViewError(
                f"The view '{config.name}' exists in {final}. Use --overwrite "
                "(overwrite=True) to replace it"
            )
        if not (final / MANIFEST_FILE).exists():
            raise ViewError(f"{final} is not a view, so it is not overwritten")
    vocabulary = Path(vocabulary)
    if not vocabulary.exists():
        raise ViewError(f"No vocabulary database at {vocabulary}. Run `aatm init`")
    spec = _model_spec(embedding_model or config.embedding_model)

    connection, table = None, None
    if config.vector_db == PGVECTOR:
        from aatm.vector_db import PgVectorConnection

        connection = PgVectorConnection.from_env()
        connection.client().close()  # Fail now rather than after the database.
        table = _new_table_name(connection, config.name)
    old_table = _view_table(_read_manifest(final) or {})

    root.mkdir(parents=True, exist_ok=True)
    # A view's name has no leading dot, so this is never taken for one.
    work = Path(tempfile.mkdtemp(prefix=f".{config.name}-", dir=root))
    try:
        building = work / "view"
        building.mkdir()
        contents = _build_contents(
            config, spec, vocabulary, reuse_from or None, building, connection, table
        )
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "name": config.name,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "aatm_version": _aatm_version(),
            # Without the files of excluded concepts and names, or a hash of them,
            # which would confirm a guess of a short list: only how many there are.
            "settings": config.model_dump(
                exclude={"name", "exclude_concepts", "exclude_names", "embedding_model"}
            ),
            **contents,
            "files": _file_hashes(building),
        }
        (building / MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _move_into_place(building, final, work / "replaced")
    except BaseException:
        _drop_table(table)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    _drop_table(old_table)
    return final


def _move_into_place(building: Path, final: Path, replaced: Path) -> None:
    """Move a complete view to its folder, and the one it replaces out of the way."""
    if final.exists():
        try:
            final.rename(replaced)
        except OSError as e:  # Windows doesn't move open files.
            raise ViewError(
                f"Can't replace {final}: close the programs that use the view ({e})"
            ) from e
    try:
        building.rename(final)
    except OSError:
        if replaced.exists():
            replaced.rename(final)
        raise


def _build_contents(
    config: ViewConfig,
    spec: Any,
    vocabulary: Path,
    reuse_from: str | Path | None,
    building: Path,
    connection: Optional[PgVectorConnection],
    table: Optional[str],
) -> dict[str, Any]:
    """Build the database and the index, and return their part of the manifest."""
    with closing(
        _ViewDatabase(config, vocabulary, building / DATABASE_FILE)
    ) as database:
        logger.info(f"Building the database of the view '{config.name}'")
        contents = database.build()
        excluded = contents["excluded"]
        if unknown := excluded["concept_ids_given"] - excluded["concepts_removed"]:
            logger.warning(
                f"{unknown:,} of the {excluded['concept_ids_given']:,} excluded concept "
                "ids are not valid concepts of the view's vocabularies"
            )
        logger.info(f"Building the index of the view '{config.name}'")
        with closing(_Embeddings.open(spec, reuse_from)) as embeddings:
            contents["embedding"] = {
                "model": spec.name,
                "model_id": spec.model_id,
                **embeddings.index_metadata,
            }
            writer: _IndexWriter | _PgIndexWriter
            if connection is not None and table is not None:
                contents["pgvector"] = {
                    "table": table,
                    "location": connection.location(),
                }
                writer = _PgIndexWriter(connection, table, embeddings.index_metadata)
            else:
                writer = _IndexWriter(
                    building / INDEX_DIR,
                    spec.collection_name,
                    embeddings.index_metadata,
                )
            with closing(_ViewIndex(writer, embeddings)) as index:
                contents["index"] = index.build(database.names())
    return contents


@dataclass(frozen=True)
class VocabularyView:
    """An open vocabulary view, see `load_view`.

    Attributes:
        name: The view's name.
        path: Its folder.
        retriever: A retriever over its index.
        vocabulary: Searches in its database.
        manifest: What it holds and how it was built (``manifest.json``).
    """

    name: str
    path: Path
    retriever: Any
    vocabulary: VocabularySearch
    manifest: dict[str, Any]


def load_view(
    name: str, views_dir: str | Path = VIEWS_DIR, **retriever_kwargs: Any
) -> VocabularyView:
    """Open a vocabulary view built by `build_view` or ``aatm view build``.

    Views are only opened by name: they are never the default retriever.

    Args:
        name: The view's name.
        views_dir: The folder of the views.
        **retriever_kwargs: Passed on to the retriever, e.g. ``top_k``.

    Raises:
        ViewError: If there is no such view, or its PostgreSQL table is missing.
        VectorDatabaseConfigError: If its index is in PostgreSQL, which can't be used.
    """
    from aatm.registries.retrievers import load_retriever

    path, manifest = _open_folder(name, views_dir)
    if table := _view_table(manifest):
        retriever = _pg_retriever(name, manifest, table, retriever_kwargs)
    else:
        retriever = load_retriever(
            manifest["embedding"]["model"],
            vector_db="local",
            local_path=str((path / INDEX_DIR).resolve()),
            **retriever_kwargs,
        )
    return VocabularyView(
        name=name,
        path=path,
        retriever=retriever,
        vocabulary=VocabularySearch(path / DATABASE_FILE),
        manifest=manifest,
    )


def _pg_retriever(
    name: str, manifest: Mapping[str, Any], table: str, kwargs: dict[str, Any]
) -> Any:
    from aatm.pgvector_store import pg_table_exists
    from aatm.registries.retrievers import load_pgvector_table
    from aatm.vector_db import PgVectorConnection

    connection = PgVectorConnection.from_env()
    if not pg_table_exists(connection.dsn, table):
        raise ViewError(
            f"The index of the view '{name}' is not in PostgreSQL "
            f"({connection.location()}): there is no table '{table}'. It was built in "
            f"{manifest['pgvector']['location']}. Set AATM_PG_DSN to that database, or "
            "build the view again"
        )
    return load_pgvector_table(
        manifest["embedding"]["model"], connection, table, **kwargs
    )


def delete_view(name: str, views_dir: str | Path = VIEWS_DIR) -> None:
    """Delete a vocabulary view: its folder, and its PostgreSQL table if it has one.

    Args:
        name: The view's name.
        views_dir: The folder of the views.

    Raises:
        ViewError: If there is no such view, or it can't be deleted. It is then kept.
    """
    path, manifest = _open_folder(name, views_dir)
    trash = path.with_name(f".{name}-{secrets.token_hex(4)}")
    try:
        # All or nothing: Windows doesn't move open files.
        path.rename(trash)
    except OSError as e:
        raise ViewError(
            f"Can't delete {path}: close the programs that use the view ({e})"
        ) from e
    table = _view_table(manifest)
    if not _drop_table(table):
        # The manifest is the only record of the table.
        trash.rename(path)
        raise ViewError(
            f"The view '{name}' was not deleted: its table '{table}' could not be "
            f"deleted from PostgreSQL ({manifest['pgvector']['location']})"
        )
    shutil.rmtree(trash, ignore_errors=True)


def _open_folder(name: str, views_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    """The folder and the manifest of a view."""
    root = Path(views_dir)
    path = root / _check_view_name(name)
    manifest = _read_manifest(path)
    if manifest is None:
        built = sorted(p.parent.name for p in root.glob(f"[!.]*/{MANIFEST_FILE}"))
        raise ViewError(
            f"There is no view '{name}' in {root}. "
            + (f"Built views: {', '.join(built)}. " if built else "")
            + "Build one with `aatm view build <yaml>`"
        )
    return path, manifest
