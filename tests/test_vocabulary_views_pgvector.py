"""Vocabulary views and PostgreSQL: embeddings copied from it, and indexes kept in it.

Most tests need a PostgreSQL server with pgvector, given by ``AATM_TEST_PG_DSN`` as for
``test_pgvector_integration.py``, and are skipped without one. They only use tables with
a random prefix, deleted afterwards.
"""
# ruff: noqa: F811 - the imported fixtures are used as test arguments

import json
import shutil
import uuid

import pytest
from typer.testing import CliRunner

from aatm import vocabulary_views
from aatm.concept_search import ConceptSearchTools
from aatm.local_database_utils import build_local_vector_database
from aatm.vector_db import VectorDatabaseConfigError
from aatm.vocabulary_views import ViewError, build_view, delete_view, load_view
from test_pgvector_integration import DSN
from test_vocabulary_views import (  # noqa: F401 - fixtures
    ICD_ONLY,
    MODEL,
    SOURCE_NAMES,
    WING,
    FakeModel,
    config,
    default_index,
    excluding,
    initialised,
    names_of,
    project,
)

needs_server = pytest.mark.skipif(not DSN, reason="AATM_TEST_PG_DSN is not set")

# Nothing listens on port 1.
UNREACHABLE = "postgresql://nobody@127.0.0.1:1/none?connect_timeout=2"


@pytest.fixture
def connection(project, monkeypatch):
    """The settings of a server, whose tables are deleted after the test."""
    from aatm.pgvector_store import drop_pg_table
    from aatm.vector_db import PgVectorConnection

    prefix = f"aatm_test_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("AATM_PG_DSN", DSN)
    monkeypatch.setenv("AATM_PG_TABLE_PREFIX", prefix)
    connection = PgVectorConnection.from_env()
    yield connection
    for table in tables_of(connection):
        drop_pg_table(DSN, table)


@pytest.fixture
def pg_index(project, connection, monkeypatch):
    """`aatm init` built the index in PostgreSQL only."""
    monkeypatch.setenv("AATM_VECTOR_DB", "pgvector")
    shutil.rmtree(default_index(project))
    (project / ".aatm/config.yaml").unlink(missing_ok=True)
    build_local_vector_database(MODEL, vector_db="pgvector")
    FakeModel.embedded.clear()
    return connection


def tables_of(connection) -> set[str]:
    with connection.client() as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE tablename LIKE %s",
            (connection.table_prefix.replace("_", r"\_") + "%",),
        ).fetchall()
    return {table for (table,) in rows}


def manifest_of(view) -> dict:
    return json.loads((view / "manifest.json").read_text(encoding="utf-8"))


def rows_of(connection, view) -> dict[str, tuple[str, dict, list]]:
    """The rows of a view's table: ``id -> (document, metadata, embedding)``."""
    store = connection.open_store(manifest_of(view)["pgvector"]["table"])
    rows = store._conn().execute(
        f"SELECT id, document, metadata, embedding FROM {store.table}"
    )
    found = {i: (doc, meta, vec.to_numpy().tolist()) for i, doc, meta, vec in rows}
    store.close()
    return found


def stored_bytes(connection, table) -> bytes:
    """The files of a table, of its indexes and of its large values."""
    content = b""
    with connection.client() as conn:
        conn.execute("CHECKPOINT")
        relations = conn.execute(
            "WITH t AS (SELECT oid, reltoastrelid FROM pg_class WHERE relname = %s) "
            "SELECT pg_relation_filepath(oid) FROM t "
            "UNION ALL SELECT pg_relation_filepath(indexrelid) FROM pg_index, t "
            "WHERE indrelid = t.oid "
            "UNION ALL SELECT pg_relation_filepath(reltoastrelid) FROM t "
            "WHERE reltoastrelid != 0",
            (table,),
        ).fetchall()
        assert len(relations) >= 4  # The table and its key, HNSW and GIN indexes.
        for (path,) in relations:
            content += conn.execute(
                "SELECT pg_read_binary_file(%s)", (path,)
            ).fetchone()[0]
    return content.lower()


# --- copying embeddings from PostgreSQL ----------------------------------------------


@needs_server
@pytest.mark.parametrize("settings", [{}, {**ICD_ONLY, "names": ["source_concept"]}])
def test_embeddings_are_copied_from_postgresql(project, pg_index, settings):
    before = tables_of(pg_index)
    view = build_view(config(**settings))
    assert FakeModel.embedded == []
    manifest = manifest_of(view)
    assert manifest["index"]["embeddings_computed"] == 0
    assert "pgvector" not in manifest  # The view itself is local.
    assert tables_of(pg_index) == before
    found = load_view("benchmark").retriever.retrieve(
        ["zorblax"], where={"expression_vocabulary_id": {"$ne": ""}}, top_k=1
    )
    assert found.results[0][0].expression in names_of(view)


@needs_server
def test_the_source_in_postgresql_can_be_named(project, connection, monkeypatch):
    with pytest.raises(ViewError, match="Can't reuse.*PostgreSQL.*no such table"):
        build_view(config(), reuse_from="pgvector")
    build_local_vector_database(MODEL, vector_db="pgvector")
    FakeModel.embedded.clear()
    shutil.rmtree(default_index(project))
    # AATM_VECTOR_DB is not set, so only the argument leads there.
    build_view(config(embedding_model=MODEL), reuse_from="pgvector")
    assert FakeModel.embedded == []


@needs_server
def test_without_the_model_in_postgresql_names_are_embedded(
    project, connection, monkeypatch, caplog
):
    monkeypatch.setenv("AATM_VECTOR_DB", "pgvector")
    shutil.rmtree(default_index(project))
    view = build_view(config(embedding_model=MODEL))
    assert "no such table" in caplog.text
    assert sorted(FakeModel.embedded) == sorted(names_of(view))


def test_an_unreachable_server_stops_the_build(project, monkeypatch):
    """Embedding every name again could cost money."""
    pytest.importorskip("psycopg")
    monkeypatch.setenv("AATM_VECTOR_DB", "pgvector")
    monkeypatch.setenv("AATM_PG_DSN", UNREACHABLE)
    # It isn't needed, so it isn't reached, when there is a local index.
    build_view(config("local"))
    shutil.rmtree(default_index(project))
    for settings in ({}, {"vector_db": "pgvector"}):
        with pytest.raises(VectorDatabaseConfigError):
            build_view(config(embedding_model=MODEL, **settings))
    assert FakeModel.embedded == []
    assert [p.name for p in (project / ".aatm/views").iterdir()] == ["local"]


# --- an index in PostgreSQL ------------------------------------------------------------


@needs_server
@pytest.mark.parametrize(
    "settings",
    [
        {},
        ICD_ONLY,
        {
            "source_vocabularies": ["ICD10CM"],
            "names": ["standard_concept", "source_concept"],
            "relationships": ["Maps to"],
        },
    ],
)
def test_a_view_in_postgresql_is_the_same_as_a_local_one(
    project, connection, settings, tmp_path
):
    settings = {**settings, **excluding(tmp_path, [WING], ["Quibbles"])}
    local = build_view(config("local", **settings))
    remote = build_view(config("remote", vector_db="pgvector", **settings))
    first, second = manifest_of(local), manifest_of(remote)
    for part in ("index", "database", "excluded", "embedding"):
        assert first[part] == second[part]
    assert first["files"]["omop.db"] == second["files"]["omop.db"]
    assert second["settings"]["vector_db"] == "pgvector"
    assert sorted(p.name for p in remote.iterdir()) == ["manifest.json", "omop.db"]
    assert {doc for doc, _, _ in rows_of(connection, remote).values()} == names_of(
        local
    )

    def search(name):
        view = load_view(name)
        vocabularies = second["settings"]["source_vocabularies"] or ["SNOMED"]
        return ConceptSearchTools(view.retriever, view.vocabulary).semantic_search(
            "zorblax disorder", vocabularies=vocabularies, standard=False
        )

    assert {c.concept_id for c in search("remote")} == {
        c.concept_id for c in search("local")
    }
    assert search("remote")


@needs_server
def test_excluded_names_are_not_in_the_files_of_the_table(
    project, connection, tmp_path
):
    with connection.client() as conn:
        if conn.execute("SHOW is_superuser").fetchone()[0] != "on":
            pytest.skip("only a superuser can read the server's files")
    # The whole index is in the same database.
    build_local_vector_database(MODEL, vector_db="pgvector")
    view = build_view(
        config(vector_db="pgvector", **excluding(tmp_path, [WING], ["Quibbles"]))
    )
    content = stored_bytes(connection, manifest_of(view)["pgvector"]["table"])
    assert b"zorblaxosis" in content  # Names can be read in them.
    for text in (WING, "wing zorblaxosis", "quibbles", "ICD10CM", *SOURCE_NAMES):
        assert text.lower().encode() not in content, text
    with connection.client() as conn:
        (about,) = conn.execute(
            "SELECT metadata::text FROM aatm_index_metadata WHERE name = %s",
            (manifest_of(view)["pgvector"]["table"],),
        ).fetchone()
    assert WING not in about and "quibbles" not in about.lower()


@needs_server
def test_replacing_a_view_replaces_its_table(project, connection, monkeypatch):
    view = build_view(config(vector_db="pgvector"))
    first = tables_of(connection)
    assert first == {manifest_of(view)["pgvector"]["table"]}

    # A build that fails at its last step keeps the old view, and leaves no table.
    def fails(*args):
        raise OSError("no")

    with monkeypatch.context() as patch:
        patch.setattr(vocabulary_views, "_move_into_place", fails)
        with pytest.raises(OSError):
            build_view(config(vector_db="pgvector", **ICD_ONLY), overwrite=True)
    assert tables_of(connection) == first
    assert load_view("benchmark").retriever is not None

    build_view(config(vector_db="pgvector", **ICD_ONLY), overwrite=True)
    second = tables_of(connection)
    assert second == {manifest_of(view)["pgvector"]["table"]} and second != first

    # The option overrides the settings, and a local view needs no table.
    build_view(config(vector_db="pgvector"), overwrite=True, vector_db="local")
    assert tables_of(connection) == set()
    assert (view / "index").exists()


@needs_server
def test_a_view_in_postgresql_is_never_the_default_retriever(project, connection):
    from aatm.built_stores import built_vector_databases

    before = (project / ".aatm/config.yaml").read_bytes()
    build_view(config(vector_db="pgvector"))
    assert built_vector_databases("pgvector") == []
    assert (project / ".aatm/config.yaml").read_bytes() == before


@needs_server
def test_embeddings_are_copied_from_a_view_in_postgresql(project, connection):
    first = build_view(config("first", vector_db="pgvector"))
    shutil.rmtree(default_index(project))
    second = build_view(config("second", embedding_model=MODEL), reuse_from=first)
    assert FakeModel.embedded == []
    assert (
        manifest_of(first)["index"]["records_sha256"]
        == (manifest_of(second)["index"]["records_sha256"])
    )
    with pytest.raises(ViewError, match="its model is text-embedding-3-small"):
        build_view(
            config("third"), embedding_model="text-embedding-3-large", reuse_from=first
        )


@needs_server
def test_a_view_whose_table_is_gone(project, connection):
    from aatm.pgvector_store import drop_pg_table

    view = build_view(config(vector_db="pgvector"))
    drop_pg_table(DSN, manifest_of(view)["pgvector"]["table"])
    with pytest.raises(ViewError, match="there is no table.*AATM_PG_DSN"):
        load_view("benchmark")
    delete_view("benchmark")
    assert not view.exists()


@needs_server
def test_the_commands(project, connection, monkeypatch):
    from aatm.main import app

    (project / "view.yaml").write_text(
        "name: benchmark\nstandard_vocabularies: [SNOMED]\nnames: [standard_concept]\n"
    )
    run = CliRunner().invoke
    result = run(app, ["view", "build", "view.yaml", "--vector-db", "pgvector"])
    assert result.exit_code == 0, result.output
    assert len(tables_of(connection)) == 1

    # A table that can't be deleted keeps the view, which names it.
    with monkeypatch.context() as patch:
        patch.setenv("AATM_PG_DSN", UNREACHABLE)
        result = run(app, ["view", "delete", "benchmark", "--yes"])
    assert result.exit_code == 1 and "was not deleted" in result.output
    load_view("benchmark").retriever.store.close()

    assert run(app, ["view", "delete", "benchmark"], input="n\n").exit_code == 1
    assert len(tables_of(connection)) == 1
    result = run(app, ["view", "delete", "benchmark"], input="y\n")
    assert result.exit_code == 0, result.output
    assert tables_of(connection) == set()
    assert list((project / ".aatm/views").iterdir()) == []


# --- without a server ------------------------------------------------------------------


def test_deleting_a_local_view(project):
    view = build_view(config())
    build_view(config("other"))
    delete_view("benchmark")
    assert not view.exists()
    assert [p.name for p in (project / ".aatm/views").iterdir()] == ["other"]
    with pytest.raises(ViewError, match="There is no view 'benchmark'"):
        delete_view("benchmark")


def test_a_view_is_local_whatever_the_default_database(project, monkeypatch):
    monkeypatch.setenv("AATM_VECTOR_DB", "pgvector")
    view = build_view(config())
    assert (view / "index").exists() and "pgvector" not in manifest_of(view)
    assert load_view("benchmark").retriever is not None


def test_embeddings_are_copied_from_the_folder_of_a_view(project):
    first = build_view(config("first"))
    shutil.rmtree(default_index(project))
    build_view(config("second"), embedding_model=MODEL, reuse_from=str(first))
    assert FakeModel.embedded == []


def test_other_vector_databases_are_refused(project):
    with pytest.raises(ViewError, match="local or pgvector, not 'pinecone'"):
        build_view(config(), vector_db="pinecone")
    with pytest.raises(ValueError, match="vector_db"):
        config(vector_db="pinecone")
