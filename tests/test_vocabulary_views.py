"""Vocabulary views: what their files hold, and what they must not."""

import dataclasses
import gc
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import questionary
from chromadb import EmbeddingFunction
from typer.testing import CliRunner

from aatm import built_stores, vocabulary_views
from aatm.concept_search import ConceptSearchTools
from aatm.embedding_functions import Prompts
from aatm.local_database_utils import (
    build_local_sqlite_vocab_database,
    build_local_vector_database,
    build_mapping_datasets,
    release_chromadb_clients,
)
from aatm.registries import retrievers as registry
from aatm.vector_db import ChromaConnection
from aatm.vocabulary_views import (
    ViewConfig,
    ViewError,
    build_view,
    load_view,
    normalize_name,
)

MODEL = "text-embedding-3-small"

# --- a fictional vocabulary ----------------------------------------------------------

DISORDER, WING, LEFT_WING, FEVER = "910000001", "910000002", "910000003", "910000004"
DRUG = "930000001"
ICD, ICD_WING, ICD_ALONE = "920000001", "920000002", "920000003"
ENGLISH = "940000001"

CONCEPTS = [
    # id, name, domain, vocabulary, standard, code, invalid
    (DISORDER, "Zorblax disorder", "Condition", "SNOMED", "S", "S1", ""),
    (WING, "Zorblax disorder of wing", "Condition", "SNOMED", "S", "S2", ""),
    (LEFT_WING, "Zorblax disorder of left wing", "Condition", "SNOMED", "S", "S3", ""),
    (FEVER, "Quibble fever", "Condition", "SNOMED", "S", "S4", ""),
    ("910000005", "Retired zorblax", "Condition", "SNOMED", "S", "S5", "D"),
    ("910000006", "Zorblax grouping", "Condition", "SNOMED", "", "S6", ""),
    (ENGLISH, "Plain speech", "Observation", "SNOMED", "S", "S7", ""),
    (DRUG, "Quibblamine 5 MG", "Drug", "RxNorm", "S", "R1", ""),
    (ICD, "Zorblax, unspecified", "Condition", "ICD10CM", "", "Z01", ""),
    (ICD_WING, "Zorblax of the wing NOS", "Condition", "ICD10CM", "", "Z01.1", ""),
    (ICD_ALONE, "Unmappable wobble", "Condition", "ICD10CM", "", "Z09", ""),
]
SYNONYMS = [
    (DISORDER, "Zorblaxosis"),
    (WING, "Wing zorblaxosis"),
    (LEFT_WING, "Port-side  ZORBLAX\u00a0syndrome"),
    (FEVER, "Quibbles"),
    (ICD, "Billing zorblaxia"),
    (ICD_ALONE, "Wobble of unknown cause"),
]
MAPPED = [(ICD, DISORDER), (ICD_WING, WING)]
IS_A = [(WING, DISORDER), (LEFT_WING, WING), (ICD_WING, ICD)]
RELATIONSHIPS = [
    *((a, b, "Maps to") for a, b in MAPPED),
    *((b, a, "Mapped from") for a, b in MAPPED),
    *((i, i, "Maps to") for i in (DISORDER, WING, LEFT_WING, FEVER)),
    *((a, b, "Is a") for a, b in IS_A),
    *((b, a, "Subsumes") for a, b in IS_A),
]
ANCESTORS = [
    (DISORDER, WING, 1),
    (WING, LEFT_WING, 1),
    (DISORDER, LEFT_WING, 2),
    *((i, i, 0) for i in (DISORDER, WING, LEFT_WING, FEVER)),
]
SOURCE_NAMES = {c[1] for c in CONCEPTS if c[3] == "ICD10CM"} | {
    name for i, name in SYNONYMS if i.startswith("92")
}


def write_vocabulary(folder: Path) -> None:
    def write(table, header, rows, sep="\t"):
        lines = [header, *rows]
        (folder / f"{table}.csv").write_text(
            "".join(sep.join(map(str, line)) + "\n" for line in lines), encoding="utf-8"
        )

    folder.mkdir()
    write(
        "CONCEPT",
        "concept_id concept_name domain_id vocabulary_id concept_class_id "
        "standard_concept concept_code valid_start_date valid_end_date "
        "invalid_reason".split(),
        [
            (i, name, domain, vocab, "Class", std, code, "19700101", "20991231", bad)
            for i, name, domain, vocab, std, code, bad in CONCEPTS
        ],
    )
    write(
        "CONCEPT_SYNONYM",
        ("concept_id", "concept_synonym_name", "language_concept_id"),
        [(i, name, ENGLISH) for i, name in SYNONYMS],
    )
    write(
        "CONCEPT_RELATIONSHIP",
        "concept_id_1 concept_id_2 relationship_id valid_start_date valid_end_date "
        "invalid_reason".split(),
        [(a, b, r, "19700101", "20991231", "") for a, b, r in RELATIONSHIPS]
        + [(FEVER, DISORDER, "Is a", "19700101", "20200101", "D")],
    )
    write(
        "CONCEPT_ANCESTOR",
        "ancestor_concept_id descendant_concept_id min_levels_of_separation "
        "max_levels_of_separation".split(),
        [(a, d, n, n) for a, d, n in ANCESTORS],
    )
    write(
        "VOCABULARY",
        "vocabulary_id vocabulary_name vocabulary_reference vocabulary_version "
        "vocabulary_concept_id".split(),
        [
            ("SNOMED", "Fictional SNOMED", "ref", "SNOMED v1", "950000001"),
            ("RxNorm", "Fictional RxNorm", "ref", "RxNorm v1", "950000002"),
            ("ICD10CM", "Fictional ICD", "ref", "ICD v1", "950000003"),
        ],
    )
    write(
        "RELATIONSHIP",
        ("relationship_id", "relationship_name", "relationship_concept_id"),
        [(r, r, "96000000") for r in ("Maps to", "Mapped from", "Is a", "Subsumes")],
    )
    # Tables that point at other concepts, which no view may carry over.
    write("DRUG_STRENGTH", ("drug_concept_id", "ingredient"), [(DRUG, LEFT_WING)])
    write(
        "SOURCE_TO_CONCEPT_MAP",
        ("source_code", "target_concept_id"),
        [("local zorblax", LEFT_WING)],
        sep=",",
    )


# --- a fake embedding model --------------------------------------------------------


def vector(text: str) -> np.ndarray:
    """Word counts, so texts that share words are close."""
    v = np.zeros(64, dtype=np.float32)
    for word in text.casefold().replace(",", " ").split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
    return v / max(np.linalg.norm(v), 1e-6)


class FakeModel(EmbeddingFunction):
    """Counts what it embeds."""

    is_local = False
    embedded: list[str] = []

    def __init__(self, model="fake", **kwargs):
        type(self).embedded = type(self).embedded

    def __call__(self, input):
        FakeModel.embedded.extend(input)
        return [vector(text) for text in input]

    def embed_query(self, input):
        return [vector(text) for text in input]


@pytest.fixture(scope="module")
def initialised(tmp_path_factory):
    """A project folder as ``aatm init`` leaves it, built by the functions it calls."""
    project = tmp_path_factory.mktemp("project")
    with pytest.MonkeyPatch.context() as patch:
        # This runs before conftest clears a developer's settings: a build here must
        # never reach their PostgreSQL or cloud index.
        for name in list(os.environ):
            if name.startswith(("AATM_", "CHROMA_", "PINECONE_")):
                patch.delenv(name)
        patch.chdir(project)
        patch.setattr(built_stores, "CONFIG_PATH", project / ".aatm" / "config.yaml")
        spec = registry.CHROMADB_RETRIEVER_MODEL_REGISTRY[MODEL]
        patch.setitem(
            registry.CHROMADB_RETRIEVER_MODEL_REGISTRY,
            MODEL,
            dataclasses.replace(spec, embedding_function_cls=FakeModel),
        )
        write_vocabulary(project / "vocabularies")
        (project / ".aatm").mkdir()
        build_local_sqlite_vocab_database(project / "vocabularies")
        build_mapping_datasets(["SNOMED", "RxNorm"])
        build_local_vector_database(MODEL, vector_db="local")
        release_chromadb_clients()
    return project


@pytest.fixture
def project(initialised, tmp_path, monkeypatch):
    """A copy of `initialised` as the current folder, where asking anything fails."""
    folder = tmp_path / "project"
    shutil.copytree(initialised, folder)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(built_stores, "CONFIG_PATH", folder / ".aatm/config.yaml")
    spec = registry.CHROMADB_RETRIEVER_MODEL_REGISTRY[MODEL]
    monkeypatch.setitem(
        registry.CHROMADB_RETRIEVER_MODEL_REGISTRY,
        MODEL,
        dataclasses.replace(spec, embedding_function_cls=FakeModel),
    )

    def asked(*args, **kwargs):
        raise AssertionError("a view build asked a question")

    for name in ("select", "confirm", "text", "checkbox"):
        monkeypatch.setattr(questionary, name, asked)
    monkeypatch.setattr("builtins.input", asked)
    FakeModel.embedded.clear()
    yield folder
    release_chromadb_clients()


def config(name="benchmark", **settings) -> ViewConfig:
    return ViewConfig(
        **{
            "name": name,
            "standard_vocabularies": ["SNOMED"],
            "names": ["standard_concept", "standard_concept_synonym"],
            "relationships": ["Is a", "Subsumes"],
            **settings,
        }
    )


ICD_ONLY = {
    "standard_vocabularies": [],
    "source_vocabularies": ["ICD10CM"],
    "names": ["source_concept", "source_concept_synonym"],
}


def records(view: Path) -> dict[str, dict]:
    """The records of a view's index: ``id -> metadata``."""
    client = ChromaConnection.local(str((view / "index").resolve())).client()
    page = client.get_collection("expressions").get(include=["metadatas", "documents"])
    for document, metadata in zip(page["documents"], page["metadatas"]):
        assert document == metadata["expression"]
    client.close()
    return dict(zip(page["ids"], page["metadatas"]))


def names_of(view: Path) -> set[str]:
    return {r["expression"] for r in records(view).values()}


def tables(view: Path) -> dict[str, list[tuple]]:
    with closing(sqlite3.connect(view / "omop.db")) as con:
        found = [
            name
            for (name,) in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        return {t: con.execute(f"SELECT * FROM {t}").fetchall() for t in found}


def ids_in_database(view: Path) -> set[str]:
    return {row[0] for row in tables(view)["concept"]}


def assert_absent(view: Path, *texts: str) -> None:
    """None of the texts is in the bytes of any file of the view, whatever its case."""
    paths = [p for p in view.rglob("*") if p.is_file()]
    assert {p.name for p in paths} >= {"omop.db", "chroma.sqlite3", "manifest.json"}
    for path in paths:
        content = path.read_bytes().lower()
        for text in texts:
            for encoding in ("utf-8", "utf-16-le"):
                assert text.lower().encode(encoding) not in content, (text, path)


# --- what is in a view ------------------------------------------------------------


KINDS = {
    "standard_concept": {
        "Zorblax disorder",
        "Zorblax disorder of wing",
        "Zorblax disorder of left wing",
        "Quibble fever",
        "Plain speech",
    },
    "standard_concept_synonym": {
        "Zorblaxosis",
        "Wing zorblaxosis",
        "Port-side  ZORBLAX\u00a0syndrome",
        "Quibbles",
    },
    "source_concept": {
        "Zorblax, unspecified",
        "Zorblax of the wing NOS",
        "Unmappable wobble",
    },
    "source_concept_synonym": {"Billing zorblaxia", "Wobble of unknown cause"},
}


@pytest.mark.parametrize("relationships", [[], ["Maps to"]])
@pytest.mark.parametrize(
    "kinds",
    [[k] for k in KINDS] + [list(KINDS), ["standard_concept", "source_concept"]],
)
def test_the_index_has_exactly_the_kinds_of_names_chosen(project, kinds, relationships):
    view = build_view(
        config(
            source_vocabularies=["ICD10CM"], names=kinds, relationships=relationships
        )
    )
    assert names_of(view) == set().union(*(KINDS[k] for k in kinds))
    # Every concept of the index is in the database.
    found = records(view).values()
    ids = {r["expression_concept_id"] for r in found}
    ids |= {r["std_concept_id"] for r in found if "std_concept_id" in r}
    assert ids <= ids_in_database(view)


def test_with_maps_to_source_names_keep_their_standard_concept(project):
    view = build_view(
        config(
            source_vocabularies=["ICD10CM"],
            names=["source_concept", "source_concept_synonym"],
            relationships=["Maps to"],
        )
    )
    by_name = {r["expression"]: r for r in records(view).values()}
    mapped = by_name["Zorblax, unspecified"]
    assert mapped["std_concept_id"] == DISORDER
    assert mapped["std_concept_name"] == "Zorblax disorder"
    assert mapped["expression_origin"] == "mapped_non_standard_concept"
    assert by_name["Billing zorblaxia"]["std_concept_id"] == DISORDER
    assert "std_concept_id" not in by_name["Unmappable wobble"]
    # As in the default index: the same records.
    default = records_of_default(project)
    shared = {i: r for i, r in records(view).items() if i in default}
    assert len(shared) == 4  # all but the synonym of the code without a mapping
    assert all(default[i] == r for i, r in shared.items())


def records_of_default(project: Path) -> dict[str, dict]:
    client = ChromaConnection.local(str(default_index(project))).client()
    page = client.get_collection("expressions").get()
    client.close()
    return dict(zip(page["ids"], page["metadatas"]))


def default_index(project: Path) -> Path:
    return (project / ".aatm/chroma_vector_dbs" / MODEL).resolve()


def test_a_view_of_icd_names_without_mappings(project):
    path = build_view(config(**ICD_ONLY))
    for record in records(path).values():
        assert not [key for key in record if key.startswith("std_")]
        assert record["expression_vocabulary_id"] == "ICD10CM"
        # The origin doesn't tell a mapped code from one without a mapping.
        assert not record["expression_origin"].startswith("mapped")
    rows = tables(path)
    assert {row[2] for row in rows["concept_relationship"]} == {"Is a", "Subsumes"}
    assert {row[3] for row in rows["concept"]} == {"ICD10CM"}
    assert_absent(path, "Maps to", "Mapped from", "SNOMED", DISORDER, WING)

    view = load_view("benchmark")
    tools = ConceptSearchTools(view.retriever, view.vocabulary)
    found = tools.semantic_search(
        "zorblax of the wing", vocabularies=["ICD10CM"], standard=False
    )
    assert found[0].concept_code == "Z01.1"
    assert {c.vocabulary_id for c in found} == {"ICD10CM"}
    children = tools.hierarchy(
        int(ICD), "children", vocabularies=["ICD10CM"], standard=False
    )
    assert [c.concept_code for c in children] == ["Z01.1"]


@pytest.mark.parametrize("listed", [[], ["ICD10CM"]])
def test_a_view_without_source_names_has_no_source_concept(project, listed):
    view = build_view(config(source_vocabularies=listed))
    assert_absent(
        view, *SOURCE_NAMES, ICD, ICD_WING, ICD_ALONE, "Maps to", "Mapped from"
    )
    rows = tables(view)
    assert {(row[3], row[5]) for row in rows["concept"]} == {("SNOMED", "S")}
    assert {row[0] for row in rows["vocabulary"]} == {"SNOMED"}
    assert not {"source_to_concept_map", "drug_strength"} & set(rows)


def test_the_database_keeps_the_chosen_relationships_between_its_concepts(project):
    rows = tables(build_view(config(relationships=["Is a"])))
    # Valid ones only.
    assert {row[:3] for row in rows["concept_relationship"]} == {
        (WING, DISORDER, "Is a"),
        (LEFT_WING, WING, "Is a"),
    }
    assert {row[:3] for row in rows["concept_ancestor"]} == {
        (a, d, str(n)) for a, d, n in ANCESTORS
    }
    assert {row[1] for row in rows["concept_synonym"]} == KINDS[
        "standard_concept_synonym"
    ]


# --- what is left out ---------------------------------------------------------------


def excluding(tmp_path, concepts=(), names=()):
    ids_file, names_file = tmp_path / "ids.txt", tmp_path / "names.txt"
    ids_file.write_text("\n".join(concepts) + "\n\n", encoding="utf-8-sig")
    names_file.write_text("\n".join(names), encoding="utf-8")
    return {"exclude_concepts": ids_file, "exclude_names": names_file}


def test_excluded_concepts_and_names_are_in_no_file(project, tmp_path):
    view = build_view(
        config(
            source_vocabularies=["ICD10CM"],
            names=list(KINDS),
            relationships=["Maps to", "Mapped from", "Is a", "Subsumes"],
            # The language of every synonym is one of the excluded concepts.
            **excluding(tmp_path, [WING, ENGLISH], ["QUIBBLES ", "billing zorblaxia"]),
        )
    )
    absent = [
        WING,
        ENGLISH,
        "Zorblax disorder of wing",
        "Wing zorblaxosis",
        "Plain speech",
        "Quibbles",
        "Billing zorblaxia",
    ]
    assert_absent(view, *absent)
    kept = names_of(view)
    assert {"Quibble fever", "Zorblax of the wing NOS", "Zorblaxosis"} <= kept
    # The code that mapped to the excluded concept is a name of its own concept.
    by_name = {r["expression"]: r for r in records(view).values()}
    assert "std_concept_id" not in by_name["Zorblax of the wing NOS"]
    manifest = json.loads((view / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["excluded"] == {
        "concept_ids_given": 2,
        "concepts_removed": 2,
        "names_given": 2,
    }


def test_an_excluded_source_concept_leaves_no_trace(project, tmp_path):
    view = build_view(
        config(
            source_vocabularies=["ICD10CM"],
            names=list(KINDS),
            relationships=["Maps to", "Mapped from"],
            **excluding(tmp_path, [ICD]),
        )
    )
    assert_absent(view, ICD, "Zorblax, unspecified", "Billing zorblaxia")


def test_names_are_compared_after_normalization(project, tmp_path):
    assert normalize_name(" Port-side  ZORBLAX\u00a0syndrome\t") == (
        "port-side zorblax syndrome"
    )
    assert normalize_name("\uff21\ufb01 stra\u00dfe") == "afi strasse"
    view = build_view(
        config(**excluding(tmp_path, names=["\uff30ort-side zorblax SYNDROME"]))
    )
    assert_absent(view, "Port-side")
    assert "Zorblaxosis" in names_of(view)


def test_excluding_the_main_name_of_a_concept_that_stays_is_an_error(project, tmp_path):
    settings = excluding(tmp_path, names=["quibble FEVER"])
    with pytest.raises(ViewError, match=f"{FEVER} SNOMED 'Quibble fever'.*exclude_con"):
        build_view(config(**settings))
    # Nothing is left behind.
    assert list((project / ".aatm/views").iterdir()) == []
    settings = excluding(tmp_path, [FEVER], ["quibble FEVER"])
    assert_absent(build_view(config(**settings)), "Quibble fever", FEVER)


def test_hierarchy_gaps_are_counted_and_not_filled(project, tmp_path):
    view = build_view(config(**excluding(tmp_path, [WING])))
    manifest = json.loads((view / "manifest.json").read_text(encoding="utf-8"))
    gap = {"without_direct_parent": 1, "without_direct_child": 1}
    assert manifest["hierarchy_gaps"] == {
        "concept_ancestor": gap,
        "concept_relationship": gap,
    }
    rows = tables(view)
    assert rows["concept_relationship"] == []
    # The distance is the original one: no direct link is invented.
    assert (DISORDER, LEFT_WING, "2", "2") in rows["concept_ancestor"]
    tools = ConceptSearchTools(None, view / "omop.db")
    assert tools.hierarchy(int(DISORDER), "children") == []

    whole = build_view(config("whole"))
    gaps = json.loads((whole / "manifest.json").read_text())["hierarchy_gaps"]
    assert not any(n for gap in gaps.values() for n in gap.values())


def test_the_database_has_no_free_pages(project, tmp_path):
    view = build_view(config(**excluding(tmp_path, [WING])))
    with closing(sqlite3.connect(view / "omop.db")) as con:
        assert con.execute("PRAGMA freelist_count").fetchone() == (0,)
    assert sorted(p.name for p in view.iterdir()) == [
        "index",
        "manifest.json",
        "omop.db",
    ]


def test_the_database_is_closed_after_the_build(project):
    """Whenever Python collects garbage: Windows doesn't move or delete open files."""

    def connections():
        return [o for o in gc.get_objects() if type(o) is sqlite3.Connection]

    gc.collect()
    gc.disable()
    try:
        # Kept, so that no new connection gets the id of an old one.
        kept = connections()
        before = {id(con) for con in kept}
        build_view(config())
        for con in connections():
            if id(con) not in before:
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    con.execute("SELECT 1")
    finally:
        gc.enable()


def vector_files(view: Path) -> dict[str, bytes]:
    """The files of the vector index, which ChromaDB saves next to its database."""
    return {
        p.name: p.read_bytes() for p in view.glob("index/*/*") if p.suffix == ".bin"
    }


@pytest.mark.parametrize("repeat", range(3))
def test_the_index_holds_nothing_of_the_memory_of_the_process(
    project, monkeypatch, repeat
):
    """ChromaDB saves memory it didn't clear: it must not be this process's."""
    monkeypatch.setenv("OPENAI_API_KEY", "leftover-in-memory")
    (project / ".env").write_text("SOME_KEY=leftover-in-memory\n", encoding="utf-8")
    for size in (100, 1_000, 10_000, 100_000, 1_000_000):
        freed = [bytearray(b"leftover-in-memory " * (size // 19)) for _ in range(20)]
        del freed
    path = build_view(config())
    assert vector_files(path)
    assert_absent(path, "leftover-in-memory", "ICD10CM", "Maps to", *SOURCE_NAMES)


@pytest.mark.parametrize("count", [1, 2, 4, 5])
def test_opening_a_view_does_not_write_its_vector_index(project, tmp_path, count):
    """Nor may the memory of a process that opens the view end up in it."""
    ids = [DISORDER, WING, LEFT_WING, FEVER, ENGLISH]
    path = build_view(
        config(names=["standard_concept"], **excluding(tmp_path, ids[count:]))
    )
    before = vector_files(path)
    assert len(before) == 4
    view = load_view("benchmark")
    tools = ConceptSearchTools(view.retriever, view.vocabulary)
    assert len(tools.semantic_search("zorblax disorder")) == count
    assert len(records(path)) == count
    release_chromadb_clients()
    assert vector_files(path) == before


def test_an_index_larger_than_a_batch_of_chromadb(tmp_path):
    with closing(
        vocabulary_views._IndexWriter(tmp_path / "index", "expressions", {"a": "b"})
    ) as writer:
        for start in range(0, 12_000, 6_000):
            ids = [str(i) for i in range(start, start + 6_000)]
            writer.add(
                ids=ids,
                embeddings=np.random.default_rng(0).random((6_000, 4), np.float32),
                documents=ids,
                metadatas=[{"expression": i} for i in ids],
            )
        writer.finish()
    assert len(records(tmp_path)) == 12_000


def test_an_index_that_can_not_be_written(project, monkeypatch):
    write = vocabulary_views._IndexWriter.add

    def add_wrongly(self, **kwargs):
        write(self, **{**kwargs, "ids": [1] * len(kwargs["ids"])})

    monkeypatch.setattr(vocabulary_views._IndexWriter, "add", add_wrongly)
    with pytest.raises(ViewError, match="index could not be written"):
        build_view(config())
    assert list((project / ".aatm/views").iterdir()) == []


# --- embeddings -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"source_vocabularies": ["ICD10CM"], "names": list(KINDS)[:3]},
        # Indexed by `aatm init` under other ids, with the concept they map to.
        {**ICD_ONLY, "names": ["source_concept"]},
    ],
)
def test_embeddings_are_copied_without_calling_the_model(
    project, settings, monkeypatch
):
    def no_model(*args, **kwargs):
        raise AssertionError("the embedding model was loaded")

    monkeypatch.setattr(FakeModel, "__init__", no_model)
    view = build_view(config(**settings))
    index = json.loads((view / "manifest.json").read_text())["index"]
    assert index["embeddings_computed"] == 0
    assert index["embeddings_reused"] == index["records"] == len(records(view))

    client = ChromaConnection.local(str((view / "index").resolve())).client()
    page = client.get_collection("expressions").get(include=["embeddings", "documents"])
    client.close()
    for document, embedding in zip(page["documents"], page["embeddings"]):
        np.testing.assert_allclose(embedding, vector(document), rtol=1e-6)


def test_only_missing_names_are_embedded(project):
    view = build_view(config(**ICD_ONLY))
    # `aatm init` doesn't index the synonyms of codes without a mapping.
    assert FakeModel.embedded == ["Wobble of unknown cause"]
    index = json.loads((view / "manifest.json").read_text())["index"]
    assert (index["embeddings_reused"], index["embeddings_computed"]) == (4, 1)


def test_without_an_index_every_name_is_embedded_once(project, caplog):
    shutil.rmtree(default_index(project))
    view = build_view(config(embedding_model=MODEL))
    assert "No embeddings to reuse" in caplog.text
    assert sorted(FakeModel.embedded) == sorted(names_of(view))
    # Another view can be the source.
    FakeModel.embedded.clear()
    build_view(config("other"), embedding_model=MODEL, reuse_from=view / "index")
    assert FakeModel.embedded == []
    with pytest.raises(ViewError, match="Can't reuse the embeddings.*no index"):
        build_view(config("third", embedding_model=MODEL), reuse_from="nowhere")


class FakeLocalModel(FakeModel):
    is_local = True
    default_prompts = Prompts(document="new", query="new")
    created: list[dict] = []

    def __init__(self, model="fake", **kwargs):
        FakeLocalModel.created.append(kwargs)

    @classmethod
    def prompts_of_index(cls, metadata):
        from aatm.embedding_functions import recorded_prompts

        return recorded_prompts(metadata) or Prompts(None, None)


@pytest.mark.parametrize("dtype", [None, "float32", "bfloat16"])
def test_embeddings_of_another_precision_are_not_mixed(project, monkeypatch, dtype):
    """The default index gets `dtype` as its precision, and float32 is requested."""
    spec = registry.CHROMADB_RETRIEVER_MODEL_REGISTRY[MODEL]
    monkeypatch.setitem(
        registry.CHROMADB_RETRIEVER_MODEL_REGISTRY,
        MODEL,
        dataclasses.replace(spec, embedding_function_cls=FakeLocalModel),
    )
    monkeypatch.setenv("AATM_EMBEDDING_DTYPE", "float32")
    metadata = {"aatm_document_prompt": "old", "aatm_query_prompt": "old"}
    if dtype:
        metadata["embedding_dtype"] = dtype
    from aatm.precision import COLLECTION_DTYPE_KEY

    metadata = {
        COLLECTION_DTYPE_KEY if key == "embedding_dtype" else key: value
        for key, value in metadata.items()
    }
    client = ChromaConnection.local(str(default_index(project))).client()
    client.get_collection("expressions").modify(metadata=metadata)
    client.close()
    FakeLocalModel.created.clear()

    view = build_view(config(**ICD_ONLY))
    manifest = json.loads((view / "manifest.json").read_text())
    (kwargs,) = FakeLocalModel.created
    compatible = dtype == "float32"
    assert (manifest["index"]["embeddings_reused"] > 0) is compatible
    # New names get the precision and prompts of the embeddings they join.
    expected = Prompts("old", "old") if compatible else Prompts("new", "new")
    assert kwargs == {"dtype": "float32", "prompts": expected}
    assert manifest["embedding"]["aatm_document_prompt"] == expected.document
    assert manifest["embedding"][COLLECTION_DTYPE_KEY] == "float32"
    load_view("benchmark")
    assert FakeLocalModel.created[-1]["prompts"] == expected


# --- building, opening, and the rest of aatm ------------------------------------------


def test_views_side_by_side_give_different_results(project, tmp_path):
    build_view(config("whole"))
    build_view(config("part", **excluding(tmp_path, [WING])))
    found = {}
    for name in ("whole", "part"):
        view = load_view(name)
        tools = ConceptSearchTools(view.retriever, view.vocabulary)
        assert view.manifest["name"] == name
        for search in (tools.semantic_search, tools.lexical_search):
            found[name, search.__name__] = [
                c.concept_id for c in search("zorblax disorder of wing")
            ]
    assert found["whole", "semantic_search"][0] == int(WING)
    assert found["whole", "lexical_search"][0] == int(WING)
    assert int(WING) not in found["part", "semantic_search"]
    assert int(WING) not in found["part", "lexical_search"]
    assert found["part", "semantic_search"]


def test_building_twice_gives_the_same_view(project, tmp_path):
    settings = {
        "source_vocabularies": ["ICD10CM"],
        "names": list(KINDS),
        "relationships": ["Maps to", "Is a"],
        **excluding(tmp_path, [WING], ["Quibbles"]),
    }
    one, two = (
        build_view(config("one", **settings)),
        build_view(config("two", **settings)),
    )
    first, second = (
        json.loads((v / "manifest.json").read_text(encoding="utf-8"))
        for v in (one, two)
    )
    assert first["files"]["omop.db"] == second["files"]["omop.db"]
    for part in ("index", "database", "excluded", "hierarchy_gaps", "settings"):
        assert first[part] == second[part]
    assert tables(one) == tables(two)
    assert records(one) == records(two)


def test_the_manifest(project, tmp_path):
    settings = excluding(tmp_path, [WING], ["Quibbles"])
    view = build_view(config(**settings))
    text = (view / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert manifest["settings"] == {
        "standard_vocabularies": ["SNOMED"],
        "source_vocabularies": [],
        "names": ["standard_concept", "standard_concept_synonym"],
        "relationships": ["Is a", "Subsumes"],
        "vector_db": "local",
    }
    assert manifest["vocabulary_versions"] == {"SNOMED": "SNOMED v1"}
    assert manifest["embedding"]["model"] == MODEL
    assert manifest["aatm_version"]
    rows = {table: len(r) for table, r in tables(view).items() if table[0] != "s"}
    assert manifest["database"]["rows"] == rows
    assert manifest["index"]["records"] == 6
    assert manifest["index"]["records_by_origin"] == {
        "standard_concept": 4,
        "standard_concept_synonym": 2,
    }
    assert "index/chroma.sqlite3" in manifest["files"]
    digest = hashlib.sha256((view / "omop.db").read_bytes()).hexdigest()
    assert manifest["files"]["omop.db"] == digest
    for path in settings.values():
        assert path.name not in text


def test_an_existing_view_is_replaced_only_with_overwrite(project, tmp_path):
    path = build_view(config())
    with pytest.raises(ViewError, match="exists.*--overwrite"):
        build_view(config())
    # A build that fails keeps the view.
    with pytest.raises(ViewError, match="main name"):
        build_view(
            config(**excluding(tmp_path, names=["Quibble fever"])), overwrite=True
        )
    assert "Quibble fever" in names_of(path)
    build_view(config(**excluding(tmp_path, [FEVER])), overwrite=True)
    assert_absent(path, FEVER, "Quibble fever")
    assert [p.name for p in path.parent.iterdir()] == ["benchmark"]

    (project / ".aatm/views/mine").mkdir()
    with pytest.raises(ViewError, match="is not a view"):
        build_view(config("mine"), overwrite=True)


def test_a_view_that_can_not_be_replaced_is_kept(project, monkeypatch):
    path = build_view(config())
    rename = Path.rename

    def failing(source):
        def fake(self, target):
            if self.name == source:
                raise PermissionError("in use")
            return rename(self, target)

        return fake

    monkeypatch.setattr(Path, "rename", failing("benchmark"))
    with pytest.raises(ViewError, match="Can't replace.*close the programs"):
        build_view(config(), overwrite=True)
    monkeypatch.setattr(Path, "rename", failing("view"))
    with pytest.raises(PermissionError):
        build_view(config(), overwrite=True)
    monkeypatch.setattr(Path, "rename", rename)
    assert [p.name for p in path.parent.iterdir()] == ["benchmark"]
    assert "Quibble fever" in names_of(path)


def test_views_are_never_the_default_retriever(project):
    before = (project / ".aatm/config.yaml").read_text()
    build_view(config())
    assert (project / ".aatm/config.yaml").read_text() == before
    assert built_stores.default_vector_database("local").location.endswith(
        f"chroma_vector_dbs/{MODEL}"
    )
    shutil.rmtree(default_index(project))
    (project / ".aatm/config.yaml").unlink()
    assert built_stores.built_vector_databases("local") == []


def test_building_a_view_leaves_the_vocabulary_and_its_index_alone(project):
    database = (project / ".aatm/omop.db").read_bytes()
    before = records_of_default(project)
    build_view(config(**ICD_ONLY))
    assert (project / ".aatm/omop.db").read_bytes() == database
    assert records_of_default(project) == before


def test_the_default_datasets_are_those_of_before(project):
    """The views' own queries are not run by ``aatm init``."""
    assert sorted(p.stem for p in (project / ".aatm/datasets").glob("*.csv")) == [
        "mapped_non_standard_concept",
        "mapped_non_standard_concept_synonym",
        "source_concept",
        "standard_concept",
        "standard_concept_synonym",
    ]
    assert len(records_of_default(project)) == 14


def test_opening_a_view_that_does_not_exist(project):
    with pytest.raises(ViewError, match="no view 'other'.*aatm view build"):
        load_view("other")
    build_view(config())
    with pytest.raises(ViewError, match="Built views: benchmark"):
        load_view("other")
    with pytest.raises(ViewError, match="not a valid view name"):
        load_view("../benchmark")


def test_the_coding_cache_tells_views_apart(project, tmp_path):
    from aatm.omop.cache import vocabulary_fingerprint

    whole = build_view(config("whole", relationships=[]))
    part = build_view(config("part", relationships=[], **excluding(tmp_path, [WING])))
    prints = [vocabulary_fingerprint(v / "omop.db") for v in (whole, part)]
    assert prints[0]["view"] != prints[1]["view"]
    assert "view" not in vocabulary_fingerprint(project / ".aatm/omop.db")


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"name": "../escape"}, "not a valid view name"),
        ({"name": ".hidden"}, "not a valid view name"),
        ({"names": []}, "at least one"),
        ({"names": ["anything"]}, "names"),
        ({"standard_vocabularies": ["ICD10CM"]}, "source_vocabularies"),
        ({"standard_vocabularies": []}, "needs standard_vocabularies"),
        ({"names": ["source_concept"]}, "needs source_vocabularies"),
        ({"exclude": "x"}, "Extra inputs"),
    ],
)
def test_settings_that_make_no_view(settings, message):
    with pytest.raises(ValueError, match=message):
        config(**settings)


def test_settings_the_vocabulary_does_not_fit(project, tmp_path):
    with pytest.raises(ViewError, match="no relationship 'Is an'"):
        build_view(config(relationships=["Is an"]))
    with pytest.raises(ViewError, match="no valid standard concept of LOINC"):
        build_view(config(standard_vocabularies=["SNOMED", "LOINC"]))
    with pytest.raises(ViewError, match="no valid source concept of ICD10"):
        build_view(config(**{**ICD_ONLY, "source_vocabularies": ["ICD10"]}))
    with pytest.raises(ViewError, match="'WING' is not a concept id"):
        build_view(config(**excluding(tmp_path, ["WING"])))
    with pytest.raises(ViewError, match="Unknown embedding model"):
        build_view(config(), embedding_model="nothing")
    with pytest.raises(ViewError, match="no names to index"):
        build_view(
            config(
                names=["standard_concept"],
                **excluding(tmp_path, [c[0] for c in CONCEPTS]),
            )
        )
    with pytest.raises(ViewError, match="No vocabulary database"):
        build_view(config(), vocabulary="nowhere.db")


YAML = f"""\
name: benchmark
standard_vocabularies: [SNOMED]
source_vocabularies: []
names: [standard_concept, standard_concept_synonym]
relationships: [Is a, Subsumes]
exclude_concepts: reserved/ids.txt
embedding_model: {MODEL}
"""


@pytest.fixture
def yaml_file(project):
    """A view's settings in a folder of their own, with a file relative to them."""
    folder = project / "views"
    (folder / "reserved").mkdir(parents=True)
    (folder / "reserved/ids.txt").write_text(f"{WING}\n")
    (folder / "benchmark.yaml").write_text(YAML, encoding="utf-8")
    return folder / "benchmark.yaml"


def test_the_command_runs_without_a_terminal(project, yaml_file):
    """In a process of its own, without stdin or an API key: nothing can be asked, and
    the real embedding model can't be called."""
    env = {**os.environ, "OPENAI_API_KEY": "", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-c", "from aatm.main import app; app()"]
        + ["view", "build", str(yaml_file)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=project,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        "4 concepts, 7 indexed names (7 embeddings reused, 0 computed)" in done.stdout
    )
    assert_absent(project / ".aatm/views/benchmark", WING, "Zorblax disorder of wing")


def test_the_command_reports_errors(project, yaml_file):
    from aatm.main import app

    runner = CliRunner()
    assert runner.invoke(app, ["view", "build", str(yaml_file)]).exit_code == 0
    again = runner.invoke(app, ["view", "build", str(yaml_file)])
    assert again.exit_code == 1 and "Use --overwrite" in again.output
    replaced = runner.invoke(app, ["view", "build", str(yaml_file), "--overwrite"])
    assert replaced.exit_code == 0
    yaml_file.write_text("- not a view")
    wrong = runner.invoke(app, ["view", "build", str(yaml_file)])
    assert wrong.exit_code == 1 and "settings of a view" in wrong.output
    missing = runner.invoke(app, ["view", "build", "nothing.yaml"])
    assert missing.exit_code == 1 and "Can't read" in missing.output
