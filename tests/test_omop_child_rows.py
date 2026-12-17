"""Rows built from child mentions, linked to their parent's row (``parent.row_id``)."""

from datetime import date

import pandas as pd
import pytest
from test_omop_mapping import FakeLookup, concept
from test_omop_observation import extract, mention

from aatm.data_models.extractors import EntityDefinitions
from aatm.omop import ClinicalNote, CodedText, OmopTableBuilder
from aatm.omop.builder import iter_mentions

CONCEPTS = [
    concept(4112853, "254837009", "Malignant neoplasm of breast", "Condition"),
    concept(4112563, "182353008", "Side", "Observation"),
    concept(4300877, "7771000", "Left", "Meas Value"),
    concept(4080761, "24028007", "Right", "Meas Value"),
    concept(4197258, "51440002", "Right and left", "Meas Value"),
    concept(32858, "OMOP4976931", "NLP", "Type Concept", "Type Concept"),
    concept(
        1147127,
        "CDM183",
        "condition_occurrence.condition_occurrence_id",
        "Metadata",
        "CDM",
    ),
    concept(1147300, "CDM356", "procedure_occurrence.procedure_occurrence_id", "Metadata", "CDM"),
]  # fmt: skip


class Lookup(FakeLookup):
    def __init__(self):
        super().__init__(concepts=CONCEPTS, maps_to={})


def laterality_mapping(**fields):
    """The issue's example: the side of a cancer, as an observation of its condition."""
    return {
        "table": "observation",
        "fields": {
            "person_id": {"from": "context.person_id"},
            "observation_concept_id": {"concept": "SNOMED:182353008"},
            "observation_date": {"from": "context.note_date"},
            "observation_type_concept_id": {"value": 32858},
            "value_as_concept_id": {
                "from": "attribute.laterality",
                "concepts": {
                    "left": "SNOMED:7771000",
                    "right": "SNOMED:24028007",
                    "bilateral": "SNOMED:51440002",
                },
            },
            "value_source_value": {"from": "text"},
            "observation_event_id": {"from": "parent.row_id"},
            "obs_event_field_concept_id": {"value": 1147127},
            **fields,
        },
    }


CANCER_MAPPING = {
    "table": "condition_occurrence",
    "fields": {
        "person_id": {"from": "context.person_id"},
        "condition_concept_id": {"concept": "SNOMED:254837009"},
        "condition_start_date": [
            {"from": "child.diagnosis_date", "as": "date"},
            {"from": "context.note_date"},
        ],
        "condition_type_concept_id": {"value": 32858},
        "condition_source_value": {"from": "text"},
    },
}


def definitions(laterality=None, cancer=CANCER_MAPPING):
    return EntityDefinitions(
        entities=[
            {
                "name": "Cancer diagnosis",
                "key": "cancer_diagnosis",
                "definition": "A diagnosis of breast cancer.",
                "omop": cancer,
            },
            {
                "name": "Cancer laterality",
                "key": "cancer_laterality",
                "definition": "The side of the cancer.",
                "has_parent": True,
                "parent_key": "cancer_diagnosis",
                "attributes": [
                    {
                        "key": "laterality",
                        "description": "The side.",
                        "required": True,
                        "labels": [
                            {"value": "left", "description": "Left side."},
                            {"value": "right", "description": "Right side."},
                            {"value": "bilateral", "description": "Both sides."},
                        ],
                    }
                ],
                "omop": laterality or laterality_mapping(),
            },
            {
                "name": "Diagnosis date",
                "key": "diagnosis_date",
                "definition": "When the cancer was diagnosed.",
                "has_parent": True,
                "parent_key": "cancer_diagnosis",
            },
        ]
    )


def cancer(id, text, line="L1"):
    return mention(id, "cancer_diagnosis", text, line=line)


def side(id, text, parents, line="L1", laterality="left"):
    return mention(
        id, "cancer_laterality", text, line=line, parents=parents, laterality=laterality
    )


TEXT = "Breast cancer on the left, diagnosed 03/02/2024.\nBreast cancer, right."


def build(entities, laterality=None, text=TEXT, **kwargs):
    builder = OmopTableBuilder(definitions(laterality), vocabulary=Lookup())
    result = extract(builder.entity_definitions, text, entities)
    note = ClinicalNote(text=text, note_id=7, person_id=5, note_date=date(2025, 6, 1))
    return builder.build([note], [result], **kwargs)


ENTITIES = [
    cancer("e1", "Breast cancer"),
    side("e2", "left", ["e1"]),
    mention("e3", "diagnosis_date", "03/02/2024", parents=["e1"]),
    cancer("e4", "Breast cancer", line="L2"),
    side("e5", "right", ["e4"], line="L2", laterality="right"),
]


# --- building rows -------------------------------------------------------------------


def test_each_child_mention_gets_a_row_linked_to_its_parent_row():
    tables = build(ENTITIES, id_start=10)

    conditions = tables["condition_occurrence"].to_dict("records")
    assert [c["condition_occurrence_id"] for c in conditions] == [10, 11]
    # `from: child.<key>` on the parent still reads its children.
    assert conditions[0]["condition_start_date"] == date(2024, 3, 2)

    observations = tables.to_dataframes(provenance=True)["observation"]
    first, second = observations.to_dict("records")
    assert first["observation_id"] == 10
    assert first["observation_event_id"] == 10
    assert first["obs_event_field_concept_id"] == 1147127
    assert first["observation_concept_id"] == 4112563
    assert first["value_as_concept_id"] == 4300877
    assert first["value_source_value"] == "left"
    assert (first["_entity_id"], first["_text"]) == ("e2", "left")
    assert TEXT[first["_start"] : first["_end"]] == "left"

    assert second["observation_event_id"] == 11
    assert second["value_as_concept_id"] == 4080761
    assert tables.issues == []


def test_note_row_ids_number_children_after_top_level_mentions():
    tables = build(ENTITIES, row_ids="note")

    base = 7 * 65536
    conditions = tables["condition_occurrence"]["condition_occurrence_id"].tolist()
    # Top-level mentions keep the ids they had before children could have rows.
    assert conditions == [base + 1, base + 2]
    observations = tables["observation"]
    # e2 and e3 (unmapped, but still counted) are children of e1, e5 of e4.
    assert observations["observation_id"].tolist() == [base + 3, base + 5]
    assert observations["observation_event_id"].tolist() == conditions


def test_a_child_with_two_parents_gets_a_row_under_each():
    text = "Breast cancer and breast cancer, both left."
    entities = [
        cancer("e1", "Breast cancer"),
        {**cancer("e2", "breast cancer")},
        side("e3", "left", ["e1", "e2"]),
    ]
    tables = build(entities, text=text, row_ids="note")

    conditions = tables["condition_occurrence"]["condition_occurrence_id"].tolist()
    observations = tables.to_dataframes(provenance=True)["observation"]
    assert observations["observation_event_id"].tolist() == conditions
    assert observations["_entity_id"].tolist() == ["e3", "e3"]
    assert observations["observation_id"].nunique() == 2


def test_child_rows_without_a_link_need_no_parent_row():
    laterality = laterality_mapping()
    del laterality["fields"]["observation_event_id"]
    del laterality["fields"]["obs_event_field_concept_id"]
    defs = definitions(laterality)
    defs.get("cancer_diagnosis").omop = None
    builder = OmopTableBuilder(defs, vocabulary=Lookup())
    result = extract(defs, TEXT, ENTITIES)

    tables = builder.build([TEXT], [result])

    assert tables.tables == ["observation"]
    assert tables["observation"]["value_as_concept_id"].tolist() == [4300877, 4080761]


def test_a_child_whose_parent_has_no_row_is_reported():
    builder = OmopTableBuilder(definitions(), vocabulary=Lookup())
    del builder.mappings["cancer_diagnosis"]
    result = extract(builder.entity_definitions, TEXT, ENTITIES[:2])

    tables = builder.build([TEXT], [result])

    row = tables["observation"].iloc[0]
    assert pd.isna(row["observation_event_id"])
    [issue] = [i for i in tables.issues if i.reason == "no_parent_row"]
    assert (issue.column, issue.entity_id, issue.row_id) == (
        "observation_event_id",
        "e2",
        1,
    )


class ContextCoder:
    """Records the contexts it is given; codes every text as 'Left'."""

    uses_context = True

    def __init__(self):
        self.contexts = []

    def code(self, texts, domain=None, vocabularies=None, contexts=None):
        self.contexts.extend(contexts or [])
        return [
            CodedText(text=t, concept_id=4300877, domain_id="Meas Value", score=0.9)
            for t in texts
        ]


def test_coded_child_text_sees_its_parent_and_reports_its_row():
    laterality = laterality_mapping(
        value_as_concept_id={"from": "text", "map": {"domain": "Meas Value"}}
    )
    coder = ContextCoder()
    builder = OmopTableBuilder(
        definitions(laterality), vocabulary=Lookup(), coder=coder
    )
    result = extract(builder.entity_definitions, TEXT, ENTITIES[:2])

    tables = builder.build([TEXT], [result], id_start=3)

    [context] = coder.contexts
    assert context.text == "left"
    assert context.related["cancer_diagnosis"] == "Breast cancer"
    [mapping] = tables.mappings
    assert (mapping.table, mapping.row_id, mapping.stored) == (
        "observation",
        3,
        4300877,
    )


def test_iter_mentions_yields_parents_first():
    defs = definitions()
    result = extract(defs, TEXT, ENTITIES)
    walked = [
        (record.id, parent.id if parent else None, ordinal)
        for record, parent, ordinal in iter_mentions(result.to_records())
    ]
    assert walked == [
        ("e1", None, 1),
        ("e2", "e1", 3),
        ("e3", "e1", 4),
        ("e4", None, 2),
        ("e5", "e4", 5),
    ]


# --- checks when definitions are loaded and the builder is created ----------------


def test_parent_row_id_on_a_top_level_entity_fails():
    cancer = {
        **CANCER_MAPPING,
        "fields": {
            **CANCER_MAPPING["fields"],
            "visit_occurrence_id": {"from": "parent.row_id"},
        },
    }
    with pytest.raises(ValueError, match="needs a parent entity"):
        definitions(cancer=cancer)


def test_parent_row_id_needs_a_parent_with_an_omop_block():
    defs = definitions().model_dump(by_alias=True, exclude_none=True)
    del defs["entities"][0]["omop"]
    with pytest.raises(ValueError, match="'cancer_diagnosis' has no 'omop' block"):
        EntityDefinitions.model_validate(defs)


@pytest.mark.parametrize(
    "source, message",
    [
        ({"from": "parent.text"}, "'from: parent.row_id'"),
        ({"from": "parent.row_id", "lookup": "UCUM"}, "'map' and 'lookup' code text"),
    ],
)
def test_invalid_parent_sources(source, message):
    with pytest.raises(ValueError, match=message):
        definitions(laterality_mapping(observation_event_id=source))


def test_a_link_needs_its_field_concept():
    laterality = laterality_mapping()
    del laterality["fields"]["obs_event_field_concept_id"]
    with pytest.raises(
        ValueError,
        match=r"add 'obs_event_field_concept_id: \{value: 1147127\}' "
        r"\(condition_occurrence.condition_occurrence_id\)",
    ):
        definitions(laterality)


@pytest.mark.parametrize(
    "concept_id, message",
    [
        (1147663, "1147663 is the CDM 6.0 concept of condition_occurrence"),
        (1147138, "1147138 is the field of a measurement row"),
        (1147762, "1147762 is the field of a observation row"),
    ],
)
def test_a_field_concept_of_another_table_or_cdm_fails(concept_id, message):
    laterality = laterality_mapping(obs_event_field_concept_id={"value": concept_id})
    with pytest.raises(ValueError, match=f"{message}.*use {{value: 1147127}}"):
        definitions(laterality)


def test_an_unknown_field_concept_is_checked_by_name_in_the_vocabulary():
    laterality = laterality_mapping(obs_event_field_concept_id={"value": 1147300})
    with pytest.raises(
        ValueError,
        match="is not the field 'condition_occurrence.condition_occurrence_id'",
    ):
        OmopTableBuilder(definitions(laterality), vocabulary=Lookup())


def test_the_field_concept_is_checked_only_for_links_to_the_parent():
    # A constant event id, e.g. from elsewhere, may name any field.
    laterality = laterality_mapping(
        observation_event_id={"value": 1},
        obs_event_field_concept_id={"value": 1147300},
    )
    OmopTableBuilder(definitions(laterality), vocabulary=Lookup())
