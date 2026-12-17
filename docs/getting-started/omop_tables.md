# From notes to OMOP tables

This page shows how to turn clinical notes into rows of
[OMOP CDM](https://ohdsi.github.io/CommonDataModel/cdm55.html) tables. You describe
what to find in the notes and where each piece goes in the table; AATM extracts it with
an LLM, codes it with the OMOP vocabularies and fills the rows as far as the notes
allow.

Five tables are supported: `measurement` (scores, lab results), `observation`
(smoking, family and medical history, and other facts), `condition_occurrence`
(diagnoses, signs and symptoms), `drug_exposure` (drugs prescribed, given or taken) and
`device_exposure` (implants, equipment and supplies).

This is the reference for the tables and for writing your own `omop` blocks. For a
first run, start with the [quick start](quick_start_omop.md); for a full dataset, the
[high-level guide](high_level.md). The page builds on *entity definitions*: see the
[Information extraction quick start](quick_start_extraction.md) if they are new to you.

| Topic | Page |
|---|---|
| The tables, the `omop` block, the predefined definitions | This page |
| How `map` sources are coded: mapper, agent, your own coder, the cache | [Coding extracted text](coding_text.md) |
| Datasets of any size: runs, resume, rebuild, batch, shards, the CLI | [Processing large datasets](large_datasets.md) |

---

## Before you start

1. **Install AATM** ([Installation](installation.md)).
2. **Request the OMOP vocabularies** on [Athena](https://athena.ohdsi.org/vocabulary/list).
   The predefined definitions on this page use **SNOMED**, **LOINC** and **UCUM**
   (units), so include at least those three. Athena emails you a link to the bundle.
3. **Run `aatm init --vocab-zip "<link from Athena>"`**
   ([Set up the vocabularies](setup.md)). It downloads
   and unpacks the bundle, then builds the local
   vocabulary database (`.aatm/omop.db`), which every example on this page reads, and
   the search index the terminology mapper uses. It records the embedding model you
   choose (for example `text-embedding-3-small`) in `.aatm/config.yaml`, and the
   mapper uses that index unless you pass another `retriever`.
4. **Set an API key** for the model provider, e.g. `OPENAI_API_KEY`
   ([Environment variables](env.md)).

!!! tip "Which definitions need what"
    | Definition | Table | Needs the terminology mapper? |
    |---|---|---|
    | `ecog_performance_status` | `measurement` | no |
    | `smoking_status` | `observation` | no |
    | `lab_results` | `measurement` | yes, to code test names |
    | `family_history` | `observation` | yes, to code conditions |
    | `medical_history` | `observation` | yes, to code conditions |
    | `condition_occurrence` | `condition_occurrence` | yes, to code conditions |
    | `drug_exposure` | `drug_exposure` | yes, to code drugs |
    | `device_exposure` | `device_exposure` | yes, to code devices |

    Definitions without the mapper only need the vocabulary database and an LLM, so
    they are the easiest way to start.

---

## Key terms

You do not need to know OMOP well to follow this page, but these words come up often.

| Term | Meaning |
|---|---|
| **CDM table** | A table of the OMOP Common Data Model, e.g. `measurement`. Each row is one fact about a patient. |
| **Concept** | An entry of the OMOP vocabularies, e.g. *Body weight*. Columns ending in `_concept_id` hold concept ids, numbers such as `3025315`. |
| **Vocabulary and code** | Where a concept comes from and its code there, e.g. LOINC `29463-7`. On this page codes are written `LOINC:29463-7`. |
| **Standard concept** | The concept OMOP uses for analysis when several mean the same thing. `*_concept_id` columns must hold standard concepts, from any vocabulary. A non-standard concept usually **maps to** a standard one. |
| **Domain** | The kind of concept: Measurement, Observation, Condition, Unit... Each column expects certain domains, e.g. `measurement_concept_id` takes Measurement concepts. |
| **Source value** | The text as written in the note, kept next to the code, e.g. `measurement_source_value = "ECOG 4"`. |
| **`0` and `NULL`** | `0` means "there is a value, but it has no concept". Empty (`NULL`) means "nothing there". |

---

## Your first run

This uses the predefined ECOG performance status definition, which needs no mapper.

```python title="ecog_to_omop.py"
import asyncio

from aatm.omop import ClinicalNote, OmopExtractionPipeline

pipeline = OmopExtractionPipeline("ecog_performance_status", model_id="openai/gpt-5-mini")

notes = [
    ClinicalNote(
        text="Assessment 05/12/2025\nOncology follow-up. Bedbound, ECOG 4.",
        note_id=107,
        person_id=3,
        note_date="2025-06-01",
        visit_occurrence_id=507,
    ),
]

tables = asyncio.run(pipeline(notes))
measurement = tables["measurement"]
print(measurement.dropna(axis=1, how="all").to_string())  # only the filled columns
```

!!! note "Scripts and notebooks"
    The pipeline is asynchronous. In a script, wrap the call in `asyncio.run(...)` as
    above. In a Jupyter notebook, write `tables = await pipeline(notes)` instead.

The table has every column of the CDM `measurement` table; `dropna` leaves out the
empty ones when printing:

| measurement_id | person_id | measurement_concept_id | measurement_date | measurement_type_concept_id | value_as_number | value_as_concept_id | visit_occurrence_id | measurement_source_value | measurement_source_concept_id | value_source_value |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 36305384 | 2025-05-12 | 32858 | 4.0 | 4174251 | 507 | ECOG 4 | 4308014 | 4 |

### Reading the result

- `measurement_id` is generated, numbered from 1.
- `person_id` and `visit_occurrence_id` come from the `ClinicalNote`, not from the
  text. They identify the patient and visit in your database, which the note cannot
  know.
- `measurement_concept_id` **36305384** is the standard concept *ECOG Performance
  Status score* (LOINC 89247-1).
- `measurement_date` is **2025-05-12**, the assessment date written in the note. When a
  note gives no date, the note date (`2025-06-01`) is used instead.
- `measurement_type_concept_id` **32858** means *NLP*: the row was derived from text.
- `value_as_number` **4.0** and `value_as_concept_id` **4174251** (*ECOG performance
  status - grade 4*) are the grade, as a number and as a concept.
- `measurement_source_value` and `value_source_value` keep what the note said.

`ClinicalNote` takes the note `text` and the values that come **with** the note:
`person_id`, `note_id`, `note_date`, `visit_occurrence_id`, `visit_detail_id` and
`provider_id`. All but `text` are optional; columns that need a missing value stay
empty and are reported (see [Issues](#issues)). You can also pass plain strings instead
of `ClinicalNote` objects.

---

## What you get back

`pipeline(notes)` returns an `OmopTables` object:

```python
tables["measurement"]                                 # the rows, as a pandas DataFrame
tables.to_dataframes(provenance=True)["measurement"]  # plus where each row came from
tables.issues_dataframe()                             # what could not be filled, and why
tables.mappings_dataframe()                           # how extracted text was coded
tables.extraction_results                             # the extractor's raw output
```

With `provenance=True`, each row gets extra columns (`_note_id`, `_entity_id`, `_text`,
`_start`, `_end`) pointing at the exact words of the note it was built from, so every
row can be checked by a person.

### Issues

Rows are always returned, even when some columns could not be filled. Each gap is listed
in `tables.issues_dataframe()`, with the row, the column, a reason and a detail.

| Reason | Meaning | What to do |
|---|---|---|
| `missing_required` | A column the CDM requires is empty, e.g. `person_id` | Pass it in the `ClinicalNote` |
| `unparsable_date` | A date is not a full date, e.g. "on admission". The next source (often the note date) was used | Usually nothing; check the detail |
| `imputed_date_parts` | A date had no day or month, e.g. "March 2024", and was read as 2024-03-01 | Decide if day-level precision matters |
| `unmapped_label` | The model chose a label that has no concept; `0` was stored | Add the label to `concepts`, or accept `0` |
| `unmapped` | No standard concept was found for a text, e.g. the unit "lb"; `0` was stored | Review in `mappings_dataframe()` |
| `low_confidence` | The mapper's score was below your `min_score`; `0` was stored | Review the candidate in `mappings_dataframe()` |
| `domain_mismatch` | A coded concept is not of the domain the column expects | Review the mapping |
| `invalid_value` | A value does not fit its column, e.g. text that is not a number | Check the extracted text |
| `truncated` | A text was longer than its column (50 characters for `*_source_value`) | Usually nothing |
| `multiple_children` | A mention had two children of the same kind, e.g. two dates; the first was used | Check the note |
| `no_parent_row` | A child's row links to its parent's or ancestor's row (`parent.row_id`, `ancestor.row_id`), but that mention has no row; the column was left empty | Check that the parent or ancestor entity has an `omop` block |
| `single_date` | The note gave only an end date, earlier than the fallback start date (often the note date); the end date was used for both, as the CDM allows | Usually nothing |

---

## Write your own: body weight, step by step

This walkthrough builds a definition from scratch: body weight, stored in the
`measurement` table with its unit. It needs no mapper.

### 1. Describe what to extract

An entity definition says what the model should find. Body weight has a value and a
unit, so they are children of the weight mention (see
[Writing entity definitions](entity_definitions.md)):

```yaml title="body_weight.yaml"
- name: Body weight
  key: body_weight
  definition: >
    The patient's measured body weight: the word for weight, the value and the unit,
    copied as written, e.g. "weight 72 kg" or "Wt: 158 lb". Stop at the unit: no
    words or punctuation after it. Does not include target or ideal weights, weight
    changes such as "lost 5 kg", or the weight of anyone other than the patient.

- name: Weight value
  key: weight_value
  definition: The number of a body weight, without the unit, e.g. "72" from "weight 72 kg".
  has_parent: true
  parent_key: body_weight

- name: Weight unit
  key: weight_unit
  definition: The unit of a body weight, copied as written without punctuation, e.g. "kg" or "lb".
  has_parent: true
  parent_key: body_weight
```

### 2. Say where each value goes

Add an `omop` block to the top-level entity. Each line names a column of the
`measurement` table and where its value comes from:

```yaml title="body_weight.yaml (first entity)"
- name: Body weight
  key: body_weight
  definition: >
    ...
  omop:
    table: measurement
    fields:
      person_id: {from: context.person_id}               # from the ClinicalNote
      measurement_concept_id: {concept: "LOINC:29463-7"}  # Body weight, always the same
      measurement_date: {from: context.note_date}
      measurement_type_concept_id: {value: 32858}         # NLP
      measurement_source_value: {from: text}              # the words of the mention
      value_as_number: {from: child.weight_value, as: float}
      unit_concept_id: {from: child.weight_unit, lookup: UCUM}  # "kg" -> kilogram
      unit_source_value: {from: child.weight_unit}
```

The `omop` block is **never sent to the model**: it only tells AATM how to fill the
table. You can check what the model will read with
`definitions.to_prompt_str()`.

!!! tip "Let your editor help"
    With the [entity definition schema](entity_definitions.md#editor-support), your
    editor completes the column names of the table, suggests `from`, `map`, `lookup`
    and the other source keys, and underlines a misspelt column such as
    `value_as_numbr` as you type.

### 3. Check the codes before spending model calls

```python
from aatm.data_models.extractors import EntityDefinitions
from aatm.omop import OmopTableBuilder

definitions = EntityDefinitions.from_yaml("body_weight.yaml")
OmopTableBuilder(definitions).describe_concepts()
```

| entity | column | label | code | concept_id | concept_name | vocabulary_id | domain_id |
|---|---|---|---|---|---|---|---|
| body_weight | measurement_concept_id | | LOINC:29463-7 | 3025315 | Body weight | LOINC | Measurement |

Loading the file and creating the builder already check a lot: unknown columns,
typos in `child.` or `attribute.` names, codes missing from the vocabulary, and
non-standard concepts all fail here, with a message saying what is wrong
(see [Troubleshooting](#troubleshooting)).

### 4. Run it

```python
import asyncio

from aatm.omop import ClinicalNote, OmopExtractionPipeline

notes = [
    ClinicalNote(text="Weight 72 kg today. Goal weight 65 kg.", person_id=1, note_date="2025-06-01"),
    ClinicalNote(text="Wt: 158 lb. Lost 5 lb since March.", person_id=2, note_date="2025-06-02"),
]

pipeline = OmopExtractionPipeline(definitions, model_id="openai/gpt-5-mini")
tables = asyncio.run(pipeline(notes))
tables["measurement"]
```

| measurement_id | person_id | measurement_concept_id | measurement_date | measurement_type_concept_id | value_as_number | unit_concept_id | measurement_source_value | unit_source_value |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 3025315 | 2025-06-01 | 32858 | 72.0 | 9529 | Weight 72 kg | kg |
| 2 | 2 | 3025315 | 2025-06-02 | 32858 | 158.0 | 0 | Wt: 158 lb | lb |

The goal weight and the weight loss were left out, as the definition asks.

### 5. Read the issues

```python
tables.issues_dataframe()
```

| row_id | column | reason | detail |
|---|---|---|---|
| 2 | unit_concept_id | unmapped | No concept for 'lb' with a UCUM code lookup; stored 0 |

"kg" is a UCUM code, so it was found (*kilogram*, 9529). "lb" is not: UCUM writes
pounds as `[lb_av]`. The row is kept with `unit_concept_id = 0`, which the CDM uses for
"there is a unit, but it is not mapped", and `unit_source_value` keeps `"lb"`.

!!! tip "Iterate on real notes"
    Most fixes are in the wording of the definitions. The first version of this example
    said only "copied as written", and the model returned "Weight 72 kg today." and
    "lb.". Adding "Stop at the unit: no words or punctuation after it" fixed both.

### 6. Iterate on a sample with a pilot

Each wording change means another run, and a run refuses a folder made with other
definitions. A `Pilot` keeps the attempts apart as versions of one workspace, on a
sample of notes picked once, so every version sees the same notes:

```python
from aatm.omop import OmopExtractionPipeline, Pilot

pilot = Pilot("pilot/", source="notes.parquet", sample=50, seed=0)

pipeline = OmopExtractionPipeline("body_weight.yaml", model_id="openai/gpt-5-mini")
v1 = await pilot.run(pipeline)    # pilot/v001-3f9a2c1/

# Edit the wording in body_weight.yaml, then run again:
pipeline = OmopExtractionPipeline("body_weight.yaml", model_id="openai/gpt-5-mini")
v2 = await pilot.run(pipeline)    # pilot/v002-8be01d4/

print(pilot.compare("v001", "v002"))
```

`pilot.run` picks what to do by itself:

| What changed | What happens |
|---|---|
| The definitions (but not only their `omop` blocks), the model, the instructions or the attribute labeller | A new version, extracted from scratch |
| Only `omop` blocks, `dayfirst` or the coder | A new version, rebuilt from the stored results of the latest version with the same extraction: no extraction call |
| Nothing | The matching version is reused (and finished, if its run stopped partway) |

When the pipeline's coder has no cache, the versions share one,
`pilot/coding_cache.db`, so a text is coded once.

`print(pilot.compare(...))` shows, side by side, the rows per table, the issues per
reason, every mention added, removed or changed in each note (with its line of the
note), the codes that changed, and the tokens and cost per note:

```text
Comparison of v001-3f9a2c1 and v002-8be01d4
  definitions: 1 line added, 1 removed
notes extracted: 50 in v001-3f9a2c1, 50 in v002-8be01d4, 50 in both

rows per table:
               v001-3f9a2c1  v002-8be01d4  change
  measurement            41            47       6

mentions: 6 added, 0 removed, 2 changed
  note 1043:
    ~ body_weight 'Weight 72 kg today.' [12:31] -> 'Weight 72 kg' [12:24]  (line 2: 'Weight 72 kg today.')
  ...
```

Each part is also a DataFrame: `comparison.rows`, `.issues`, `.mentions`, `.mappings`
and `.usage`. `pilot.log()` lists the versions with what changed in each, and a diff of
the definitions (`version.definitions_diff`). From the command line:

```bash
aatm omop pilot log --path pilot --diff
aatm omop pilot compare v001 v002 --path pilot
```

---

## Reference: the `omop` block

### Column sources

Each column has one source:

| Source | Value | Example |
|---|---|---|
| `{from: text}` | The words of the mention | `"ECOG 4"` |
| `{from: attribute.<key>}` | The label the model chose for an attribute | `"4"` |
| `{from: child.<key>}` | The text of the mention's child with that key | `"05/12/2025"` |
| `{from: context.<name>}` | A field of the `ClinicalNote` | `person_id` |
| `{from: parent.row_id}` | On a child entity: the id of the row built from its parent mention (see [Rows from child mentions](#rows-from-child-mentions)) | `65537` |
| `{from: ancestor.row_id}` | On a child entity: the id of the row of its nearest ancestor with an `omop` block (see [Deeper hierarchies](#deeper-hierarchies)) | `65537` |
| `{value: <constant>}` | A fixed value | `32858` |
| `{concept: "<VOCABULARY>:<code>"}` | The concept id of a code | `"LOINC:29463-7"` |

A **list** of sources is tried in order, and the first that gives a value wins. The ECOG
definition uses this for the date: the assessment date if the note states a full one,
else the note date:

```yaml
      measurement_date:
        - {from: child.assessment_date, as: date}
        - {from: context.note_date}
```

### Options

| Option | Use with | Effect |
|---|---|---|
| `as: int`, `float`, `str` or `date` | `from:` | Convert the text. Dates are read from text such as `"05/12/2025"` or `"March 2024"`; decimal commas (`"11,2"`) are accepted |
| `as: days` | `from:` | Read a duration as a number of days: `"7 days"`, `"x7d"`, `"2 weeks"`, `"1 month"` (30 days), `"14 dias"` |
| `period_start: <column>` | `as: days`, or an integer `value:` | Store the last day of a period of N days starting on that column's date: the date + N - 1. The column must be mapped before this one |
| `when: {attribute.<key>: [<label>, ...]}` | any source | Use the source only when the attribute has one of these labels; otherwise try the next source |
| `concepts: {<label>: "<VOCABULARY>:<code>"}` | `from: attribute.<key>` | Store the concept of the chosen label instead of the label |
| `maps_to: true` | `concept:` or `concepts:` | Store the standard concept the code maps to |
| `lookup: <VOCABULARY>` | `from:` | Find the text as a code of that vocabulary, e.g. units in UCUM |
| `map: {...}` | `from:` | Code the text with the terminology mapper (see [below](#coding-text-with-the-terminology-mapper)) |

The table's id column (`measurement_id`, `observation_id`) is generated, numbered from
`id_start` (default 1). A child's text is used from its parent with
`from: child.<key>`; a child can also have an `omop` block of its own (see
[Rows from child mentions](#rows-from-child-mentions)).

### Fixed codes, standard concepts and domains

Write codes as `VOCABULARY:code`, as they appear in the vocabulary, rather than as
concept ids, so the file stays readable. They are looked up when the builder is
created, and these fail before any model call:

- a code that is not in the vocabulary;
- a non-standard concept in a `*_concept_id` column. Add `maps_to: true` to use the
  standard concept it maps to;
- a concept of a domain the column does not accept, e.g. a Condition concept in
  `measurement_concept_id`;
- `maps_to: true` on a code without exactly one standard mapping.

`*_source_concept_id` columns keep the code as written, standard or not, as the CDM
asks. The ECOG definition shows why both exist:

```yaml
      measurement_concept_id: {concept: "SNOMED:423740007", maps_to: true}
      measurement_source_concept_id: {concept: "SNOMED:423740007"}
```

SNOMED 423740007 *ECOG performance status* is not standard; it maps to LOINC 89247-1
*ECOG Performance Status score*, which goes to `measurement_concept_id`, while the
SNOMED concept is kept in `measurement_source_concept_id`.

!!! note "Standard, from any vocabulary"
    A `*_concept_id` column needs a **standard** concept of the right domain. Its
    vocabulary does not matter: SNOMED, LOINC, RxNorm or any other. The rule applies to
    every source: fixed codes and label maps are checked when the builder is created,
    and a `map` or `lookup` that finds only a non-standard concept stores `0` and
    reports `unmapped`.

### Code lookups

`lookup: <VOCABULARY>` finds the extracted text as a code of a vocabulary. It suits
units: `"g/dL"` is the UCUM code of *gram per deciliter*. An exact match wins; otherwise
a single standard concept matching while ignoring case is used (`"mg/dl"` → `mg/dL`).
Texts that are not codes, such as `"lb"` or `"x10^3/uL"`, are reported as `unmapped`.

---

## Coding text with the terminology mapper

Fixed codes and lookups cover values that never change or are already codes. Text
whose concept depends on what the note says, such as a lab test name or a diagnosis,
uses a `map` source:

```yaml
      measurement_concept_id:
        from: text
        map: {}          # any standard concept of the column's domain (Measurement)
```

The YAML says **what** to code; your code chooses **how**, with `coder=`: a configured
`TerminologyMapper`, the concept search agent (`AgenticCoder`), or a coder of your own.
How to choose between them, review their choices, and keep their results across runs
is in [Coding extracted text](coding_text.md).

---

## Rows from child mentions

Some details are rows of their own in the CDM, linked to the row they describe: the
side of a cancer is an `observation` of its `condition_occurrence`, a tumour marker a
`measurement` of it. Extract them as children of the main mention, and give the child
an `omop` block too. Each child mention then becomes a row of its own table, built
next to its parent's row, and `{from: parent.row_id}` gives the id of the parent's row.
In CDM 5.4, `observation` and `measurement` store it in their event columns:

| Table | Id of the linked row | Which field that id is |
|---|---|---|
| `observation` | `observation_event_id` | `obs_event_field_concept_id` |
| `measurement` | `measurement_event_id` | `meas_event_field_concept_id` |

The field is a concept of the CDM vocabulary named after the parent's primary key:

| Parent table | Field concept (CDM 5.x) |
|---|---|
| `condition_occurrence` | `1147127` *condition_occurrence.condition_occurrence_id* |
| `drug_exposure` | `1147094` *drug_exposure.drug_exposure_id* |
| `device_exposure` | `1147115` *device_exposure.device_exposure_id* |
| `measurement` | `1147138` *measurement.measurement_id* |
| `observation` | `1147165` *observation.observation_id* |

The laterality of a cancer diagnosis:

```yaml
- name: Cancer diagnosis
  key: cancer_diagnosis
  definition: A diagnosis of cancer, e.g. "breast carcinoma".
  omop:
    table: condition_occurrence
    fields:
      person_id: {from: context.person_id}
      condition_concept_id: {from: text, map: {}}
      condition_start_date: {from: context.note_date}
      condition_type_concept_id: {value: 32858}               # NLP
      condition_source_value: {from: text}

- name: Cancer laterality
  key: cancer_laterality
  definition: The side of the body of a cancer, e.g. "left breast" or "bilateral".
  has_parent: true
  parent_key: cancer_diagnosis
  attributes:
    - key: laterality
      description: The side of the cancer.
      required: true
      labels:
        - {value: left, description: Left side.}
        - {value: right, description: Right side.}
        - {value: bilateral, description: Both sides.}
  omop:
    table: observation
    fields:
      person_id: {from: context.person_id}
      observation_concept_id: {concept: "SNOMED:182353008"}   # Side
      observation_date: {from: context.note_date}
      observation_type_concept_id: {value: 32858}             # NLP
      value_as_concept_id:
        from: attribute.laterality
        concepts:
          left: "SNOMED:7771000"
          right: "SNOMED:24028007"
          bilateral: "SNOMED:51440002"
      value_source_value: {from: text}
      observation_event_id: {from: parent.row_id}
      obs_event_field_concept_id: {value: 1147127}            # condition_occurrence.condition_occurrence_id
```

"Breast carcinoma on the left" gives a `condition_occurrence` row and an `observation`
row whose `observation_event_id` is that row's `condition_occurrence_id`:

| condition_occurrence_id | condition_source_value |
|---|---|
| 1 | Breast carcinoma |

| observation_id | observation_concept_id | value_as_concept_id | observation_event_id | obs_event_field_concept_id |
|---|---|---|---|---|
| 1 | 4112563 *Side* | 4300877 *Left* | 1 | 1147127 |

When a note has two cancers, each side points at its own diagnosis.

- **One row per child mention and parent.** A child mention with two parents, e.g. one
  side for two tumours, gets a row under each, linked to each parent's row.
- **Row ids.** Parents' rows are built before their children's, so the link is the
  id the parent's row actually gets, with `row_ids="sequential"` or `"note"`. With
  note row ids, top-level mentions keep their numbers (`n` = 1 for the first) and
  child mentions are numbered after them, so adding a child's `omop` block changes no
  existing id.
- **Checked when loaded.** `parent.row_id` needs a child entity whose parent has an
  `omop` block. A link in `observation_event_id` or `measurement_event_id` needs its
  field column, and a field concept of another table, or the CDM 6.0 concept of the
  right one (`1147663` for `condition_occurrence`), fails. Other field concepts are
  checked by name in the vocabulary when the builder is created.
- **Provenance.** A child's row points at the child's own words (`_entity_id`,
  `_text`, `_start`, `_end`). Its issues and coded texts carry its own row id, and a
  coded child text is given its parent's text as context.
- The parent can still read the child with `from: child.<key>`, e.g. to put a
  pre-coordinated concept in the condition row as well.

### Deeper hierarchies

A child's `omop` block works at any depth, and `parent.row_id` is always the row of
the **immediate** parent: a grandchild with its own row can link to its parent's row,
itself a child's row. When the parent has no row, use `{from: ancestor.row_id}`: the
row of the nearest ancestor entity that has an `omop` block. Receptor results measured
on a tumour focus, linked to the diagnosis:

```yaml
- name: Cancer lesion
  key: cancer_lesion
  definition: A tumour focus or tested specimen of a cancer, e.g. "left breast lesion".
  has_parent: true
  parent_key: cancer_diagnosis          # no omop block: the lesion has no row

- name: Cancer biomarker
  key: cancer_biomarker
  definition: A receptor result of a lesion, e.g. "ER positive".
  has_parent: true
  parent_key: cancer_lesion
  attributes: [...]
  omop:
    table: measurement
    fields:
      ...
      measurement_event_id: {from: ancestor.row_id}         # the cancer_diagnosis row
      meas_event_field_concept_id: {value: 1147127}         # condition_occurrence.condition_occurrence_id
```

Which entity an `ancestor.row_id` reads is known from the definitions, so the checks
are the same as for `parent.row_id`: some ancestor must have an `omop` block, and the
field concept must name that ancestor's table. `parent.row_id` under a parent without
a row fails and suggests `ancestor.row_id`.

---

## The observation table

The `observation` table holds facts that are not measurements, conditions, procedures,
drugs or devices: smoking, family history, social and lifestyle facts. Each row pairs
an `observation_concept_id` (what was observed) with a value: a concept, a number, a
text or a date.

Several definitions can run together, so each note is sent to the model only once:

```python
import asyncio

from aatm.omop import ClinicalNote, OmopExtractionPipeline
from aatm.selectors import OpenAILLMSelector
from aatm.terminology_mapper import TerminologyMapper

mapper = TerminologyMapper(retriever="text-embedding-3-small", selector=OpenAILLMSelector("gpt-5-mini"))
mapper.retriever.top_k = 30

pipeline = OmopExtractionPipeline(
    ["smoking_status", "family_history", "medical_history"],  # names, YAML paths, or both
    model_id="openai/gpt-5-mini",
    coder=mapper,  # family_history and medical_history code conditions with it
)
notes = [
    ClinicalNote(
        text=(
            "Former smoker, 30 pack-years. Mother had breast cancer at 45. "
            "History of appendicitis."
        ),
        person_id=20,
        note_date="2025-06-01",
    ),
]
tables = asyncio.run(pipeline(notes))
tables["observation"]
```

A typical result (concept names added in italics):

| observation_id | observation_concept_id | observation_source_value | value_as_number | value_as_concept_id | value_source_value | qualifier_concept_id | unit_concept_id |
|---|---|---|---|---|---|---|---|
| 1 | 43054909 *Tobacco smoking status* | Former smoker | | 45883458 *Former smoker* | former | | |
| 2 | 3003421 *Cigarettes smoked total (pack per year)* | 30 pack-years | 30.0 | | 30 | | 0 |
| 3 | 4167217 *Family history of clinical finding* | breast cancer | | 4112853 *Malignant tumor of breast* | breast cancer | 4248584 *Mother* | |
| 4 | 3002660 *History of Past illness Narrative* | appendicitis | | 440448 *Appendicitis* | appendicitis | | |

**`smoking_status`** gives up to two rows per mention:

- *Smoking status*, with the status as a concept in `value_as_concept_id`: never,
  former, current every day, current some day, or current without a frequency.
  "Non-smoker" or "denies smoking" do not say whether the patient ever smoked, so they
  get the label `not_current`, stored as `0` and reported as `unmapped_label`.
- *Pack-years*, with the number in `value_as_number`. UCUM has no code for pack-years,
  so `unit_concept_id` is `0` and `unit_source_value` is `"pack-years"`.

**`family_history`** follows the CDM convention for family history:
`observation_concept_id` is *Family history of clinical finding*, `value_as_concept_id`
is the condition, coded by the mapper, and `qualifier_concept_id` is the relative
(*Mother*, *Sister*...). The CDM has no column for the relative, so that last choice is
a convention of this definition; `qualifier_source_value` keeps the label.

**`medical_history`** takes the patient's past conditions, which the CDM keeps out of
`condition_occurrence`: "history of appendicitis", "h/o stroke, no sequelae",
"hepatitis C, treated and cured". `observation_concept_id` is LOINC 11348-0 *History of
Past illness Narrative* and `value_as_concept_id` is the condition, coded by the mapper,
as for family history. Conditions the patient still has, even when listed under past
medical history ("PMH: hypertension"), go to `condition_occurrence`, and past surgeries
("s/p appendectomy") are not extracted. When the past condition happened is not
captured: `observation_date` is the note date.

!!! note "Why LOINC 11348-0"
    SNOMED *History of clinical finding in subject* is not a standard concept. The
    vocabulary maps precoordinated SNOMED concepts such as *History of myocardial
    infarction* to the condition with *Maps to value*. Their *Maps to* target is in
    the OMOP Extension vocabulary, which the other predefined definitions do not need.
    To use a different concept, copy `medical_history.yaml` and change
    `observation_concept_id`.

!!! note "Which concepts the observation table accepts"
    The CDM sends Condition, Procedure, Drug, Measurement, Device and Specimen concepts
    to their own tables, so `observation_concept_id` rejects them. `value_as_concept_id`
    accepts any domain: for family history it holds a condition.

When you combine definitions, every entity key must be unique. A clash fails with a
message naming the files:

```text
Entity keys must be unique across the combined definitions, since the model's output is matched to definitions by key:
  - key 'smoking_status' is defined in predefined 'smoking_status' and definitions/alcohol_use.yaml
List each file once, and rename keys that clash in your own files.
```

---

## The condition_occurrence table

The `condition_occurrence` table holds the patient's diagnoses, problems, signs and
symptoms. Each row is one mention of a condition, with its standard concept, its dates
and a status.

```python
import asyncio

from aatm.omop import ClinicalNote, OmopExtractionPipeline
from aatm.selectors import OpenAILLMSelector
from aatm.terminology_mapper import TerminologyMapper

mapper = TerminologyMapper(retriever="text-embedding-3-small", selector=OpenAILLMSelector("gpt-5-mini"))
mapper.retriever.top_k = 30

pipeline = OmopExtractionPipeline(
    "condition_occurrence",
    model_id="openai/gpt-5-mini",
    coder=mapper,  # codes condition names
)
notes = [
    ClinicalNote(
        text=(
            "Type 2 diabetes since 2019. Probable community-acquired pneumonia. "
            "History of appendicitis. Rule out PE. Denies chest pain. "
            "Mother had breast cancer."
        ),
        person_id=20,
        note_date="2025-06-01",
    ),
]
tables = asyncio.run(pipeline(notes))
tables["condition_occurrence"]
```

A run with `gpt-5-mini` gave two rows (concept names added in italics):

| condition_occurrence_id | condition_concept_id | condition_source_value | condition_start_date | condition_status_concept_id | condition_status_source_value | condition_type_concept_id |
|---|---|---|---|---|---|---|
| 1 | 201826 *Type 2 diabetes mellitus* | Type 2 diabetes | 2019-01-01 | 32893 *Confirmed diagnosis* | confirmed | 32858 *NLP* |
| 2 | 4293463 *Community acquired pneumonia* | community-acquired pneumonia | 2025-06-01 | 32899 *Preliminary diagnosis* | preliminary | 32858 *NLP* |

The only issue is `imputed_date_parts` on row 1: "2019" has no month or day and is
read as 2019-01-01.

**What is not a row.** The definition follows the
[CDM conventions for this table](https://ohdsi.github.io/CommonDataModel/cdm55.html#condition_occurrence),
so the other four conditions of the note are left out:

| In the note | Why it is not here |
|---|---|
| "History of appendicitis" | Past diagnoses belong in `observation`, says the CDM: add `medical_history` to the list of definitions to keep it. Long-standing conditions the patient still has, e.g. "PMH: hypertension", are kept. |
| "Rule out PE" | Rule-out and "question of" diagnoses are not recorded in this table. |
| "Denies chest pain" | Negated. |
| "Mother had breast cancer" | Family history belongs in `observation`: add `family_history` to the list of definitions to keep it. |

**Status.** Each condition gets a required `status` label, stored in
`condition_status_concept_id`:

| Label | Means | Concept |
|---|---|---|
| `confirmed` | Stated as a fact, e.g. "hypertension", "diagnosed with asthma in 2010" | 32893 *Confirmed diagnosis* |
| `preliminary` | A likely working diagnosis, e.g. "probable pneumonia", "presumed sepsis" | 32899 *Preliminary diagnosis* |

The CDM's own examples of a status are the point in the visit when the diagnosis was
given (admitting, principal, secondary diagnosis). Notes rarely say that, so it is not
extracted.

**Dates.** `condition_start_date` is the first that applies:

1. the start date the note gives for that condition ("since 2019" → 2019-01-01,
   reported as `imputed_date_parts`);
2. the note date. The condition is known to be present then, but may have started much
   earlier, so read these start dates as "recorded on" rather than "onset".

When the note gives only an end date before the note date ("pneumonia, resolved
2024-04-10"), that date is used for both start and end, as the CDM allows for a single
date, and reported as `single_date`.

The CDM notes that most sources have no condition start date, and records most
conditions as snapshots without an end date. `condition_end_date` is the end date the
note gives, e.g. for an episode in a discharge summary ("pneumonia from 03/01/2025 to
03/10/2025"). An end date before the start date is left empty and reported as
`invalid_value`.

!!! note "Which concepts the condition_occurrence table accepts"
    `condition_concept_id` takes standard concepts of the Condition domain only. The
    mapper searches that domain, and a concept of another domain, e.g. a procedure, is
    stored but reported as `domain_mismatch`. Check the coded conditions with
    `tables.mappings_dataframe()`.

## The drug_exposure table

The `drug_exposure` table holds the drugs a patient is prescribed, is given or takes:
medicines, vaccines and biologics. Each row is one mention of a drug, with its standard
concept, its dates, the route and the dosing instructions. The predefined definition
follows the [CDM conventions for this table](https://ohdsi.github.io/CommonDataModel/cdm55.html#drug_exposure)
and the [THEMIS conventions for drug_exposure](https://ohdsi.github.io/Themis/drug_exposure.html).

```python
import asyncio

from aatm.omop import ClinicalNote, OmopExtractionPipeline
from aatm.selectors import OpenAILLMSelector
from aatm.terminology_mapper import TerminologyMapper

mapper = TerminologyMapper(retriever="text-embedding-3-small", selector=OpenAILLMSelector("gpt-5-mini"))
mapper.retriever.top_k = 30

pipeline = OmopExtractionPipeline(
    "drug_exposure",
    model_id="openai/gpt-5-mini",
    coder=mapper,  # codes drug names
)
notes = [
    ClinicalNote(
        text=(
            "Home meds: lisinopril 10 mg PO daily since 2020, metformin 500 mg tablet BID.\n"
            "Ceftriaxone 1 g IV given in the ED.\n"
            "Plan: start amoxicillin 875 mg PO BID for 7 days. Consider a statin.\n"
            "Allergic to penicillin. Not on anticoagulation."
        ),
        person_id=30,
        note_date="2025-06-01",
        visit_occurrence_id=900,
        provider_id=12,
    ),
]
tables = asyncio.run(pipeline(notes))
tables["drug_exposure"]
```

A run with `gpt-5-mini` gave four rows (concept names added in italics; `drug_type_concept_id`
is 32858 *NLP* in every row):

| drug_exposure_id | drug_concept_id | drug_source_value | start | end | route_concept_id | sig | visit_occurrence_id | provider_id |
|---|---|---|---|---|---|---|---|---|
| 1 | 1308304 *lisinopril 10 MG* | lisinopril 10 mg | 2020-01-01 | 2025-06-01 | 4132161 *Oral* | | | |
| 2 | 40164929 *metformin hydrochloride 500 MG Oral Tablet* | metformin 500 mg tablet | 2025-06-01 | 2025-06-01 | | | | |
| 3 | 46287328 *ceftriaxone 1000 MG Injection* | Ceftriaxone 1 g | 2025-06-01 | 2025-06-01 | 4171047 *Intravenous* | | 900 | 12 |
| 4 | 19083494 *amoxicillin 875 MG* | amoxicillin 875 mg | 2025-06-01 | 2025-06-07 | 4132161 *Oral* | 875 mg PO BID for 7 days | 900 | 12 |

"Consider a statin" is only considered, the penicillin is an allergy and
anticoagulation is negated, so none of them is a row. Drug classes such as
"antihypertensives" are left out too: the CDM would store them with
`drug_concept_id = 0`.

**Kind.** Each drug gets a required `kind` label, which decides the end date and the
visit:

| Label | Means | Visit and provider |
|---|---|---|
| `administered` | Given to the patient, e.g. "ceftriaxone 1 g IV given in the ED" | From the note |
| `prescribed` | Started, prescribed or changed in this note, e.g. "start amoxicillin" | From the note |
| `taking` | On the patient's medication list, or reported use | Left empty: the CDM fills the visit only when the exposure was started in it |

**Dates.** `drug_exposure_start_date` is the start date the note gives, else the note
date. `drug_exposure_end_date` is required by the CDM; when the note gives none, it is
inferred as THEMIS ratified:

1. the end date the note gives ("until 06/10/2025"), also kept in `verbatim_end_date`;
2. the start date + the planned duration - 1 day ("for 7 days" → 2025-06-07);
3. for a `prescribed` drug, the start date + 29 days;
4. for a `taking` drug, the note date: the last date it is known to be taken. THEMIS has
   no rule for medication lists, so this is a convention of this definition;
5. for an `administered` drug, the start date.

When the note gives only a stop date before the note date ("aspirin stopped on
05/01/2025"), that date is used for both start and end and reported as `single_date`,
rather than a start after the stop.

**Route.** The optional `route` label (`oral`, `intravenous`, `subcutaneous`,
`inhaled`, ...) is stored as its standard SNOMED route concept in `route_concept_id`.

**Not filled.** The CDM fills `days_supply` only from a verbatim days supply, never
from other fields, so a duration in a note does not go there. `quantity`, `refills`,
`stop_reason` and `lot_number` are left empty, and `dose_unit_source_value` is a legacy
column the CDM plans to deprecate.

!!! note "Check the coded drugs"
    `drug_concept_id` takes standard concepts of the Drug domain. The CDM prefers the
    most detailed concept the source supports, such as a clinical drug, over an
    ingredient, so the mention keeps the strength and dose form. A name without detail
    can be coded too specifically: in one run "Influenza vaccine" was coded as one
    seasonal formulation, with a score of 0.41. Review low scores with
    `tables.mappings_dataframe()`.

## The device_exposure table

The `device_exposure` table holds the medical devices a patient has or is given:
implants (pacemakers, stents, artificial joints), equipment and supplies (crutches,
catheters, insulin pumps, CPAP) and materials such as sutures. Each row is one mention
of a device, with its standard concept, its dates and the number of devices. The
predefined definition follows the
[CDM conventions for this table](https://ohdsi.github.io/CommonDataModel/cdm55.html#device_exposure);
THEMIS has no device conventions.

```python
import asyncio

from aatm.omop import ClinicalNote, OmopExtractionPipeline
from aatm.selectors import OpenAILLMSelector
from aatm.terminology_mapper import TerminologyMapper

mapper = TerminologyMapper(retriever="text-embedding-3-small", selector=OpenAILLMSelector("gpt-5-mini"))
mapper.retriever.top_k = 30

pipeline = OmopExtractionPipeline(
    "device_exposure",
    model_id="openai/gpt-5-mini",
    coder=mapper,  # codes device names
)
notes = [
    ClinicalNote(
        text=(
            "s/p PCI with 2 drug-eluting stents in 2021. Dual-chamber pacemaker since 2019.\n"
            "Foley catheter inserted today for retention. Walks with crutches.\n"
            "No indwelling lines. Candidate for ICD. Nicotine patch 21 mg daily."
        ),
        person_id=40,
        note_date="2025-06-01",
        visit_occurrence_id=950,
        provider_id=14,
    ),
]
tables = asyncio.run(pipeline(notes))
tables["device_exposure"]
```

A run with `gpt-5-mini` gave four rows (concept names added in italics;
`device_type_concept_id` is 32858 *NLP* in every row):

| device_exposure_id | device_concept_id | device_source_value | start | end | quantity | visit_occurrence_id | provider_id |
|---|---|---|---|---|---|---|---|
| 1 | 4131681 *Drug eluting stent* | drug-eluting stents | 2021-01-01 | | 2 | | |
| 2 | 40481477 *Dual chamber pulse generator, device* | Dual-chamber pacemaker | 2019-01-01 | | 1 | | |
| 3 | 40625746 *Foley catheter* | Foley catheter | 2025-06-01 | | 1 | 950 | 14 |
| 4 | 4251933 *Crutch* | crutches | 2025-06-01 | | 1 | | |

The PCI is a procedure, the action of placing the stents: only the stents are a
device. "No indwelling lines" is negated, the ICD is only considered, and the nicotine
patch is a drug, which belongs in `drug_exposure`. So none of them is a row.

**Kind.** Each device gets a required `kind` label:

| Label | Means | Visit and provider |
|---|---|---|
| `placed` | Implanted, inserted, applied, prescribed or supplied in this encounter, e.g. "Foley catheter inserted today" | From the note |
| `existing` | The patient already has or uses it, e.g. "has a pacemaker", "walks with crutches" | Left empty: the CDM fills the visit only when the exposure was started in it |

**Dates.** `device_exposure_start_date` is the date the note gives (e.g. the implant
date, "since 2019" → 2019-01-01, reported as `imputed_date_parts`), else the note date.
Unlike `drug_exposure`, the end date is optional, and the CDM fills it only when the
source gives it, so it is never inferred. When the note gives only a removal date
("PICC line removed on 05/20/2025"), it is used for both dates and reported as
`single_date`.

**Quantity.** The number the note gives ("2 drug-eluting stents"), else 1: the CDM
stores 1 when a device exposure exists without a quantity.

**Not filled.** `unique_device_id` and `production_id` (the UDI, rarely written in
notes), the unit columns, which the CDM leaves NULL when the source has no unit, and
the datetime columns.

!!! note "Check the coded devices"
    `device_concept_id` takes standard concepts of the Device domain. Device names in
    notes are often short ("CPAP", "brace"), and mapper scores were low even for right
    answers in our runs, e.g. "left knee brace" → *Knee orthosis* at 0.31. Review them
    with `tables.mappings_dataframe()` before setting a `min_score`.

---

## Processing large datasets

`await pipeline(notes)` holds every note and row in memory, and a failure partway
loses the model calls already made. That is right for a few hundred notes. For a full
dataset, use `pipeline.run(source, output_dir)` or `aatm omop run`: they read the
notes in chunks, write Parquet files as they go, and resume where they stopped. See
[Processing large datasets](large_datasets.md), and
[Tuning large OMOP runs](tuning_omop_runs.md) for the settings that matter.

---

## Troubleshooting

| You see | Why | Fix |
|---|---|---|
| `OMOP vocabulary database not found: .aatm/omop.db. Run aatm init to build it.` | The vocabulary database is missing, or the script runs from another folder | Run `aatm init`, or pass `vocabulary="path/to/omop.db"` |
| `Concepts not found in the vocabulary: ['LOINC:29463-8']` | A typo in a code, or that vocabulary was not downloaded from Athena | Check the code on Athena and that its vocabulary was included in `aatm init` |
| `... is not a standard concept. Add 'maps_to: true' to use the standard concept it maps to` | A `*_concept_id` column got a non-standard code | Add `maps_to: true`, or use the standard concept's code |
| `Table 'measurement' has no column 'value_as_numbr'` | A typo in a column name | Use the column names of the [CDM table](https://ohdsi.github.io/CommonDataModel/cdm55.html) |
| `'from: parent.row_id' needs a row for the parent, but 'cancer_diagnosis' has no 'omop' block` | A child links to its parent's row, but the parent makes none | Add an `omop` block to the parent, link to a higher row with `from: ancestor.row_id`, or drop the link |
| `'observation_event_id' links to the parent's condition_occurrence row, so 'obs_event_field_concept_id' must say which field it is` | The field column of the link is missing | Add the value the message gives, e.g. `{value: 1147127}` |
| `1147663 is the CDM 6.0 concept of condition_occurrence.condition_occurrence_id` | A field concept of CDM 6.0 | Use the CDM 5.x concept the message gives |
| `'weight_val' is not a child entity of 'body_weight'` | `from: child.<key>` names an entity that is not a child of this one | Use the child's `key`, and check its `parent_key` |
| `... uses 'map', so the builder needs a coder` | The definition codes text, but no coder was given | Pass `coder=TerminologyMapper(...)` or `coder=AgenticCoder(...)` |
| `coder must be a TerminologyMapper or a TextCoder ..., got ...` | `coder=` got something else, e.g. a retriever or a model name | Pass a `TerminologyMapper` built with that retriever, or a [coder](coding_text.md#writing-your-own-coder) |
| `DeprecationWarning: mapper= is deprecated` | Code written for an earlier version | Rename `mapper=` to `coder=` |
| `OmopExtractionPipeline got unknown extractor argument(s) ...` | A misspelt keyword, e.g. `max_concurency` | Use one of the valid names the message lists |
| `... configure the default SimpleLLMExtractor, so they would be ignored with extractor=...` | Extractor settings given together with your own extractor | Set them on your extractor |
| `SyntaxError: 'await' outside function` | `await` used in a script | Use `asyncio.run(pipeline(notes))`, or run it in a notebook |
| `No vector database for 'text-embedding-3-large' (...). Built and ready: ...` | `retriever` names an embedding model whose search index was not built (or is empty) | Use a model the message lists as built, leave `retriever` out to use the one `aatm init` built, or build it with the `aatm init` command shown |
| `Several vector databases are built and none is recorded in .aatm/config.yaml` | No `retriever` was given, and indexes built before `.aatm/config.yaml` existed leave the choice open | Pass `retriever="<model>"`, or run `aatm init --embedding-model <model>` and choose Skip to record it |
| `No vector database is built in local mode, so there is no retriever to default to` | `aatm init` has not built a search index here, or `AATM_VECTOR_DB` points to another vector database | Run `aatm init`, or set `AATM_VECTOR_DB` to where the index lives |
| `... has no cache_identity(): pass identity=...` | `cache=` was given with a custom coder that does not describe itself | Add a `cache_identity()` method, or wrap it in `CachedCoder(coder, cache, identity=...)` |
| `Coding cache ...: the vocabulary or search index of this coder changed since N results were cached` | The vocabulary database or index was rebuilt; the old results are no longer used | Nothing is wrong; run the `aatm cache clear --coder ...` it shows to free their space |
| `Coding cache ...: changes to the content of ... cannot be detected` | A retriever whose data the cache cannot fingerprint | After rebuilding its index, run `aatm cache clear` |
| `trace` shows `error: ...` and `budget_exhausted` in `usage` | The agent ran out of tool calls before an answer | Raise `max_tool_calls`, or use a stronger model |
| `Every note needs a note_id in a chunked run` | `pipeline.run` was given notes without ids | Add a unique `note_id` to every note, e.g. from the `note` table |
| `The omop mappings changed since tables were written to ...` | An `omop` block was edited after a run wrote tables to that folder | `await pipeline.rebuild(output_dir)`, then run again |
| `... holds results extracted with other entity definitions or another extractor` | The definitions (other than `omop`) or the model differ from the folder's run | Use a new output folder |

---

## Current limits

- Only the `measurement`, `observation`, `condition_occurrence`, `drug_exposure` and
  `device_exposure` tables are supported so far.
- `drug_exposure` end dates are not inferred from the quantity and daily dose (the
  second THEMIS rule), and mail-order prescriptions are not told apart from others.
- `condition_start_date` falls back to the note date when the note gives no date, which
  is later than the real onset of long-standing conditions.
- With the plain mapper, `map` searches with the extracted text alone: a unit such as
  mg/dL, which hints at a serum test, is only used by the
  [agent](coding_text.md#searching-with-an-agent).
- Mapper scores are not comparable across retrievers and selectors. The agent's score
  is a self-reported confidence level, not calibrated yet.
- Units written outside UCUM ("lb", "x10^3/uL", "mEq/L") are not converted before the
  lookup.
- Relative dates ("on admission", "after cycle 2") are not resolved: the next source,
  usually the note date, is used and the issue is reported.
