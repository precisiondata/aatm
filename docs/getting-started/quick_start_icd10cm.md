# Quick start: ICD-10-CM coding

This page codes clinical text to **ICD-10-CM**, the codes used for billing and in
medical coding benchmarks, in four steps: a few terms, terms with their context, a whole
note, and the OMOP concept behind each code. The same works for **ICD10** (WHO) and
**ICD10PCS**.

**Why a separate page?** OMOP uses *standard* concepts (mostly SNOMED for conditions),
and marks ICD-10-CM codes *non-standard*. Every other workflow in AATM looks for
standard concepts, so asking it for ICD-10-CM finds nothing. `standard=False` tells the
coder to look for the codes of the vocabulary you name instead.

**Before you start:**

1. When you [request the vocabularies on Athena](setup.md#1-request-the-vocabularies-on-athena),
   select **ICD10CM** along with SNOMED, then run `aatm init`. If you already ran it
   without ICD10CM, run it again with a new bundle that includes it.
2. Put your LLM provider's key in `.env` ([Environment variables](env.md)). The examples
   use `openai/gpt-5-mini`; any [model id](env.md) works.

---

## 1. Code a few terms

```python
from aatm.omop import AgenticCoder

coder = AgenticCoder("openai/gpt-5-mini", standard=False)
coded = coder.code(
    ["type 2 diabetes with hyperglycemia", "COPD exacerbation", "left knee osteoarthritis"],
    vocabularies=["ICD10CM"],   # required with standard=False
)
for c in coded:
    print(c.text, "->", c.concept_code, c.concept_name, c.score)
```

```text
type 2 diabetes with hyperglycemia -> E11.65 Type 2 diabetes mellitus with hyperglycemia 0.9
COPD exacerbation -> J44.1 Chronic obstructive pulmonary disease with (acute) exacerbation 0.9
left knee osteoarthritis -> M17.12 Unilateral primary osteoarthritis, left knee 0.6
```

For each text, an LLM agent searches the vocabulary with tools (semantic search, search
by name, code lookup, the code's parents and children) until it finds the code. Each
result is a `CodedText`:

| Field | Example | Meaning |
|---|---|---|
| `concept_code`, `concept_name` | `E11.65`, *Type 2 diabetes mellitus with hyperglycemia* | The ICD-10-CM code |
| `concept_id` | `45605405` | Its OMOP concept id |
| `score` | `0.9` | The agent's confidence: 0.9 high, 0.6 medium, 0.3 low |
| `rationale` | *"...E11.65 is the most specific code"* | Why it chose this code |
| `standard` | `False` | ICD-10-CM concepts are not standard |

The agent is asked for the **most specific** code the text supports. If it picks a
category such as `E11`, it is shown the codes under it and asked again.

## 2. Give the agent the context

Details that change a code (the side, the encounter, a complication) are often written
apart from the diagnosis. Pass them as a `CodingContext`:

```python
from aatm.concept_search import CodingContext

contexts = [
    CodingContext(
        text="ankle sprain",
        related={"side": "right", "encounter": "first visit for this injury"},
        sentence="Ankle sprain after a fall playing tennis last week.",
    )
]
[c] = coder.code([x.text for x in contexts], vocabularies=["ICD10CM"], contexts=contexts)
```

| Input | Code |
|---|---|
| `"ankle sprain"` alone | `S93.409`, *Sprain of unspecified ligament of unspecified ankle* |
| `"ankle sprain"` with the context above | `S93.401A`, *Sprain of unspecified ligament of right ankle, initial encounter* |

Without context the agent rightly chose *unspecified ankle*. Injury codes, though, need
a 7th character for the encounter (`A` initial, `D` subsequent, `S` sequela), so
`S93.409` is not billable on its own. The more of the note you pass, the more specific
the code.

## 3. Code a whole note

In practice the terms come from notes. An entity definition tells the extractor what to
take: the benchmark's `diagnoses.yaml` takes the diagnoses a professional coder would
report for an outpatient visit, leaves out uncertain ones ("possible sleep apnea"), and
takes the details that change a code as children.

```python
import asyncio

from aatm.concept_search import CodingContext
from aatm.data_models.extractors import EntityDefinitions
from aatm.extractors import SimpleLLMExtractor
from aatm.omop import AgenticCoder

NOTE = """ASSESSMENT AND PLAN:
1. Type 2 diabetes mellitus, uncontrolled with hyperglycemia. A1c 9.1.
2. Primary osteoarthritis of the knee. He reports 3 months of pain in the left knee.
3. Ankle sprain, initial encounter. He twisted his right ankle playing tennis.
4. Possible sleep apnea: refer for a sleep study.
"""

extractor = SimpleLLMExtractor(
    model_id="openai/gpt-5-mini",
    entity_definitions=EntityDefinitions.from_yaml("benchmarks/icd10cm_coding/diagnoses.yaml"),
)
(extraction,) = asyncio.run(extractor([NOTE]))
diagnoses = [
    r for r in extraction.to_records()
    if r.key == "diagnosis" and r.attributes.get("certainty") != "uncertain"
]
contexts = [
    CodingContext(
        text=r.text,
        related={f"detail_{n}": d.text for n, d in enumerate(r.children.get("diagnosis_detail", []), 1)},
        sentence=r.line,
    )
    for r in diagnoses
]
coder = AgenticCoder("openai/gpt-5-mini", standard=False)
coded = coder.code([c.text for c in contexts], vocabularies=["ICD10CM"], contexts=contexts)
```

On a longer version of this note
([`examples/icd10cm_coding.py`](https://github.com/precisiondata/aatm/blob/main/examples/icd10cm_coding.py)),
this gives:

| Extracted diagnosis | Details passed with it | Code |
|---|---|---|
| Type 2 diabetes mellitus | "uncontrolled with hyperglycemia", "A1c 9.1" | `E11.65` |
| Primary osteoarthritis of the knee | "3 months of pain in the left knee" | `M17.12` |
| Ankle sprain | "twisted his right ankle", "initial encounter" | `S93.401A` |

*Possible sleep apnea* is not coded: outpatient coding leaves out uncertain diagnoses.
To write a definition of your own, see
[Writing entity definitions](entity_definitions.md).

Coding rules that apply to every text, such as the 7th character of injury codes or Z
codes for history, can go to the agent as `instructions`. They are added to its system
prompt under *Task instructions*, after the built-in text:

```python
coder = AgenticCoder(
    "openai/gpt-5-mini",
    standard=False,
    instructions=Path("coding_rules.md").read_text(),
)
```

Coders with different instructions keep separate cached results.

## 4. The OMOP concept behind each code

To load the same diagnoses into an OMOP CDM, you need the standard concept each code
maps to. The vocabulary database has them:

```python
from aatm.omop.vocabulary import DEFAULT_VOCABULARY_DB, SqliteConceptLookup

vocabulary = SqliteConceptLookup(DEFAULT_VOCABULARY_DB)
maps_to = vocabulary.maps_to(c.concept_id for c in coded if c.concept_id)
standard = vocabulary.by_id({t for ts in maps_to.values() for t in ts})
for c in coded:
    for target in maps_to.get(c.concept_id, []):
        print(c.concept_code, "->", standard[target].concept_name, target)
```

```text
E11.65 -> Type 2 diabetes mellitus 201826
E11.65 -> Hyperglycemia due to type 2 diabetes mellitus 37016349
M17.12 -> Osteoarthritis of knee 4079750
S93.401A -> Sprain of ankle 81151
```

The ICD-10-CM code goes to `condition_source_concept_id`, and the standard concept to
`condition_concept_id`. The mapping can lose detail: *left* and *initial encounter* are
not in the SNOMED concepts. That is why coding straight to ICD-10-CM beats coding to
SNOMED and mapping back.

## 5. Report the vocabulary release

ICD-10-CM codes are added and deleted every year. When you publish results, say which
release you coded with:

```python
import sqlite3

con = sqlite3.connect(".aatm/omop.db")
con.execute("SELECT vocabulary_version FROM vocabulary WHERE vocabulary_id = 'ICD10CM'").fetchone()
# ('ICD10CM FY2027 code descriptions',)
```

---

## When to use it

| You want | Use |
|---|---|
| Billing codes, a coding benchmark, the codes a registry asks for | `standard=False` with `vocabularies=["ICD10CM"]` (or `ICD10`, `ICD10PCS`) |
| OMOP CDM tables for analysis | The default, `standard=True`: see [Quick start: notes to OMOP tables](quick_start_omop.md) |
| Both | Code to ICD-10-CM, then take the standard concepts it maps to (step 4) |

## Troubleshooting

| You see | Fix |
|---|---|
| `Coding to non-standard concepts needs vocabularies, e.g. ['ICD10CM']` | Pass `vocabularies=["ICD10CM"]` |
| Every `concept_id` is `None` | ICD10CM is not in `.aatm/omop.db`. Run `aatm init` again with an Athena bundle that includes it. The query in step 5 returns `None` when it is missing |
| Codes lack detail you know is in the note (side, encounter) | Pass the details and the sentence as a `CodingContext` (step 2) |
| `No vector database for '<model>'` | You passed `retriever="<model>"` for an index that is not built: leave `retriever` out to use the one `aatm init` built, or pass `retriever=False` to search by name and code only |
| An authentication error | Check the provider's key in `.env` ([Environment variables](env.md)) |

**Measured:** on the 120 test encounters of ACI-bench with expert ICD-10-CM codes, this
approach with `gpt-5-mini` reaches an exact-code F1 of 77.6 ± 1.1 over 5 runs. See
`benchmarks/icd10cm_coding`. More detail on what changes with `standard=False`:
[Coding to classification vocabularies](coding_text.md#coding-to-classification-vocabularies).
