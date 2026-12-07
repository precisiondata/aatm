"""Extract the diagnoses of a clinical note and code them to ICD-10-CM.

1. `SimpleLLMExtractor` extracts the encounter's diagnoses, with the details written
   elsewhere in the note that change their code (laterality, acuity, a complication).
2. `AgenticCoder(standard=False)` codes each diagnosis, in its context, to an
   ICD-10-CM code: the concepts OMOP marks non-standard.
3. The vocabulary database gives the standard concept each code maps to, for an
   OMOP CDM ``condition_concept_id``, next to the billing code.

Needs ICD10CM in the vocabulary database (``aatm init`` with an Athena bundle that
includes it) and an API key for the model. Run from the repository root:

    uv run python examples/icd10cm_coding.py
"""

import asyncio
import sqlite3
from pathlib import Path

import dotenv

from aatm.concept_search import CodingContext
from aatm.data_models.extractors import EntityDefinitions
from aatm.extractors import SimpleLLMExtractor
from aatm.omop import AgenticCoder
from aatm.omop.vocabulary import DEFAULT_VOCABULARY_DB, SqliteConceptLookup

MODEL = "openai/gpt-5-mini"
# Encounter diagnoses as a professional coder reports them (outpatient guidelines).
DEFINITIONS = Path("benchmarks/icd10cm_coding/diagnoses.yaml")

NOTE = """\
CHIEF COMPLAINT: Follow-up of diabetes and knee pain.

HISTORY OF PRESENT ILLNESS: 62-year-old man with type 2 diabetes, on metformin. Home
glucose readings run 250-300. He also reports 3 months of pain in the left knee, worse
on stairs. He twisted his right ankle last week playing tennis; it is getting better.

ASSESSMENT AND PLAN:
1. Type 2 diabetes mellitus, uncontrolled with hyperglycemia. A1c 9.1. Add
   empagliflozin.
2. Primary osteoarthritis of the knee, seen on today's X-ray. Start physical therapy.
3. Ankle sprain, initial encounter. RICE, ibuprofen as needed.
4. Possible sleep apnea: refer for a sleep study.
"""


async def main() -> None:
    dotenv.load_dotenv()

    # 1. Extract the diagnoses and their details.
    extractor = SimpleLLMExtractor(
        model_id=MODEL, entity_definitions=EntityDefinitions.from_yaml(DEFINITIONS)
    )
    (extraction,) = await extractor([NOTE])
    diagnoses = [
        r
        for r in extraction.to_records()
        if r.key == "diagnosis" and r.attributes.get("certainty") != "uncertain"
    ]

    # 2. Code each one to ICD-10-CM, with its details and line of the note.
    contexts = [
        CodingContext(
            text=r.text,
            related={
                f"detail_{n}": d.text
                for n, d in enumerate(r.children.get("diagnosis_detail", []), 1)
            },
            sentence=r.line,
            target="ICD-10-CM code of an outpatient encounter diagnosis",
        )
        for r in diagnoses
    ]
    coder = AgenticCoder(MODEL, standard=False)
    coded = await asyncio.to_thread(
        coder.code,
        [c.text for c in contexts],
        vocabularies=["ICD10CM"],
        contexts=contexts,
    )

    # 3. The standard concept each ICD-10-CM code maps to, for OMOP.
    vocabulary = SqliteConceptLookup(DEFAULT_VOCABULARY_DB)
    maps_to = vocabulary.maps_to(c.concept_id for c in coded if c.concept_id)
    standard = vocabulary.by_id({t for ts in maps_to.values() for t in ts})

    for context, c in zip(contexts, coded):
        print(f"\n{context.text!r}  {dict(context.related) or ''}")
        if c.concept_id is None:
            print(f"  no code ({c.error or c.rationale})")
            continue
        print(f"  ICD10CM {c.concept_code}  {c.concept_name}")
        print(f"  confidence {c.score}, standard={c.standard}: {c.rationale}")
        for target in maps_to.get(c.concept_id, []):
            s = standard[target]
            print(
                f"  maps to {s.vocabulary_id} {s.concept_code} {s.concept_name} ({target})"
            )

    with sqlite3.connect(DEFAULT_VOCABULARY_DB) as con:
        (version,) = con.execute(
            "SELECT vocabulary_version FROM vocabulary WHERE vocabulary_id = 'ICD10CM'"
        ).fetchone()
    print(f"\nCoded with {version}")


if __name__ == "__main__":
    asyncio.run(main())
