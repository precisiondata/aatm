"""Retrieval quality of the real EmbeddingGemma model over the real ICD-10-CM names.

Opt-in: set ``AATM_RETRIEVAL_TESTS=1``. Needs the vocabulary database
``aatm init`` builds (``.aatm/omop.db``, with ICD10CM), the model and, to run in
a minute or two, a CUDA GPU. The names are embedded in memory, so no vector
database is needed, and an exact search ranks them.
"""

import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch

from aatm.embedding_functions import GemmaEmbeddingFunction, GemmaEmbeddingModels

LOCAL_DB = Path(".aatm/omop.db")

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("AATM_RETRIEVAL_TESTS") != "1",
        reason="set AATM_RETRIEVAL_TESTS=1 to run retrieval tests with real models",
    ),
    pytest.mark.skipif(
        not LOCAL_DB.exists(), reason="local OMOP vocabulary database not built"
    ),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


@pytest.fixture(scope="module")
def icd10cm_index():
    with sqlite3.connect(LOCAL_DB) as connection:
        rows = connection.execute(
            "SELECT concept_code, concept_name FROM concept "
            "WHERE vocabulary_id = 'ICD10CM' AND invalid_reason IS NULL"
        ).fetchall()
    codes = [code for code, _ in rows]
    function = GemmaEmbeddingFunction(
        model=GemmaEmbeddingModels.EMBEDDING_GEMMA_300M.value,
        max_batch_tokens=65536,
    )
    names = np.asarray(function([name for _, name in rows]), dtype=np.float32)
    names /= np.linalg.norm(names, axis=1, keepdims=True)
    return function, codes, names


def top_codes(icd10cm_index, query: str, k: int) -> list[str]:
    function, codes, names = icd10cm_index
    vector = np.asarray(function.embed_query([query])[0], dtype=np.float32)
    vector /= np.linalg.norm(vector)
    return [codes[i] for i in np.argsort(-(names @ vector))[:k]]


def test_hypertension_finds_essential_hypertension(icd10cm_index):
    # Without the query and document prompts, I10 was not among the top 30 (#125).
    assert "I10" in top_codes(icd10cm_index, "Hypertension", k=10)
