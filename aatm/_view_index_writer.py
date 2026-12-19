"""Writes the index of a vocabulary view, in a process that only sees the view.

ChromaDB saves the vector index as a dump of memory it allocated and doesn't clear: the
unused part of the file holds whatever the process had there before. Written by the
process that reads the whole vocabulary, the files of a view could hold names the view
leaves out. This script runs on its own, gets the view's records through its standard
input and nothing else, and so has nothing else to leave in the files.

`aatm.vocabulary_views` starts it by its path, so it must not import `aatm`.
"""

import pickle
import sys
from typing import Any, BinaryIO

SYNC_THRESHOLD = 1000
"""Records after which ChromaDB saves the vector index (its own default)."""


def write_index(stream: BinaryIO) -> None:
    """Create a ChromaDB database from pickled messages.

    First the ``path`` of the database, and the ``name`` and ``metadata`` of the
    collection; then batches of records, as the arguments of ``Collection.add``; then
    ``None``.
    """
    import chromadb

    settings = pickle.load(stream)
    client = chromadb.PersistentClient(path=settings["path"])
    most = client.get_max_batch_size()
    collection: Any = None
    waiting: list[dict[str, Any]] = []
    while True:
        batch = pickle.load(stream)
        if batch is not None:
            waiting.append(batch)
        count = sum(len(b["ids"]) for b in waiting)
        if collection is None and (batch is None or count >= SYNC_THRESHOLD):
            # An index smaller than the threshold would not be saved now, but by the
            # process that opens it, with that process's memory. Lower the threshold.
            threshold = max(2, min(SYNC_THRESHOLD, count))
            collection = client.create_collection(
                settings["name"],
                metadata=settings["metadata"],
                configuration={
                    "hnsw": {
                        "sync_threshold": threshold,
                        "batch_size": min(100, threshold),
                    }
                },
                embedding_function=None,
            )
        if collection is not None:
            for records in waiting:
                for start in range(0, len(records["ids"]), most):
                    end = start + most
                    collection.add(**{k: v[start:end] for k, v in records.items()})
                if threshold > count:
                    # ChromaDB's lowest threshold is 2: write a lone record twice.
                    collection.upsert(**records)
            waiting = []
        if batch is None:
            break
    del collection
    if hasattr(client, "close"):
        client.close()


if __name__ == "__main__":
    write_index(sys.stdin.buffer)
