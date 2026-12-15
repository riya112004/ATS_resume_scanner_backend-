"""
In-memory cache of resume embedding vectors.

Embeddings are ~55% of every resume document's size, and the search used to pull all of them from
MongoDB on every request. Here each vector is fetched once and reused until the resume changes:
entries are keyed by `_id` and validated against the document's `updated_at`, which the upload
flow sets on every write. New or changed resumes are fetched again automatically.
"""
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

_FETCH_CHUNK = 1000

# value: (updated_at, vector or None, vector norm)
_Entry = Tuple[object, Optional[np.ndarray], float]


class ResumeEmbeddingCache:
    def __init__(self):
        self._store: Dict[object, _Entry] = {}

    def _is_fresh(self, doc: Dict) -> bool:
        entry = self._store.get(doc["_id"])
        return entry is not None and entry[0] == doc.get("updated_at")

    async def ensure(self, collection, docs: Iterable[Dict]) -> None:
        """Loads vectors for any of `docs` that are not cached or whose `updated_at` changed."""
        missing = [d["_id"] for d in docs if not self._is_fresh(d)]
        for i in range(0, len(missing), _FETCH_CHUNK):
            chunk = missing[i:i + _FETCH_CHUNK]
            async for e in collection.find({"_id": {"$in": chunk}}, {"embedding": 1, "updated_at": 1}):
                emb = e.get("embedding")
                if emb:
                    vec = np.array(emb)
                    self._store[e["_id"]] = (e.get("updated_at"), vec, float(np.linalg.norm(vec)))
                else:
                    self._store[e["_id"]] = (e.get("updated_at"), None, 0.0)

    def vector_score(self, doc_id, query_vec: Optional[np.ndarray], query_norm: float) -> float:
        """
        Cosine similarity x 100, rounded to 2 decimals - the same arithmetic as
        RecruiterScoringEngine.calculate_vector_score, so scores are unchanged.
        """
        entry = self._store.get(doc_id)
        if query_vec is None or entry is None or entry[1] is None:
            return 0.0
        denom = query_norm * entry[2]
        if denom == 0:
            return 0.0
        similarity = np.dot(query_vec, entry[1]) / denom
        return float(round(similarity * 100, 2))


resume_embedding_cache = ResumeEmbeddingCache()
