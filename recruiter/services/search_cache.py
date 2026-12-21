"""
Short-lived cache of complete, ranked search results, so paging through a search does not repeat it.

Every /search request used to fetch, evaluate and score every matching resume again just to cut out
one page; for a broad query that is ~8 s per page. The finished, sorted result list of a search is
kept here and later pages are sliced from it.

An entry is reused only while
  - it is younger than TTL_SECONDS, and
  - the collection is unchanged: same document count and same newest `updated_at` (the upload flow
    sets updated_at on every write, the same rule the embedding cache relies on). An upload, edit or
    delete therefore makes the next request search again.
"""
import time
from collections import OrderedDict
from typing import Any, Hashable, List, Optional, Tuple

TTL_SECONDS = 120
MAX_ENTRIES = 32


async def collection_fingerprint(collection) -> Tuple[Any, Any]:
    newest = await collection.find_one({}, {"updated_at": 1, "_id": 0}, sort=[("updated_at", -1)])
    count = await collection.count_documents({})
    return count, (newest or {}).get("updated_at")


class SearchResultCache:
    def __init__(self, ttl: float = TTL_SECONDS, max_entries: int = MAX_ENTRIES):
        self.ttl = ttl
        self.max_entries = max_entries
        self._store: "OrderedDict[Hashable, Tuple[float, Any, List[dict]]]" = OrderedDict()

    def get(self, key: Hashable, fingerprint: Any) -> Optional[List[dict]]:
        entry = self._store.get(key)
        if entry is None:
            return None
        created, fp, results = entry
        if fp != fingerprint or time.monotonic() - created > self.ttl:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return results

    def put(self, key: Hashable, fingerprint: Any, results: List[dict]) -> None:
        self._store[key] = (time.monotonic(), fingerprint, results)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


search_result_cache = SearchResultCache()
