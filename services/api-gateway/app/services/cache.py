import hashlib
import json
import time
from typing import Any


class TTLCache:
    """In-process exact-match response cache with expiry and a size bound."""

    def __init__(self, max_entries: int = 1000) -> None:
        self.max_entries = max_entries
        self.store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        entry = self.store.get(key)
        if entry is None:
            return None

        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self.store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        if key not in self.store and len(self.store) >= self.max_entries:
            # dicts keep insertion order, so this evicts the oldest entry.
            self.store.pop(next(iter(self.store)))
        self.store[key] = (time.monotonic() + ttl_seconds, value)

    @staticmethod
    def make_key(namespace: str, payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return f"{namespace}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


gateway_cache = TTLCache()
