"""Thread-safe TTL + LRU KV Prefix Cache."""

from collections import OrderedDict
import threading
import time
from typing import Callable, Optional


class KVPrefixCache:
    """In-memory byte-bounded and entry-bounded LRU cache with per-entry TTL."""

    def __init__(
        self,
        max_entries: int = 64,
        max_bytes: int = 1024 * 1024,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._clock = clock
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[bytes, float]] = OrderedDict()
        self.total_bytes = 0

    def _is_expired(self, expires_at: float, now: float) -> bool:
        return now >= expires_at

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            val, expires_at = item
            return val

    def put(self, key: str, value: bytes, ttl_s: float = 60.0) -> bool:
        if len(value) > self.max_bytes:
            return False
        now = self._clock()
        expires_at = now + ttl_s
        with self._lock:
            self.evict_expired(now)
            while len(self._store) >= self.max_entries or self.total_bytes + len(value) > self.max_bytes:
                if not self._store:
                    break
                _, (old_val, _) = self._store.popitem(last=False)
                self.total_bytes -= len(old_val)
            self._store[key] = (value, expires_at)
            self.total_bytes += len(value)
            return True

    def evict_expired(self, now: Optional[float] = None) -> int:
        now = self._clock() if now is None else now
        removed = 0
        with self._lock:
            for k, (val, exp) in self._store.items():
                if self._is_expired(exp, now):
                    del self._store[k]
                    removed += 1
        return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
