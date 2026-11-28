"""Small, polite client for the public INSPIRE REST API.

Used only to compute ground truth. Responses are cached on disk so a re-run costs INSPIRE nothing,
and live requests are spaced out to stay well under the published rate limit.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx

BASE_URL = "https://inspirehep.net/api"


class InspireAPI:
    def __init__(
        self,
        cache_dir: str | Path | None = ".cache/inspire",
        min_interval: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last_request = 0.0
        self._client = client or httpx.Client(timeout=40, follow_redirects=True)

    def _cache_path(self, path: str, params: dict) -> Path | None:
        if not self.cache_dir:
            return None
        key = json.dumps([path, sorted(params.items())], ensure_ascii=False)
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def get(self, path: str, params: dict | None = None) -> dict:
        """GET `path` under the API root. A 404 is returned as {"status": 404}, not raised:
        "this record does not exist" is a valid ground truth."""
        params = {k: v for k, v in (params or {}).items() if v is not None}
        cached = self._cache_path(path, params)
        if cached and cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))

        for attempt in range(4):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            response = self._client.get(f"{BASE_URL}/{path.lstrip('/')}", params=params)
            self._last_request = time.monotonic()
            if response.status_code == 404:
                data = {"status": 404}
                break
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** (attempt + 1))
                continue
            response.raise_for_status()
            data = response.json()
            break
        else:
            raise RuntimeError(f"INSPIRE kept failing for {path} {params}")

        if cached:
            cached.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
