from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
import numpy as np


@dataclass(frozen=True)
class QdrantRestClient:
    base_url: str
    collection: str

    def _url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}{path}"

    def health(self) -> Dict[str, Any]:
        r = requests.get(self._url("/"), timeout=10)
        r.raise_for_status()
        return r.json()

    def create_collection(self, vector_size: int, distance: str = "Cosine", recreate: bool = False) -> None:
        if recreate:
            requests.delete(self._url(f"/collections/{self.collection}"), timeout=30)

        payload = {
            "vectors": {"size": int(vector_size), "distance": distance}
        }
        r = requests.put(self._url(f"/collections/{self.collection}"), json=payload, timeout=60)
        r.raise_for_status()

    def count(self, exact: bool = True) -> int:
        payload = {"exact": bool(exact)}
        r = requests.post(self._url(f"/collections/{self.collection}/points/count"), json=payload, timeout=30)
        r.raise_for_status()
        return int(r.json()["result"]["count"])

    def upsert(self, points: List[Dict[str, Any]]) -> None:
        payload = {"points": points}
        r = requests.put(self._url(f"/collections/{self.collection}/points"), json=payload, timeout=120)
        r.raise_for_status()

    def search(self, vector: np.ndarray, limit: int = 5, with_payload: bool = True) -> List[Dict[str, Any]]:
        payload = {
            "vector": vector.astype(float).tolist(),
            "limit": int(limit),
            "with_payload": bool(with_payload),
        }
        r = requests.post(self._url(f"/collections/{self.collection}/points/search"), json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["result"]

    def get_points(self, ids: List[int], with_vectors: bool = True, with_payload: bool = True) -> List[Dict[str, Any]]:
        payload = {"ids": [int(i) for i in ids], "with_vectors": bool(with_vectors), "with_payload": bool(with_payload)}
        r = requests.post(self._url(f"/collections/{self.collection}/points"), json=payload, timeout=60)
        r.raise_for_status()
        return r.json().get("result", [])