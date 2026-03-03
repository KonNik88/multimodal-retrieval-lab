from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from tqdm.auto import tqdm

from .client import QdrantRestClient
from .schema import DISTANCE


def recreate_collection(client: QdrantRestClient, vector_size: int) -> None:
    client.create_collection(vector_size=vector_size, distance=DISTANCE, recreate=True)


def upsert_image_vectors(
    client: QdrantRestClient,
    vectors: np.ndarray,
    payloads: List[Dict[str, Any]],
    batch_size: int = 512
) -> None:
    assert len(vectors) == len(payloads), "vectors and payloads length mismatch"

    points = []
    for i in range(len(vectors)):
        points.append({
            "id": int(i),
            "vector": vectors[i].astype(float).tolist(),
            "payload": payloads[i],
        })

    for s in tqdm(range(0, len(points), batch_size)):
        client.upsert(points[s:s + batch_size])