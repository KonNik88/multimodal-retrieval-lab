from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..embeddings.clip_encoder import ClipEncoder
from ..qdrant.client import QdrantRestClient


def search_image_to_image_by_bytes(
    encoder: ClipEncoder,
    qdrant: QdrantRestClient,
    raw_image: bytes,
    top_k: int = 6
) -> List[Dict[str, Any]]:
    vec = encoder.encode_image_bytes(raw_image)
    return qdrant.search(vec, limit=top_k, with_payload=True)


def search_similar_by_image_id(
    qdrant: QdrantRestClient,
    image_id: int,
    top_k: int = 6
) -> List[Dict[str, Any]]:
    pts = qdrant.get_points([int(image_id)], with_vectors=True, with_payload=True)
    if not pts:
        return []
    vec = np.array(pts[0]["vector"], dtype=np.float32)
    return qdrant.search(vec, limit=top_k, with_payload=True)