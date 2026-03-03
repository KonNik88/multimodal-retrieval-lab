from __future__ import annotations

from typing import Any, Dict, List

from ..embeddings.clip_encoder import ClipEncoder
from ..qdrant.client import QdrantRestClient


def search_text_to_image(
    encoder: ClipEncoder,
    qdrant: QdrantRestClient,
    query: str,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    vec = encoder.encode_text(query)
    return qdrant.search(vec, limit=top_k, with_payload=True)