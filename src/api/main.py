from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from ..config import SETTINGS
from ..embeddings.clip_encoder import ClipEncoder
from ..qdrant.client import QdrantRestClient
from ..search.text_to_image import search_text_to_image
from ..search.image_to_image import search_image_to_image_by_bytes, search_similar_by_image_id


app = FastAPI(title="Multimodal Retrieval Lab API", version="0.1.0")

encoder = ClipEncoder(
    model_name=SETTINGS.model_name,
    pretrained=SETTINGS.model_pretrained,
    device=SETTINGS.device,
    use_fp16=SETTINGS.use_fp16,
).load()

qdrant = QdrantRestClient(
    base_url=SETTINGS.qdrant_url,
    collection=SETTINGS.qdrant_collection,
)


class SearchTextRequest(BaseModel):
    query: str
    top_k: int = SETTINGS.default_top_k


class SearchResponseItem(BaseModel):
    image_id: int
    filename: str
    score: float
    split: Optional[str] = None
    caption0: Optional[str] = None
    image_url: str


class SearchResponse(BaseModel):
    query: Optional[str] = None
    top_k: int
    results: List[SearchResponseItem]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": {"name": SETTINGS.model_name, "pretrained": SETTINGS.model_pretrained},
        "device": SETTINGS.device,
        "qdrant_url": SETTINGS.qdrant_url,
        "collection": SETTINGS.qdrant_collection,
    }


@app.get("/image/{filename}")
def get_image(filename: str):
    path = os.path.join(SETTINGS.images_dir, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    with open(path, "rb") as f:
        data = f.read()
    return Response(content=data, media_type="image/jpeg")


@app.post("/search_text", response_model=SearchResponse)
def api_search_text(req: SearchTextRequest):
    hits = search_text_to_image(encoder, qdrant, req.query, top_k=req.top_k)
    results = []
    for h in hits:
        payload = h.get("payload", {}) or {}
        fn = payload.get("filename", "")
        results.append(
            SearchResponseItem(
                image_id=int(payload.get("image_id", -1)),
                filename=fn,
                score=float(h.get("score", 0.0)),
                split=payload.get("split"),
                caption0=payload.get("caption0"),
                image_url=f"/image/{fn}",
            )
        )
    return SearchResponse(query=req.query, top_k=req.top_k, results=results)


@app.post("/search_image", response_model=SearchResponse)
async def api_search_image(top_k: int = 6, file: UploadFile = File(...)):
    raw = await file.read()
    hits = search_image_to_image_by_bytes(encoder, qdrant, raw, top_k=top_k)

    results = []
    for h in hits:
        payload = h.get("payload", {}) or {}
        fn = payload.get("filename", "")
        results.append(
            SearchResponseItem(
                image_id=int(payload.get("image_id", -1)),
                filename=fn,
                score=float(h.get("score", 0.0)),
                split=payload.get("split"),
                caption0=payload.get("caption0"),
                image_url=f"/image/{fn}",
            )
        )
    return SearchResponse(query=None, top_k=top_k, results=results)


@app.get("/similar_image/{image_id}", response_model=SearchResponse)
def api_similar_image(image_id: int, top_k: int = 6):
    hits = search_similar_by_image_id(qdrant, image_id=image_id, top_k=top_k)

    results = []
    for h in hits:
        payload = h.get("payload", {}) or {}
        fn = payload.get("filename", "")
        results.append(
            SearchResponseItem(
                image_id=int(payload.get("image_id", -1)),
                filename=fn,
                score=float(h.get("score", 0.0)),
                split=payload.get("split"),
                caption0=payload.get("caption0"),
                image_url=f"/image/{fn}",
            )
        )
    return SearchResponse(query=f"similar_image:{image_id}", top_k=top_k, results=results)