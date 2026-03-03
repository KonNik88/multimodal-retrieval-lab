from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from ..config import SETTINGS
from ..embeddings.clip_encoder import ClipEncoder
from ..qdrant.client import QdrantRestClient
from .metrics import recall_at_k, mrr_at_k, ndcg_at_k, aggregate


def main():
    artifacts = Path("artifacts")
    caps_path = artifacts / "flickr8k" / "captions_level.parquet"
    meta_path = artifacts / "flickr8k" / "meta.parquet"

    if not caps_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Artifacts not found. Run the notebook first to generate parquet files.")

    caps = pd.read_parquet(caps_path)
    meta = pd.read_parquet(meta_path)[["image_id", "split"]]
    test_caps = caps.merge(meta, on="image_id", how="left")
    test_caps = test_caps[test_caps["split"] == "test"].reset_index(drop=True)

    encoder = ClipEncoder(
        model_name=SETTINGS.model_name,
        pretrained=SETTINGS.model_pretrained,
        device=SETTINGS.device,
        use_fp16=SETTINGS.use_fp16,
    ).load()

    qdrant = QdrantRestClient(base_url=SETTINGS.qdrant_url, collection=SETTINGS.qdrant_collection)

    ks = [1, 5, 10]
    Kmax = max(ks)

    m = {f"Recall@{k}": [] for k in ks}
    m.update({f"MRR@{Kmax}": [], f"nDCG@{Kmax}": []})

    for row in tqdm(test_caps.itertuples(index=False), total=len(test_caps)):
        query = row.caption
        true_id = int(row.image_id)

        vec = encoder.encode_text(query)
        hits = qdrant.search(vec, limit=Kmax, with_payload=True)
        retrieved = [int(h["payload"]["image_id"]) for h in hits]

        for k in ks:
            m[f"Recall@{k}"].append(recall_at_k(retrieved, true_id, k))
        m[f"MRR@{Kmax}"].append(mrr_at_k(retrieved, true_id, Kmax))
        m[f"nDCG@{Kmax}"].append(ndcg_at_k(retrieved, true_id, Kmax))

    out = aggregate(m)
    out_path = artifacts / "eval" / "cli_eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved:", out_path)
    print(out)


if __name__ == "__main__":
    main()