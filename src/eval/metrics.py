from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def recall_at_k(retrieved_ids: List[int], true_id: int, k: int) -> float:
    return 1.0 if true_id in retrieved_ids[:k] else 0.0


def mrr_at_k(retrieved_ids: List[int], true_id: int, k: int) -> float:
    top = retrieved_ids[:k]
    if true_id not in top:
        return 0.0
    rank = top.index(true_id) + 1
    return 1.0 / rank


def ndcg_at_k(retrieved_ids: List[int], true_id: int, k: int) -> float:
    top = retrieved_ids[:k]
    if true_id not in top:
        return 0.0
    rank = top.index(true_id) + 1
    return 1.0 / math.log2(rank + 1)


def aggregate(metrics: Dict[str, List[float]]) -> Dict[str, float]:
    return {k: float(np.mean(v)) for k, v in metrics.items()}