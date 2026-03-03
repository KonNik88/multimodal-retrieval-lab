from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_meta(artifacts_dir: str = "artifacts") -> pd.DataFrame:
    p = Path(artifacts_dir) / "flickr8k" / "meta.parquet"
    return pd.read_parquet(p)


def load_captions_level(artifacts_dir: str = "artifacts") -> pd.DataFrame:
    p = Path(artifacts_dir) / "flickr8k" / "captions_level.parquet"
    return pd.read_parquet(p)