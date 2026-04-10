from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from .config import DATASET_URL


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def raw_csv(self) -> Path:
        return self.raw_dir / "hillstrom_email.csv"


def download_hillstrom_csv(dest: Path, url: str = DATASET_URL, timeout_s: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout_s) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def load_hillstrom(root: Path, force_download: bool = False) -> pd.DataFrame:
    paths = DataPaths(root=root)
    if force_download or not paths.raw_csv.exists():
        download_hillstrom_csv(paths.raw_csv)

    df = pd.read_csv(paths.raw_csv)

    # Normalize column names to match common conventions
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {
        "history_segment": "history_segment",
        "zip_code": "zip_code",
    }
    df = df.rename(columns=rename)

    # Normalize treatment values (segment)
    if "segment" in df.columns:
        df["segment"] = df["segment"].astype(str).str.strip()

    return df

