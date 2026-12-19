from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import re
from typing import Mapping

import pandas as pd


@dataclass(frozen=True)
class DataAsset:
    source: str
    raw_path: str
    size_bytes: int
    file_time: str | None
    ingest_time: str
    content_hash: str

    def to_dict(self) -> dict:
        return asdict(self)


def partial_file_hash(path: Path, sample_size: int = 1024 * 1024) -> str:
    stat = path.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("ascii"))
    with open(path, "rb") as handle:
        digest.update(handle.read(sample_size))
        if stat.st_size > sample_size:
            handle.seek(max(0, stat.st_size - sample_size))
            digest.update(handle.read(sample_size))
    return f"partial:{digest.hexdigest()}"


def parse_file_time(path: Path) -> str | None:
    match = re.search(r"(20\d{10,12})", path.name)
    if not match:
        return None
    raw = match.group(1)
    fmt = "%Y%m%d%H%M%S" if len(raw) == 14 else "%Y%m%d%H%M"
    try:
        return datetime.strptime(raw, fmt).isoformat()
    except ValueError:
        return None


class InventoryScanner:
    def __init__(self, source_roots: Mapping[str, str | Path], patterns: Mapping[str, str] | None = None):
        self.source_roots = {name: Path(path) for name, path in source_roots.items()}
        self.patterns = patterns or {}

    def scan(self) -> list[DataAsset]:
        ingest_time = datetime.now(timezone.utc).isoformat()
        assets: list[DataAsset] = []
        for source, root in self.source_roots.items():
            if not root.exists():
                continue
            pattern = self.patterns.get(source, "**/*")
            for path in sorted(root.glob(pattern)):
                if not path.is_file():
                    continue
                assets.append(
                    DataAsset(
                        source=source,
                        raw_path=str(path),
                        size_bytes=path.stat().st_size,
                        file_time=parse_file_time(path),
                        ingest_time=ingest_time,
                        content_hash=partial_file_hash(path),
                    )
                )
        return assets

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asset.to_dict() for asset in self.scan()])


def summarize_inventory(assets: list[DataAsset]) -> pd.DataFrame:
    if not assets:
        return pd.DataFrame(columns=["source", "file_count", "size_gb", "first_file_time", "last_file_time"])
    df = pd.DataFrame([asset.to_dict() for asset in assets])
    df["file_time_dt"] = pd.to_datetime(df["file_time"], errors="coerce")
    grouped = df.groupby("source", dropna=False).agg(
        file_count=("raw_path", "count"),
        size_gb=("size_bytes", lambda s: round(float(s.sum()) / (1024**3), 3)),
        first_file_time=("file_time_dt", "min"),
        last_file_time=("file_time_dt", "max"),
    )
    summary = grouped.reset_index()
    for column in ["first_file_time", "last_file_time"]:
        summary[column] = summary[column].apply(lambda value: None if pd.isna(value) else value.isoformat())
    return summary
