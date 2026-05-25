from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np


def log(msg: str) -> None:
    print(time.strftime("[%F %T]"), msg, flush=True)


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_json_maybe(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        try:
            obj = json.loads(value)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def safe_name(value: str) -> str:
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_") or "unknown"


def format_group_id(k: int) -> str:
    return f"ard_nmf_group_{k:04d}"


def read_records_from_chunk_data(data: Any) -> list[dict[str, Any]]:
    return [json.loads(str(x)) for x in data["records"].tolist()]


def get_chunk_paths(output_dir: Path, chunk_dir_name: str = "sae_vector_chunks") -> list[Path]:
    chunk_dir = output_dir / chunk_dir_name
    chunks = sorted(chunk_dir.glob("chunk_*.npz"))
    if not chunks:
        raise RuntimeError(f"No chunk_*.npz found in {chunk_dir}")
    return chunks


def load_records_from_chunks(output_dir: Path, chunk_dir_name: str = "sae_vector_chunks") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    chunks = get_chunk_paths(output_dir, chunk_dir_name=chunk_dir_name)
    log(f"loading records from {len(chunks)} chunks for output metadata only")
    for ci, chunk in enumerate(chunks):
        if ci % 25 == 0 or ci == len(chunks) - 1:
            log(f"records chunk {ci + 1}/{len(chunks)}: {chunk.name}")
        with np.load(chunk, allow_pickle=True) as data:
            records.extend(read_records_from_chunk_data(data))
    return records


def find_cached_sparse_matrix(out_dir: Path, sample_topk_features: int | None = None) -> Path:
    if sample_topk_features is not None and sample_topk_features > 0:
        xs = sorted(out_dir.glob(f"ard_nmf_input_n*_d*_top{sample_topk_features}.npz"))
        if xs:
            return xs[0]
    xs = sorted(out_dir.glob("ard_nmf_input_n*_d*_top*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not xs:
        raise FileNotFoundError(
            f"No cached sparse NMF matrix found in {out_dir}. Expected ard_nmf_input_n*_d*_top*.npz. "
            "Run the full matrix builder first."
        )
    return xs[0]
