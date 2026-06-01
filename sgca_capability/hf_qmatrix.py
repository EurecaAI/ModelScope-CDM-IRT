from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import shutil
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

from .pipeline import build_arg_parser as build_nmf_arg_parser
from .pipeline import run_pipeline
from .utils import get_chunk_paths, load_records_from_chunks, log, safe_name


DEFAULT_HF_DATA_ROOT = "/home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_data"
DEFAULT_MODEL = "/home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/Qwen3.5-2B-Base"
DEFAULT_SAE = "/home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100"
DEFAULT_OUTPUT_DIR = "/home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run"

TEXT_FIELDS = [
    "system_prompt",
    "task_prompt",
    "user_prompt",
    "instruction",
    "question",
    "query",
    "prompt",
    "problem",
    "ori_question",
    "text",
    "caption",
    "captions",
    "suffix",
    "document",
    "description",
]
OPTION_FIELDS = ["options", "option", "choices", "candidate_answers"]
ANSWER_FIELDS = {"answer", "ground_truth", "gt_answer", "correct_answer_text", "label"}
IMAGE_FIELDS = [
    "image",
    "images",
    "img",
    "rgb",
    "depth_image",
    "mask",
    "ref_images",
    "frames_list",
    "image_path",
    "image_paths",
]
VIDEO_FIELDS = ["video", "videos", "video_path", "video_id", "video_idx", "path", "video_list"]
META_FIELDS = [
    "question_type",
    "category",
    "sub_category",
    "task",
    "type",
    "level",
    "scene",
    "scene_name",
    "dataset",
    "source",
    "source_dataset",
]


@dataclass(frozen=True)
class ZipRef:
    zip_path: str
    member: str


@dataclass
class Sample:
    dataset: str
    sample_id: str
    text: str
    images: list[Any] = field(default_factory=list)
    videos: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class ZipIndex:
    def __init__(self) -> None:
        self._members: dict[str, list[str]] = {}

    def members(self, zip_path: str) -> list[str]:
        if zip_path not in self._members:
            with zipfile.ZipFile(zip_path) as zf:
                self._members[zip_path] = zf.namelist()
        return self._members[zip_path]

    def find_basename(self, root: Path, basename: str, suffixes: tuple[str, ...]) -> ZipRef | None:
        if not basename:
            return None
        target = Path(str(basename)).name
        wanted = {target}
        if not Path(target).suffix and suffixes:
            wanted.update(target + s for s in suffixes)
        for zip_path in sorted(root.glob("*.zip")):
            try:
                for member in self.members(str(zip_path)):
                    if Path(member).name in wanted:
                        return ZipRef(str(zip_path), member)
            except Exception:
                continue
        return None


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def to_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [to_builtin(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(x) for x in value]
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    return value


def compact_text(value: Any, limit: int = 6000) -> str:
    if is_missing(value):
        return ""
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, dict):
        if "bytes" in value:
            b = value.get("bytes")
            return f"<image-bytes:{len(b) if isinstance(b, bytes) else 'unknown'}>"
        if "path" in value:
            return str(value.get("path") or "")
        return json.dumps(to_builtin(value), ensure_ascii=False)[:limit]
    if isinstance(value, (list, tuple, np.ndarray)):
        parts = [compact_text(x, limit=limit) for x in list(value)[:16]]
        return "\n".join(x for x in parts if x)[:limit]
    text = str(value)
    return text[:limit]


def format_options(value: Any) -> str:
    if is_missing(value):
        return ""
    value = to_builtin(value)
    if isinstance(value, dict):
        rows = []
        for key, val in value.items():
            if not is_missing(val):
                rows.append(f"{key}. {compact_text(val, limit=1000)}")
        return "\n".join(rows)
    if isinstance(value, list):
        rows = []
        for i, val in enumerate(value):
            if not is_missing(val):
                label = chr(ord("A") + i) if i < 26 else str(i)
                rows.append(f"{label}. {compact_text(val, limit=1000)}")
        return "\n".join(rows)
    return str(value)


def conversation_text(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    rows = []
    for turn in value[:8]:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("from") or turn.get("role") or "").lower()
        if speaker in {"gpt", "assistant"}:
            continue
        text = compact_text(turn.get("value") or turn.get("content") or "")
        if text:
            rows.append(text)
    return "\n".join(rows)


def build_sample_text(obj: dict[str, Any]) -> str:
    parts = []
    prefix = []
    for field in META_FIELDS:
        value = obj.get(field)
        if not is_missing(value):
            text = compact_text(value, limit=300)
            if text:
                prefix.append(f"{field}: {text}")
    if prefix:
        parts.append("Metadata:\n" + "\n".join(prefix[:8]))

    conv = conversation_text(obj.get("conversations") or obj.get("messages"))
    if conv:
        parts.append(conv)

    for field in TEXT_FIELDS:
        value = obj.get(field)
        text = compact_text(value)
        if text:
            parts.append(f"{field}:\n{text}")

    for field in OPTION_FIELDS:
        text = format_options(obj.get(field))
        if text:
            parts.append("Choices:\n" + text)
            break

    if not parts:
        safe_obj = {k: v for k, v in obj.items() if k not in ANSWER_FIELDS}
        parts.append(json.dumps(to_builtin(safe_obj), ensure_ascii=False)[:6000])
    return "\n\n".join(parts).strip()


def resolve_path(root: Path, value: str) -> str | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute() and path.exists():
        return str(path)
    rel = root / value
    if rel.exists():
        return str(rel)
    return None


def flatten_refs(value: Any) -> Iterator[Any]:
    if is_missing(value):
        return
    if isinstance(value, np.ndarray):
        for item in value.tolist():
            yield from flatten_refs(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_refs(item)
    else:
        yield value


def collect_media_refs(
    obj: dict[str, Any],
    root: Path,
    fields: list[str],
    media_mode: str,
    zip_index: ZipIndex,
    suffixes: tuple[str, ...],
) -> list[Any]:
    if media_mode != "load":
        return []
    refs: list[Any] = []
    for field in fields:
        if field not in obj:
            continue
        for value in flatten_refs(obj.get(field)):
            if isinstance(value, dict):
                if isinstance(value.get("bytes"), bytes):
                    refs.append(value["bytes"])
                    continue
                path = value.get("path") or value.get("file") or value.get("filename")
                if path:
                    resolved = resolve_path(root, str(path))
                    if resolved:
                        refs.append(resolved)
                    else:
                        zref = zip_index.find_basename(root, str(path), suffixes)
                        if zref:
                            refs.append(zref)
                continue
            if isinstance(value, bytes):
                refs.append(value)
                continue
            if isinstance(value, str):
                resolved = resolve_path(root, value)
                if resolved:
                    refs.append(resolved)
                    continue
                zref = zip_index.find_basename(root, value, suffixes)
                if zref:
                    refs.append(zref)
    return refs[:8]


def media_metadata_text(obj: dict[str, Any]) -> str:
    rows = []
    for field in IMAGE_FIELDS + VIDEO_FIELDS:
        if field in obj and not is_missing(obj.get(field)):
            rows.append(f"{field}: {compact_media_text(obj.get(field), limit=1200)}")
    return "\n".join(rows)


def compact_media_text(value: Any, limit: int = 1200) -> str:
    if is_missing(value):
        return ""
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        if len(value) > 256 and not re.search(r"\.(jpg|jpeg|png|webp|mp4|webm|avi|mov|mkv)(\?|$)", value, re.I):
            return f"<inline-media-string:{len(value)}>"
        return value[:limit]
    if isinstance(value, dict):
        if "bytes" in value:
            b = value.get("bytes")
            return f"<bytes:{len(b) if isinstance(b, bytes) else 'unknown'}>"
        return json.dumps(to_builtin(value), ensure_ascii=False)[:limit]
    if isinstance(value, (list, tuple, np.ndarray)):
        parts = [compact_media_text(x, limit=limit) for x in list(value)[:16]]
        return "\n".join(x for x in parts if x)[:limit]
    return compact_text(value, limit=limit)


def sample_id_from_obj(obj: dict[str, Any], source_file: Path, row_index: int) -> str:
    for key in ["sample_id", "question_id", "question_idx", "id", "index", "key"]:
        if key in obj and not is_missing(obj.get(key)):
            return str(obj.get(key))
    return f"{source_file.name}:{row_index}"


def build_sample(
    dataset: str,
    root: Path,
    source_file: Path,
    row_index: int,
    obj: dict[str, Any],
    media_mode: str,
    zip_index: ZipIndex,
) -> Sample | None:
    text = build_sample_text(obj)
    if media_mode == "metadata":
        media_text = media_metadata_text(obj)
        if media_text:
            text = f"{text}\n\nMedia references:\n{media_text}" if text else media_text
    if not text:
        return None
    metadata = {k: to_builtin(obj.get(k)) for k in META_FIELDS if k in obj and not is_missing(obj.get(k))}
    metadata["source_file"] = str(source_file.relative_to(root))
    metadata["source_row"] = int(row_index)
    return Sample(
        dataset=dataset,
        sample_id=sample_id_from_obj(obj, source_file, row_index),
        text=text,
        images=collect_media_refs(obj, root, IMAGE_FIELDS, media_mode, zip_index, (".jpg", ".jpeg", ".png", ".webp")),
        videos=collect_media_refs(obj, root, VIDEO_FIELDS, media_mode, zip_index, (".mp4", ".webm", ".avi", ".mov", ".mkv")),
        metadata=metadata,
    )


def hidden_path(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def candidate_data_files(root: Path, include_csv_tsv: bool = False) -> list[Path]:
    primary_files: list[Path] = []
    tabular_exports: list[Path] = []
    primary_suffixes = {".parquet", ".jsonl", ".json"}
    duplicate_prone_suffixes = {".csv", ".tsv"}
    primary_priority = {".parquet": 0, ".jsonl": 1, ".json": 2}
    skip_names = {"README.md", "dataset_infos.json", "run_config.json", "cluster_quality.json"}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if hidden_path(rel):
            continue
        if path.name in skip_names:
            continue
        suffix = path.suffix.lower()
        if suffix in primary_suffixes:
            primary_files.append(path)
        elif suffix in duplicate_prone_suffixes:
            tabular_exports.append(path)
    deduped_primary: dict[Path, Path] = {}
    for path in primary_files:
        stem_key = path.relative_to(root).with_suffix("")
        old = deduped_primary.get(stem_key)
        if old is None or primary_priority[path.suffix.lower()] < primary_priority[old.suffix.lower()]:
            deduped_primary[stem_key] = path
    primary_files = sorted(deduped_primary.values())
    if primary_files and not include_csv_tsv:
        return primary_files
    return primary_files + tabular_exports


def first_json_char(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(4096)
            if not chunk:
                return ""
            stripped = chunk.lstrip()
            if stripped:
                return stripped[0]


def iter_json_array_records(path: Path, chunk_size: int = 4 * 1024 * 1024) -> Iterator[dict[str, Any]]:
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        buf = ""
        pos = 0
        eof = False

        def read_more() -> bool:
            nonlocal buf, eof
            chunk = f.read(chunk_size)
            if not chunk:
                eof = True
                return False
            buf += chunk
            return True

        read_more()
        while True:
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos < len(buf) or eof:
                break
            read_more()
        if pos >= len(buf) or buf[pos] != "[":
            raise ValueError(f"Expected top-level JSON array in {path}")
        pos += 1

        row_id = 0
        while True:
            while True:
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos < len(buf):
                    break
                if eof:
                    return
                buf = ""
                pos = 0
                read_more()
            if buf[pos] == ",":
                pos += 1
                continue
            if buf[pos] == "]":
                return
            if pos:
                buf = buf[pos:]
                pos = 0
            while True:
                try:
                    obj, end = decoder.raw_decode(buf, 0)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    read_more()
            buf = buf[end:]
            pos = 0
            if isinstance(obj, dict):
                obj = dict(obj)
                obj.setdefault("key", row_id)
                yield obj
            row_id += 1


def dict_records_from_json(path: Path) -> Iterator[dict[str, Any]]:
    if first_json_char(path) == "[":
        yield from iter_json_array_records(path)
        return
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        for i, row in enumerate(obj):
            if isinstance(row, dict):
                row = dict(row)
                row.setdefault("key", i)
                yield row
        return
    if not isinstance(obj, dict):
        return
    for container_key in ["data", "samples", "items", "annotations", "questions", "video_list"]:
        value = obj.get(container_key)
        if isinstance(value, list):
            for i, row in enumerate(value):
                if isinstance(row, dict):
                    row = dict(row)
                    row.setdefault("key", f"{container_key}:{i}")
                    yield row
            return
    if any(k in obj for k in TEXT_FIELDS + OPTION_FIELDS + ["conversations", "messages"]):
        yield obj
        return
    for key, value in obj.items():
        if isinstance(value, dict):
            row = dict(value)
            row.setdefault("key", key)
            yield row


def iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj


def iter_table_records(path: Path, batch_size: int) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=batch_size):
                df = batch.to_pandas()
                for row in df.to_dict(orient="records"):
                    yield row
            return
        except Exception:
            df = pd.read_parquet(path)
            for row in df.to_dict(orient="records"):
                yield row
            return
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    for chunk in pd.read_csv(path, sep=sep, chunksize=batch_size):
        for row in chunk.to_dict(orient="records"):
            yield row


def iter_records(path: Path, batch_size: int) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        yield from iter_jsonl_records(path)
    elif suffix == ".json":
        yield from dict_records_from_json(path)
    else:
        yield from iter_table_records(path, batch_size=batch_size)


def discover_datasets(hf_data_root: Path, exclude: set[str], include: set[str] | None = None) -> list[Path]:
    roots = []
    for child in sorted(hf_data_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in exclude:
            continue
        if include is not None and child.name not in include:
            continue
        roots.append(child)
    return roots


def iter_dataset_samples(
    root: Path,
    media_mode: str,
    table_batch_size: int,
    zip_index: ZipIndex,
    include_csv_tsv: bool = False,
) -> Iterator[Sample]:
    dataset = root.name
    for path in candidate_data_files(root, include_csv_tsv=include_csv_tsv):
        for row_index, obj in enumerate(iter_records(path, batch_size=table_batch_size)):
            sample = build_sample(dataset, root, path, row_index, obj, media_mode, zip_index)
            if sample is not None:
                yield sample


def image_from_ref(ref: Any):
    from PIL import Image

    if isinstance(ref, ZipRef):
        with zipfile.ZipFile(ref.zip_path) as zf:
            data = zf.read(ref.member)
        return Image.open(io.BytesIO(data)).convert("RGB")
    if isinstance(ref, bytes):
        return Image.open(io.BytesIO(ref)).convert("RGB")
    return Image.open(str(ref)).convert("RGB")


def video_path_from_ref(ref: Any, cache_dir: Path) -> str:
    if isinstance(ref, ZipRef):
        out = cache_dir / "zip_media" / safe_name(Path(ref.zip_path).stem) / ref.member
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            with zipfile.ZipFile(ref.zip_path) as zf, open(tmp, "wb") as f:
                f.write(zf.read(ref.member))
            os.replace(tmp, out)
        return str(out)
    return str(ref)


def decode_video_frames(path: str, num_frames: int):
    import av

    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        total = int(stream.frames or 0)
        if total > 0:
            wanted = set(np.linspace(0, max(0, total - 1), max(1, num_frames)).round().astype(int).tolist())
            for i, frame in enumerate(container.decode(stream)):
                if i in wanted:
                    frames.append(frame.to_image().convert("RGB"))
                if len(frames) >= num_frames:
                    break
        else:
            for frame in container.decode(stream):
                frames.append(frame.to_image().convert("RGB"))
                if len(frames) >= num_frames:
                    break
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return frames


def load_model(model_path: str, device_map: str, torch_dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    kwargs = {"device_map": device_map, "torch_dtype": torch_dtype}
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    try:
        processor = AutoProcessor.from_pretrained(model_path)
    except Exception:
        processor = tokenizer
    model.eval()
    return model, tokenizer, processor


def first_real_device(model):
    import torch

    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def decoder_layers(model):
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers
    language_model = getattr(base, "language_model", None) if base is not None else None
    if language_model is not None and hasattr(language_model, "layers"):
        return language_model.layers
    raise AttributeError("Could not find decoder layers on model")


def parse_layers(spec: str, num_layers: int) -> list[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(num_layers))
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            layers.update(range(int(lo), int(hi) + 1))
        else:
            layers.add(int(part))
    out = sorted(layers)
    bad = [x for x in out if x < 0 or x >= num_layers]
    if bad:
        raise ValueError(f"Layers out of range [0, {num_layers - 1}]: {bad}")
    return out


def get_sae_path(sae_path: str, layer: int) -> str:
    if os.path.isdir(sae_path):
        path = os.path.join(sae_path, f"layer{layer}.sae.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import snapshot_download

    local = snapshot_download(sae_path)
    return os.path.join(local, f"layer{layer}.sae.pt")


def load_sae_weights(sae_path: str, layers: list[int], device: str):
    import torch

    weights = {}
    for layer in layers:
        path = get_sae_path(sae_path, layer)
        try:
            sae = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            sae = torch.load(path, map_location=device)
        w_enc = sae["W_enc"].T.to(device=device, dtype=torch.float32)
        b_enc = sae["b_enc"].to(device=device, dtype=torch.float32)
        weights[layer] = (w_enc, b_enc)
    return weights


def build_chat_text(tokenizer: Any, sample: Sample, images: list[Any], videos: list[Any], add_generation_prompt: bool) -> str:
    if images or videos:
        content = []
        content.extend({"type": "image", "image": x} for x in images)
        content.extend({"type": "video", "video": x} for x in videos)
        content.append({"type": "text", "text": sample.text})
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception:
            pass
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": sample.text}],
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception:
            pass
    return sample.text


def prepare_inputs(sample: Sample, model: Any, tokenizer: Any, processor: Any, cache_dir: Path, args: argparse.Namespace):
    images = []
    videos = []
    if args.media_mode == "load":
        images = [image_from_ref(x) for x in sample.images]
        videos = [decode_video_frames(video_path_from_ref(x, cache_dir), args.video_num_frames) for x in sample.videos]
    text = build_chat_text(tokenizer, sample, images, videos, add_generation_prompt=args.add_generation_prompt)
    device = first_real_device(model)
    try:
        inputs = processor(text=[text], images=images or None, videos=videos or None, return_tensors="pt")
    except Exception:
        inputs = tokenizer(text, return_tensors="pt")
    out = {}
    for key, value in dict(inputs).items():
        out[key] = value.to(device) if hasattr(value, "to") else value
    return out, {"chat_text": text, "num_images_loaded": len(images), "num_videos_loaded": len(videos)}


def capture_hiddens(model: Any, inputs: dict[str, Any], layers: list[int], sae_device: str):
    import torch

    captured = {}
    handles = []
    stack = decoder_layers(model)
    for layer in layers:
        def make_hook(layer_idx: int):
            def hook(_module, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = h.detach()[0].to(device=sae_device, dtype=torch.float32)
            return hook
        handles.append(stack[layer].register_forward_hook(make_hook(layer)))
    try:
        try:
            model(**inputs, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    missing = [layer for layer in layers if layer not in captured]
    if missing:
        raise RuntimeError(f"Missing hidden states for layers: {missing}")
    return captured


def token_sae_summary(hidden: Any, w_enc: Any, b_enc: Any, top_k: int, token_chunk_size: int):
    import torch

    width = int(b_enc.numel())
    top_k = min(max(0, int(top_k)), width)
    sum_act = torch.zeros(width, device=b_enc.device, dtype=torch.float32)
    n_tokens = max(1, int(hidden.shape[0]))
    for start in range(0, hidden.shape[0], max(1, int(token_chunk_size))):
        h = hidden[start:start + token_chunk_size]
        acts = torch.relu(h @ w_enc + b_enc)
        if top_k > 0:
            vals, idx = torch.topk(acts, top_k, dim=-1)
            sparse = torch.zeros_like(acts)
            sparse.scatter_(1, idx, vals)
            acts = sparse
        sum_act += acts.sum(dim=0)
    return (sum_act / n_tokens).detach().cpu().numpy().astype(np.float32)


class SaeChunkWriter:
    def __init__(self, output_dir: Path, layers: list[int], view: str, chunk_size: int):
        self.output_dir = output_dir
        self.layers = layers
        self.view = view
        self.chunk_size = max(1, int(chunk_size))
        self.chunk_dir = output_dir / "sae_vector_chunks"
        self.chunk_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_index = len(sorted(self.chunk_dir.glob("chunk_*.npz")))
        self.records: list[dict[str, Any]] = []
        self.acts: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}

    def add(self, record: dict[str, Any], acts: dict[int, np.ndarray]) -> None:
        self.records.append(record)
        for layer in self.layers:
            self.acts[layer].append(acts[layer].astype(np.float16))
        if len(self.records) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return
        arrays: dict[str, Any] = {"records": np.array([json.dumps(r, ensure_ascii=False) for r in self.records], dtype=object)}
        for layer in self.layers:
            arrays[f"act__{self.view}__layer{layer}"] = np.stack(self.acts[layer]).astype(np.float16)
        path = self.chunk_dir / f"chunk_{self.chunk_index:06d}.npz"
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
        self.chunk_index += 1
        self.records = []
        self.acts = {layer: [] for layer in self.layers}


def ensure_output_dir(output_dir: Path, overwrite: bool, resume: bool) -> None:
    if overwrite and output_dir.exists():
        if output_dir.resolve() in {Path("/").resolve(), Path.home().resolve()}:
            raise ValueError(f"Refusing to overwrite dangerous directory: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        leftovers = [p for p in output_dir.iterdir() if p.name != ".cache"]
        if leftovers:
            raise FileExistsError(f"{output_dir} is not empty. Use --overwrite, --resume, or a new --output-dir.")


def write_run_config(output_dir: Path, args: argparse.Namespace, dataset_roots: list[Path], layers: list[int], view: str) -> None:
    cfg = vars(args).copy()
    cfg["effective_datasets"] = [str(x) for x in dataset_roots]
    cfg["effective_layers"] = layers
    cfg["effective_views"] = [view]
    cfg["pipeline"] = "hf_data_qwen_scope_extract_to_ard_nmf_qmatrix"
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, default=str)


def run_dry_run(args: argparse.Namespace) -> None:
    roots = discover_datasets(Path(args.hf_data_root), set(args.exclude_dataset), set(args.include_dataset) if args.include_dataset else None)
    zip_index = ZipIndex()
    rows = []
    for root in roots:
        files = candidate_data_files(root, include_csv_tsv=args.include_csv_tsv)
        n = 0
        for _sample in iter_dataset_samples(
            root,
            args.media_mode,
            args.table_batch_size,
            zip_index,
            include_csv_tsv=args.include_csv_tsv,
        ):
            n += 1
            if args.max_samples_per_dataset and n >= args.max_samples_per_dataset:
                break
        rows.append({"dataset": root.name, "candidate_files": len(files), "samples_seen": n, "path": str(root)})
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def run_extract(args: argparse.Namespace, layers: list[int]) -> None:
    import torch

    output_dir = Path(args.output_dir)
    ensure_output_dir(output_dir, overwrite=args.overwrite, resume=args.resume)
    dataset_roots = discover_datasets(Path(args.hf_data_root), set(args.exclude_dataset), set(args.include_dataset) if args.include_dataset else None)
    view = args.view_name
    write_run_config(output_dir, args, dataset_roots, layers, view)

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda was set, but torch.cuda.is_available() is false.")
    sae_device = args.sae_device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tokenizer, processor = load_model(args.model, args.device_map, args.torch_dtype)
    log(f"model_device={first_real_device(model)} sae_device={sae_device} cuda_available={torch.cuda.is_available()}")
    sae_weights = load_sae_weights(args.sae_path, layers, sae_device)
    writer = SaeChunkWriter(output_dir, layers, view=view, chunk_size=args.record_chunk_size)
    raw_path = output_dir / "raw_inference_records.jsonl"
    errors_path = output_dir / "errors.jsonl"
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_index = ZipIndex()
    summary: dict[str, dict[str, int]] = {}
    run_row_id = 0
    started = time.time()

    for root in dataset_roots:
        ds = root.name
        summary[ds] = {"seen": 0, "ok": 0, "failed": 0}
        local_seen = 0
        log(f"extract dataset={ds} root={root}")
        for sample_ordinal, sample in enumerate(
            iter_dataset_samples(
                root,
                args.media_mode,
                args.table_batch_size,
                zip_index,
                include_csv_tsv=args.include_csv_tsv,
            )
        ):
            if args.sample_shard_count > 1 and sample_ordinal % args.sample_shard_count != args.sample_shard_index:
                continue
            if args.max_samples_per_dataset and local_seen >= args.max_samples_per_dataset:
                break
            local_seen += 1
            row_id = run_row_id
            run_row_id += 1
            summary[ds]["seen"] += 1
            record = {
                "run_row_id": row_id,
                "dataset": sample.dataset,
                "sample_id": sample.sample_id,
                "text": sample.text,
                "metadata": sample.metadata,
            }
            try:
                inputs, input_meta = prepare_inputs(sample, model, tokenizer, processor, cache_dir, args)
                hiddens = capture_hiddens(model, inputs, layers, sae_device)
                acts = {}
                for layer in layers:
                    w_enc, b_enc = sae_weights[layer]
                    acts[layer] = token_sae_summary(hiddens[layer], w_enc, b_enc, args.sae_top_k, args.token_chunk_size)
                record.update({
                    "status": "ok",
                    "input_token_count": int(inputs["input_ids"].numel()) if "input_ids" in inputs else 0,
                    "num_images_loaded": input_meta["num_images_loaded"],
                    "num_videos_loaded": input_meta["num_videos_loaded"],
                })
                if args.save_chat_text:
                    record["chat_text"] = input_meta["chat_text"]
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                writer.add({k: record[k] for k in ["run_row_id", "dataset", "sample_id", "text", "metadata"]}, acts)
                summary[ds]["ok"] += 1
            except Exception as exc:
                record.update({"status": "failed", "error": repr(exc), "traceback": traceback.format_exc(limit=8)})
                with open(errors_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                summary[ds]["failed"] += 1
            if summary[ds]["seen"] % args.checkpoint_every == 0:
                writer.flush()
                pd.DataFrame([{"dataset": k, **v} for k, v in summary.items()]).to_csv(output_dir / "summary.csv", index=False)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        writer.flush()
        pd.DataFrame([{"dataset": k, **v} for k, v in summary.items()]).to_csv(output_dir / "summary.csv", index=False)

    writer.flush()
    pd.DataFrame([{"dataset": k, **v} for k, v in summary.items()]).to_csv(output_dir / "summary.csv", index=False)
    log(f"extract done rows_ok={sum(v['ok'] for v in summary.values())} elapsed_h={(time.time() - started) / 3600:.2f}")


def normalize_rows(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return x / denom


def kmeans(x: np.ndarray, k: int, seed: int, iterations: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    k = max(1, min(int(k), n))
    centers = x[rng.choice(n, size=k, replace=False)].astype(np.float32)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iterations):
        dist = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist, axis=1).astype(np.int32)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = x[mask].mean(axis=0)
    return labels, centers


def squared_distances(x: np.ndarray, centers: np.ndarray, batch_size: int) -> np.ndarray:
    out = np.empty((x.shape[0], centers.shape[0]), dtype=np.float32)
    for start in range(0, x.shape[0], max(1, int(batch_size))):
        stop = min(x.shape[0], start + max(1, int(batch_size)))
        diff = x[start:stop, None, :] - centers[None, :, :]
        out[start:stop] = np.sum(diff * diff, axis=2, dtype=np.float32)
    return out


def build_multi_cluster_memberships(
    d2: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_scores = 1.0 / (1.0 + np.maximum(d2, 0.0))
    scores = raw_scores / np.maximum(raw_scores.max(axis=1, keepdims=True), 1e-12)
    order = np.argsort(d2, axis=1)
    n, k = d2.shape
    min_memberships = max(1, min(int(args.cluster_min_memberships), k))
    max_memberships = int(args.cluster_max_memberships) if args.cluster_max_memberships else k
    max_memberships = max(min_memberships, min(max_memberships, k))

    memberships = np.zeros((n, k), dtype=np.uint8)
    if args.cluster_membership_mode == "topk":
        topk = max(min_memberships, min(int(args.cluster_topk), max_memberships, k))
        rows = np.arange(n)[:, None]
        memberships[rows, order[:, :topk]] = 1
        return memberships, scores, order

    for i in range(n):
        selected = order[i, scores[i, order[i]] >= args.cluster_score_threshold]
        if selected.size < min_memberships:
            selected = order[i, :min_memberships]
        if selected.size > max_memberships:
            selected = selected[:max_memberships]
        memberships[i, selected] = 1
    return memberships, scores, order


def run_multiclass_clustering(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    records = load_records_from_chunks(output_dir)
    chunks = get_chunk_paths(output_dir)
    if not records:
        return
    cfg = json.load(open(output_dir / "run_config.json", "r", encoding="utf-8"))
    layers = [int(x) for x in cfg["effective_layers"]]
    views = list(cfg["effective_views"])
    blocks = []
    selected_rows = []
    for view in views:
        for layer in layers:
            key = f"act__{view}__layer{layer}"
            arrs = []
            for chunk in chunks:
                with np.load(chunk, allow_pickle=True) as data:
                    if key in data:
                        arrs.append(data[key].astype(np.float32))
            if not arrs:
                continue
            mat = np.concatenate(arrs, axis=0)
            score = mat.var(axis=0)
            count = min(args.cluster_features_per_block, mat.shape[1])
            cols = np.argsort(score)[::-1][:count]
            blocks.append(mat[:, cols])
            for rank, col in enumerate(cols, start=1):
                selected_rows.append({"view": view, "layer": layer, "feature": int(col), "rank": rank})
    if not blocks:
        return
    x = normalize_rows(np.concatenate(blocks, axis=1).astype(np.float32))
    if x.shape[1] > args.cluster_pca_components and x.shape[0] > 2:
        mean = x.mean(axis=0, keepdims=True)
        u, s, _vt = np.linalg.svd((x - mean).astype(np.float32), full_matrices=False)
        keep = min(args.cluster_pca_components, u.shape[1])
        x_fit = (u[:, :keep] * s[:keep]).astype(np.float32)
    else:
        x_fit = x
    _labels, centers = kmeans(x_fit, args.max_clusters, seed=args.seed)
    d2 = squared_distances(x_fit, centers, batch_size=args.cluster_distance_batch_size)
    memberships, scores, order = build_multi_cluster_memberships(d2, args)
    primary_labels = order[:, 0].astype(np.int32)

    base_rows = []
    cluster_lists = []
    score_lists = []
    long_rows = []
    cluster_cols = [f"cluster_{j:04d}" for j in range(memberships.shape[1])]
    for i, rec in enumerate(records):
        selected = np.flatnonzero(memberships[i])
        selected = selected[np.argsort(d2[i, selected])]
        selected_scores = scores[i, selected]
        cluster_lists.append(";".join(str(int(x)) for x in selected))
        score_lists.append(";".join(f"{int(c)}:{float(s):.6g}" for c, s in zip(selected, selected_scores)))
        for rank, (cluster, score) in enumerate(zip(selected, selected_scores), start=1):
            long_rows.append({
                "run_row_id": int(rec.get("run_row_id", i)),
                "dataset": rec.get("dataset"),
                "sample_id": rec.get("sample_id"),
                "cluster": int(cluster),
                "membership_rank": int(rank),
                "membership_score": float(score),
                "is_primary_cluster": bool(cluster == primary_labels[i]),
            })
        base_rows.append({
            "run_row_id": int(rec.get("run_row_id", i)),
            "dataset": rec.get("dataset"),
            "sample_id": rec.get("sample_id"),
            "primary_cluster": int(primary_labels[i]),
            "clusters": cluster_lists[-1],
            "cluster_count": int(selected.size),
            "cluster_scores": score_lists[-1],
        })
    out = output_dir / "qwen_scope_exploratory_kmeans_clusters.csv"
    primary_rows = [
        {
            "run_row_id": int(rec.get("run_row_id", i)),
            "dataset": rec.get("dataset"),
            "sample_id": rec.get("sample_id"),
            "cluster": int(primary_labels[i]),
        }
        for i, rec in enumerate(records)
    ]
    pd.DataFrame(primary_rows).to_csv(output_dir / "qwen_scope_exploratory_kmeans_primary_clusters.csv", index=False)
    base_df = pd.DataFrame(base_rows)
    membership_df = pd.DataFrame(memberships, columns=cluster_cols)
    pd.concat([base_df, membership_df], axis=1).to_csv(out, index=False)
    pd.DataFrame(long_rows).to_csv(output_dir / "qwen_scope_exploratory_kmeans_clusters_long.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(output_dir / "qwen_scope_exploratory_kmeans_selected_features.csv", index=False)
    membership_count = memberships.sum(axis=0).astype(int)
    primary_count = np.bincount(primary_labels, minlength=memberships.shape[1]).astype(int)
    score_sum = (memberships * scores).sum(axis=0)
    mean_score = np.divide(score_sum, np.maximum(membership_count, 1), dtype=np.float64)
    summary = pd.DataFrame({
        "cluster": np.arange(memberships.shape[1], dtype=int),
        "membership_count": membership_count,
        "primary_count": primary_count,
        "mean_membership_score": mean_score,
    })
    summary["size"] = summary["membership_count"]
    with open(output_dir / "qwen_scope_exploratory_kmeans_cluster_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "membership_mode": args.cluster_membership_mode,
            "cluster_topk": args.cluster_topk,
            "cluster_score_threshold": args.cluster_score_threshold,
            "cluster_min_memberships": args.cluster_min_memberships,
            "cluster_max_memberships": args.cluster_max_memberships,
            "max_clusters": args.max_clusters,
            "rows": len(records),
            "clusters": int(memberships.shape[1]),
            "total_memberships": int(membership_count.sum()),
        }, f, ensure_ascii=False, indent=2)
    summary.to_csv(output_dir / "qwen_scope_exploratory_kmeans_cluster_summary.csv", index=False)
    log(f"exploratory kmeans clustering written: {out}")


def resolve_merge_inputs(args: argparse.Namespace) -> list[Path]:
    dirs = [Path(x) for x in args.merge_input_dirs]
    if args.merge_input_glob:
        dirs.extend(Path(x) for x in sorted(glob.glob(args.merge_input_glob)))
    out = []
    seen = set()
    for path in dirs:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        out.append(path)
    if not out:
        raise ValueError("Pass --merge-input-dirs or --merge-input-glob for --mode merge.")
    missing = [str(x) for x in out if not (x / "run_config.json").exists()]
    if missing:
        raise FileNotFoundError(f"Missing run_config.json in shard dirs: {missing}")
    return out


def run_merge_shards(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    ensure_output_dir(output_dir, overwrite=args.overwrite, resume=args.resume)
    shard_dirs = resolve_merge_inputs(args)
    configs = [json.load(open(path / "run_config.json", "r", encoding="utf-8")) for path in shard_dirs]
    base_cfg = configs[0]
    layers = base_cfg.get("effective_layers")
    views = base_cfg.get("effective_views")
    for path, cfg in zip(shard_dirs, configs, strict=True):
        if cfg.get("effective_layers") != layers or cfg.get("effective_views") != views:
            raise ValueError(f"Shard config mismatch in {path}")

    merged_cfg = dict(base_cfg)
    merged_cfg["pipeline"] = "hf_data_qwen_scope_shard_merge"
    merged_cfg["merged_shards"] = [str(x) for x in shard_dirs]
    merged_cfg["sample_shard_index"] = None
    merged_cfg["sample_shard_count"] = len(shard_dirs)
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(merged_cfg, f, ensure_ascii=False, indent=2, default=str)

    chunk_dir = output_dir / "sae_vector_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    raw_out = open(output_dir / "raw_inference_records.jsonl", "w", encoding="utf-8")
    errors_out = open(output_dir / "errors.jsonl", "w", encoding="utf-8")
    summaries = []
    chunk_index = 0
    row_id = 0
    try:
        for shard in shard_dirs:
            shard_summary = shard / "summary.csv"
            if shard_summary.exists():
                summaries.append(pd.read_csv(shard_summary))
            for error_path in [shard / "errors.jsonl"]:
                if error_path.exists():
                    with open(error_path, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.rstrip("\n")
                            if line:
                                errors_out.write(line + "\n")
            for chunk in get_chunk_paths(shard):
                with np.load(chunk, allow_pickle=True) as data:
                    records = [json.loads(str(x)) for x in data["records"]]
                    for rec in records:
                        rec["run_row_id"] = row_id
                        row_id += 1
                        raw = dict(rec)
                        raw["status"] = "ok"
                        raw_out.write(json.dumps(raw, ensure_ascii=False) + "\n")
                    arrays: dict[str, Any] = {
                        "records": np.array([json.dumps(r, ensure_ascii=False) for r in records], dtype=object)
                    }
                    for key in data.files:
                        if key != "records":
                            arrays[key] = data[key]
                    path = chunk_dir / f"chunk_{chunk_index:06d}.npz"
                    tmp = path.with_suffix(path.suffix + ".tmp")
                    with open(tmp, "wb") as f:
                        np.savez_compressed(f, **arrays)
                    os.replace(tmp, path)
                    chunk_index += 1
    finally:
        raw_out.close()
        errors_out.close()

    if row_id == 0:
        raise RuntimeError("No records found while merging shards.")
    if summaries:
        merged_summary = (
            pd.concat(summaries, ignore_index=True)
            .groupby("dataset", as_index=False)[["seen", "ok", "failed"]]
            .sum()
        )
        merged_summary.to_csv(output_dir / "summary.csv", index=False)
    log(f"merged shards={len(shard_dirs)} chunks={chunk_index} rows={row_id} into {output_dir}")


def run_qmatrix(args: argparse.Namespace) -> None:
    nmf_parser = build_nmf_arg_parser()
    nmf_args = nmf_parser.parse_args([
        "--output-dir", args.output_dir,
        "--mode", "full",
        "--features-per-block", str(args.nmf_features_per_block),
        "--feature-selection", args.nmf_feature_selection,
        "--n-groups-max", str(args.n_groups_max),
        "--sample-topk-features", str(args.sample_topk_features),
        "--df-min-count", str(args.df_min_count),
        "--df-max-frac", str(args.df_max_frac),
        "--ard-max-iter", str(args.ard_max_iter),
        "--ard-warmup-iter", str(args.ard_warmup_iter),
        "--membership-quantile", str(args.membership_quantile),
        "--min-group-size", str(args.min_group_size),
        "--batch-size", str(args.nmf_batch_size),
    ])
    run_pipeline(nmf_args)
    export_multiclass_outputs_from_qmatrix(Path(args.output_dir))


def group_id_to_cluster_id(value: Any) -> str:
    return str(value).replace("ard_nmf_group_", "cluster_")


def groups_to_clusters(value: Any) -> str:
    if is_missing(value):
        return ""
    return ";".join(group_id_to_cluster_id(x) for x in str(value).split(";") if x)


def export_multiclass_outputs_from_qmatrix(output_dir: Path) -> None:
    q_dir = output_dir / "ard_nmf_sae_multihot_groups"
    item_path = q_dir / "item_group_membership_summary.csv"
    long_path = q_dir / "q_matrix_long_ard_nmf_sae.csv"
    summary_path = q_dir / "ard_nmf_group_summary.csv"
    features_path = q_dir / "ard_nmf_group_features.csv"
    if not item_path.exists() or not long_path.exists():
        raise FileNotFoundError(f"Missing multi-hot Q-matrix outputs under {q_dir}")

    item_df = pd.read_csv(item_path)
    cluster_df = pd.DataFrame({
        "run_row_id": item_df["run_row_id"],
        "dataset": item_df["dataset"],
        "sample_id": item_df["sample_id"],
        "num_clusters": item_df["num_groups"].astype(int),
        "clusters": item_df["groups"].map(groups_to_clusters),
        "scores": item_df.get("scores", ""),
        "membership_sources": item_df.get("membership_sources", ""),
    })
    if "coverage_repaired" in item_df.columns:
        cluster_df["coverage_repaired"] = item_df["coverage_repaired"]
    cluster_df.to_csv(output_dir / "qwen_scope_multiclass_clusters.csv", index=False)

    long_out = output_dir / "qwen_scope_multiclass_clusters_long.csv"
    first = True
    for chunk in pd.read_csv(long_path, chunksize=200_000):
        chunk = chunk.rename(columns={"group_id": "cluster_id"})
        chunk["cluster_id"] = chunk["cluster_id"].map(group_id_to_cluster_id)
        chunk.to_csv(long_out, index=False, mode="w" if first else "a", header=first)
        first = False

    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        summary_df.insert(0, "cluster_id", summary_df["group_id"].map(group_id_to_cluster_id))
        summary_df.to_csv(output_dir / "qwen_scope_multiclass_cluster_summary.csv", index=False)
    if features_path.exists():
        features_df = pd.read_csv(features_path)
        features_df.insert(0, "cluster_id", features_df["group_id"].map(group_id_to_cluster_id))
        features_df.to_csv(output_dir / "qwen_scope_multiclass_cluster_features.csv", index=False)

    cfg = {
        "source": str(q_dir),
        "semantics": "Multi-hot sample-to-cluster memberships exported from SAE-ARD-NMF Q-matrix outputs.",
        "cluster_id_mapping": "cluster_XXXX corresponds to ard_nmf_group_XXXX.",
        "row_file": "qwen_scope_multiclass_clusters.csv",
        "long_file": "qwen_scope_multiclass_clusters_long.csv",
        "summary_file": "qwen_scope_multiclass_cluster_summary.csv",
        "features_file": "qwen_scope_multiclass_cluster_features.csv",
        "rows": int(len(cluster_df)),
        "min_clusters_per_sample": int(cluster_df["num_clusters"].min()) if len(cluster_df) else 0,
        "max_clusters_per_sample": int(cluster_df["num_clusters"].max()) if len(cluster_df) else 0,
    }
    with open(output_dir / "qwen_scope_multiclass_export_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    log(f"multi-cluster outputs exported from Q-matrix: {output_dir / 'qwen_scope_multiclass_clusters.csv'}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="From raw hf_data to Qwen-Scope SAE clusters and ARD-NMF Q-matrix.")
    p.add_argument("--mode", choices=["dry-run", "extract", "merge", "cluster", "qmatrix", "export-clusters", "all"], default="all")
    p.add_argument("--hf-data-root", default=DEFAULT_HF_DATA_ROOT)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--exclude-dataset", nargs="*", default=["Cheers-Training-Data"])
    p.add_argument("--include-dataset", nargs="*", default=[])
    p.add_argument("--merge-input-dirs", nargs="*", default=[])
    p.add_argument("--merge-input-glob", default="")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--sae-path", default=DEFAULT_SAE)
    p.add_argument("--layers", default="0,4,8,12,16,20")
    p.add_argument("--num-layers", type=int, default=24)
    p.add_argument("--view-name", default="sample")
    p.add_argument("--include-csv-tsv", action="store_true", help="Also scan CSV/TSV exports when primary Parquet/JSON files exist.")
    p.add_argument("--device-map", default="auto")
    p.add_argument("--torch-dtype", default="auto")
    p.add_argument("--sae-device", default="")
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--media-mode", choices=["none", "metadata", "load"], default="metadata")
    p.add_argument("--video-num-frames", type=int, default=4)
    p.add_argument("--table-batch-size", type=int, default=512)
    p.add_argument("--sae-top-k", type=int, default=100)
    p.add_argument("--token-chunk-size", type=int, default=256)
    p.add_argument("--record-chunk-size", type=int, default=512)
    p.add_argument("--checkpoint-every", type=int, default=200)
    p.add_argument("--sample-shard-index", type=int, default=0)
    p.add_argument("--sample-shard-count", type=int, default=1)
    p.add_argument("--max-samples-per-dataset", type=int, default=0)
    p.add_argument("--save-chat-text", action="store_true")
    p.add_argument("--add-generation-prompt", action="store_true")
    p.add_argument("--cluster-features-per-block", type=int, default=256)
    p.add_argument("--cluster-pca-components", type=int, default=50)
    p.add_argument("--max-clusters", type=int, default=32)
    p.add_argument("--cluster-membership-mode", choices=["topk", "threshold"], default="topk")
    p.add_argument("--cluster-topk", type=int, default=3)
    p.add_argument("--cluster-score-threshold", type=float, default=0.70)
    p.add_argument("--cluster-min-memberships", type=int, default=1)
    p.add_argument("--cluster-max-memberships", type=int, default=3)
    p.add_argument("--cluster-distance-batch-size", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nmf-features-per-block", type=int, default=512)
    p.add_argument("--nmf-feature-selection", choices=["variance", "global", "idf_mean", "df_mid"], default="variance")
    p.add_argument("--n-groups-max", type=int, default=256)
    p.add_argument("--sample-topk-features", type=int, default=256)
    p.add_argument("--df-min-count", type=int, default=5)
    p.add_argument("--df-max-frac", type=float, default=0.40)
    p.add_argument("--ard-max-iter", type=int, default=500)
    p.add_argument("--ard-warmup-iter", type=int, default=60)
    p.add_argument("--membership-quantile", type=float, default=0.90)
    p.add_argument("--min-group-size", type=int, default=10)
    p.add_argument("--nmf-batch-size", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.sample_shard_count < 1:
        raise ValueError("--sample-shard-count must be >= 1")
    if not (0 <= args.sample_shard_index < args.sample_shard_count):
        raise ValueError("--sample-shard-index must be in [0, sample_shard_count)")
    if args.mode == "dry-run":
        run_dry_run(args)
        return
    if args.mode == "merge":
        run_merge_shards(args)
        return
    if args.mode == "export-clusters":
        export_multiclass_outputs_from_qmatrix(Path(args.output_dir))
        return
    layers = parse_layers(args.layers, args.num_layers)
    if args.mode in {"extract", "all"}:
        run_extract(args, layers)
    if args.mode in {"cluster", "all"}:
        run_multiclass_clustering(args)
    if args.mode in {"qmatrix", "all"}:
        run_qmatrix(args)


if __name__ == "__main__":
    main()
