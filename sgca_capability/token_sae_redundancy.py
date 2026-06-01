#!/usr/bin/env python3
"""
Package-native token-SAE redundancy analysis for 3D / video VQA datasets.

Key design choices in this cleaned version:
1. MetaVQA-Train is removed. Only evaluation-style VQA datasets are included by default.
2. The legacy hidden_mean branch is removed. The only supported representation is:
      token residual hidden -> SAE encoder -> ReLU / TopK -> sample mean -> dataset mean.
3. All samples, including text-only samples, are formatted through the same chat-template path.
4. The output directory is protected against accidental result contamination.
5. Sharded runs can be merged through the token-SAE-only merge path.

Outputs:
- summary.csv
- token_sae_scope_records.jsonl
- raw_inference_records.jsonl
- token_sae_vector_chunks/*.npz
- similarity_token_sae_activation_layer{L}.csv
- similarity_token_sae_rate_layer{L}.csv
- similarity_table_token_sae_activation.csv/.svg
- similarity_table_token_sae_rate.csv/.svg
- sample_clusters_token_sae.csv
- clusters_token_sae_by_dataset.csv
- cluster_quality_token_sae.json/.txt
- clusters_token_sae_pca.svg
- datasets_token_sae_pca.svg
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import sys
import time
import traceback
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

warnings.filterwarnings("ignore", category=DeprecationWarning, message="numpy.core.numeric.*")


DEFAULT_DATASETS = [
    "/home/jiangbaoyang/HuggingFace-Download-Accelerator/dataset/VSI-Bench",
    "/home/jiangbaoyang/HuggingFace-Download-Accelerator/dataset/UrbanVideo-Bench",
    "/home/jiangbaoyang/HuggingFace-Download-Accelerator/dataset/3DSRBench",
    "/home/jiangbaoyang/HuggingFace-Download-Accelerator/dataset/Open3DVQA-v2",
    "/home/jiangbaoyang/HuggingFace-Download-Accelerator/dataset/MV_Robobench",
    "/home/jiangbaoyang/HuggingFace-Download-Accelerator/dataset/MetaVQA-Eval",
]

DEFAULT_MODEL = "/home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/Qwen3.5-2B-Base"
DEFAULT_SAE = "/home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100"
DEFAULT_OUTPUT_DIR = "/home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/redundancy_results/token_sae_eval_clean"


@dataclass(frozen=True)
class ZipRef:
    zip_path: str
    member: str


@dataclass
class Sample:
    dataset: str
    sample_id: str
    text: str = ""
    images: list[Any] = field(default_factory=list)
    videos: list[Any] = field(default_factory=list)


class ZipIndex:
    def __init__(self):
        self._members: dict[str, set[str]] = {}

    def members(self, zip_path: str) -> set[str]:
        if zip_path not in self._members:
            with zipfile.ZipFile(zip_path) as zf:
                self._members[zip_path] = set(zf.namelist())
        return self._members[zip_path]

    def exists(self, zip_path: str, member: str) -> bool:
        return member in self.members(zip_path)


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def dataset_name(path: str) -> str:
    return Path(path).name


def is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def format_options(options: Any) -> str:
    if is_missing(options):
        return ""
    if isinstance(options, str):
        return options
    if isinstance(options, dict):
        rows = []
        for k, v in options.items():
            if not is_missing(v):
                rows.append(f"{k}. {v}")
        return "\n".join(rows)
    if isinstance(options, (list, tuple, np.ndarray)):
        return "\n".join(str(x) for x in options if not is_missing(x))
    return str(options)


def question_text(question: Any, options: Any = None, prefix: str | None = None) -> str:
    parts: list[str] = []
    if prefix and prefix.strip():
        parts.append(prefix.strip())
    if not is_missing(question):
        q = str(question).strip()
        if q:
            parts.append(q)
    opt = format_options(options)
    if opt:
        parts.append("Choices:\n" + opt)
    return "\n\n".join(parts).strip()


def iter_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def find_vsi_video(root: str, obj: dict[str, Any], zip_index: ZipIndex) -> ZipRef | None:
    ds = str(obj.get("dataset") or "").strip()
    scene = str(obj.get("scene_name") or "").strip()
    if not ds or not scene:
        return None
    candidates = [
        (os.path.join(root, f"{ds}.zip"), f"{ds}/{scene}.mp4"),
        (os.path.join(root, f"{ds.lower()}.zip"), f"{ds.lower()}/{scene}.mp4"),
    ]
    for zip_path, member in candidates:
        if os.path.exists(zip_path) and zip_index.exists(zip_path, member):
            return ZipRef(zip_path, member)
    return None


def iter_vsi_bench(root: str, zip_index: ZipIndex) -> Iterable[Sample]:
    path = os.path.join(root, "test.jsonl")
    for obj in iter_jsonl(path):
        text = question_text(
            obj.get("question"),
            obj.get("options"),
            prefix=f"Task type: {obj.get('question_type', '')}".strip(),
        )
        video = find_vsi_video(root, obj, zip_index)
        yield Sample(
            dataset="VSI-Bench",
            sample_id=str(obj.get("id")),
            text=text,
            videos=[video] if video else [],
        )


def iter_urbanvideo_bench(root: str) -> Iterable[Sample]:
    df = pd.read_parquet(os.path.join(root, "MCQ.parquet"))
    video_dir = os.path.join(root, "videos")
    for _, row in df.iterrows():
        video = os.path.join(video_dir, str(row.get("video_id")))
        yield Sample(
            dataset="UrbanVideo-Bench",
            sample_id=str(row.get("Question_id")),
            text=question_text(
                row.get("question"),
                prefix=f"Task category: {row.get('question_category', '')}",
            ),
            videos=[video] if os.path.exists(video) else [],
        )


def image_from_coco_zip(root: str, image_url: str, zip_index: ZipIndex) -> ZipRef | None:
    if not image_url:
        return None
    match = re.search(r"/(train2017|val2017)/([^/?#]+)$", str(image_url))
    if not match:
        return None
    member = f"coco_images/{match.group(1)}/{match.group(2)}"
    zip_path = os.path.join(root, "coco_images.zip")
    if os.path.exists(zip_path) and zip_index.exists(zip_path, member):
        return ZipRef(zip_path, member)
    return None


def iter_3dsrbench(root: str, zip_index: ZipIndex) -> Iterable[Sample]:
    df = pd.read_parquet(os.path.join(root, "3dsrbench_v1-00000-of-00001.parquet"))
    for _, row in df.iterrows():
        options = {k: row.get(k) for k in ["A", "B", "C", "D"] if not is_missing(row.get(k))}
        text = question_text(row.get("question"), options, prefix=f"Category: {row.get('category', '')}")
        img = image_from_coco_zip(root, str(row.get("image_url") or ""), zip_index)
        yield Sample(
            dataset="3DSRBench",
            sample_id=str(row.get("index")),
            text=text,
            images=[img] if img else [],
        )


def iter_open3dvqa(root: str) -> Iterable[Sample]:
    zip_path = os.path.join(root, "O3DVQA.zip")
    with zipfile.ZipFile(zip_path) as zf:
        pkl_members = sorted(n for n in zf.namelist() if n.endswith(".pkl"))
        for member in pkl_members:
            df = pickle.loads(zf.read(member))
            for i, row in df.iterrows():
                captions = row.get("caption")
                if isinstance(captions, (list, tuple)):
                    text = "Captions:\n" + "\n".join(str(x) for x in captions)
                else:
                    text = str(captions or "")
                image = row.get("image")
                yield Sample(
                    dataset="Open3DVQA-v2",
                    sample_id=f"{member}:{i}",
                    text=text,
                    images=[image] if image is not None else [],
                )


def iter_mv_robobench(root: str) -> Iterable[Sample]:
    for qa_path in sorted(Path(root).glob("*/*/*/QA.json")):
        with open(qa_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        images = []
        for item in obj.get("images", []):
            rel = item.get("path")
            if rel:
                path = (qa_path.parent / rel).resolve()
                if path.exists():
                    images.append(str(path))
        yield Sample(
            dataset="MV_Robobench",
            sample_id=str(qa_path.relative_to(root)),
            text=question_text(obj.get("question"), obj.get("options"), prefix=f"Type: {obj.get('type', '')}"),
            images=images,
        )


def iter_metavqa_eval(root: str) -> Iterable[Sample]:
    with open(os.path.join(root, "test.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        obj = data[key]
        images = []
        for rel in obj.get("obs", []):
            path = os.path.join(root, rel)
            if os.path.exists(path):
                images.append(path)
        yield Sample(
            dataset="MetaVQA-Eval",
            sample_id=str(key),
            text=question_text(obj.get("question"), obj.get("options"), prefix=f"Type: {obj.get('type', '')}"),
            images=images,
        )


def iter_samples_for_path(root: str, zip_index: ZipIndex) -> Iterable[Sample]:
    name = dataset_name(root)
    if name == "VSI-Bench":
        yield from iter_vsi_bench(root, zip_index)
    elif name == "UrbanVideo-Bench":
        yield from iter_urbanvideo_bench(root)
    elif name == "3DSRBench":
        yield from iter_3dsrbench(root, zip_index)
    elif name == "Open3DVQA-v2":
        yield from iter_open3dvqa(root)
    elif name == "MV_Robobench":
        yield from iter_mv_robobench(root)
    elif name == "MetaVQA-Eval":
        yield from iter_metavqa_eval(root)
    elif name == "MetaVQA-Train":
        raise ValueError("MetaVQA-Train has been intentionally removed from this analysis script.")
    else:
        raise ValueError(f"Unsupported dataset directory: {root}")


def image_from_ref(ref: Any) -> Image.Image:
    if isinstance(ref, Image.Image):
        return ref.convert("RGB")
    if isinstance(ref, ZipRef):
        with zipfile.ZipFile(ref.zip_path) as zf:
            data = zf.read(ref.member)
        return Image.open(io.BytesIO(data)).convert("RGB")
    if isinstance(ref, bytes):
        return Image.open(io.BytesIO(ref)).convert("RGB")
    if isinstance(ref, np.ndarray):
        return Image.fromarray(ref).convert("RGB")
    return Image.open(str(ref)).convert("RGB")


def extract_video_ref(ref: Any, cache_dir: str) -> str:
    if isinstance(ref, ZipRef):
        digest = hashlib.sha1(f"{ref.zip_path}!{ref.member}".encode("utf-8")).hexdigest()[:12]
        out = os.path.join(cache_dir, "extracted_media", digest, ref.member)
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".tmp"
            with zipfile.ZipFile(ref.zip_path) as zf, open(tmp, "wb") as f:
                f.write(zf.read(ref.member))
            os.replace(tmp, out)
        return out
    return str(ref)


def decode_video_frames(path: str, num_frames: int) -> tuple[list[Image.Image], dict[str, Any]]:
    import av

    num_frames = max(1, int(num_frames))
    frames: list[Image.Image] = []
    meta: dict[str, Any] = {
        "video_path": path,
        "requested_frames": num_frames,
        "decoded_frames": 0,
        "seek_failures": 0,
        "fallback_used": False,
        "sampled_pts": [],
    }
    with av.open(path) as container:
        stream = container.streams.video[0]
        start = int(stream.start_time or 0)
        duration = int(stream.duration or 0)
        targets: list[int] = []
        if duration > 0:
            end = max(start, start + duration - 1)
            targets = np.linspace(start, end, num_frames).round().astype(int).tolist()
        elif container.duration:
            time_base = float(stream.time_base) if stream.time_base else 1.0
            duration_sec = float(container.duration) / float(av.time_base)
            end = start + max(1, int(duration_sec / max(time_base, 1e-9)))
            targets = np.linspace(start, end, num_frames).round().astype(int).tolist()

        if targets:
            seen_pts: set[int] = set()
            for target in targets:
                try:
                    container.seek(int(target), stream=stream, any_frame=False, backward=True)
                    for frame in container.decode(stream):
                        if frame.pts is None or frame.pts >= target or len(frames) == 0:
                            pts_key = int(frame.pts or len(frames))
                            if pts_key not in seen_pts:
                                frames.append(frame.to_image().convert("RGB"))
                                seen_pts.add(pts_key)
                                meta["sampled_pts"].append(pts_key)
                            break
                except Exception:
                    meta["seek_failures"] += 1
                    continue

        if len(frames) < num_frames:
            meta["fallback_used"] = True
            try:
                container.seek(0)
            except Exception:
                pass
            for frame in container.decode(stream):
                if len(frames) >= num_frames:
                    break
                pts_key = int(frame.pts or len(frames))
                frames.append(frame.to_image().convert("RGB"))
                meta["sampled_pts"].append(pts_key)

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")
    meta["decoded_frames"] = len(frames)
    return frames, meta


def media_ref_record(ref: Any) -> dict[str, Any]:
    if isinstance(ref, ZipRef):
        return {"kind": "zip", "zip_path": ref.zip_path, "member": ref.member}
    if isinstance(ref, Image.Image):
        return {"kind": "embedded_pil", "mode": ref.mode, "size": list(ref.size)}
    if isinstance(ref, bytes):
        return {"kind": "embedded_bytes", "size_bytes": len(ref)}
    if isinstance(ref, np.ndarray):
        return {"kind": "embedded_array", "shape": list(ref.shape), "dtype": str(ref.dtype)}
    return {"kind": "path", "path": str(ref)}


def sample_record_base(run_row_id: int, sample: Sample) -> dict[str, Any]:
    return {
        "run_row_id": int(run_row_id),
        "dataset": sample.dataset,
        "sample_id": sample.sample_id,
        "text": sample.text,
        "images": [media_ref_record(x) for x in sample.images],
        "videos": [media_ref_record(x) for x in sample.videos],
    }


def append_jsonl(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def first_real_device(model) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def move_inputs_to_device(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def decoder_layers(model):
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers
    language_model = getattr(base, "language_model", None) if base is not None else None
    if language_model is not None and hasattr(language_model, "layers"):
        return language_model.layers
    raise AttributeError("Could not find decoder layers on model.")


def load_model(model_path: str, device_map: str, dtype: str):
    kwargs = {"device_map": device_map, "torch_dtype": dtype}
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    except Exception as exc:
        print(f"Image-text model load failed ({exc}); falling back to AutoModelForCausalLM.", file=sys.stderr)
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    if getattr(processor, "video_processor", None) is not None:
        processor.video_processor.fps = None
    model.eval()
    return model, tokenizer, processor


def get_sae_path(sae_path: str, layer: int, cache_dir: str) -> str:
    if os.path.isdir(sae_path):
        path = os.path.join(sae_path, f"layer{layer}.sae.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path
    local = snapshot_download(sae_path, cache_dir=os.path.join(cache_dir, "sae_cache"))
    path = os.path.join(local, f"layer{layer}.sae.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def load_sae_weights(
    sae_path: str,
    layers: list[int],
    cache_dir: str,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    expected_input_dim: int | None = None
    expected_width: int | None = None
    for layer in layers:
        path = get_sae_path(sae_path, layer, cache_dir)
        try:
            sae = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            sae = torch.load(path, map_location=device)
        if "W_enc" not in sae or "b_enc" not in sae:
            raise KeyError(f"SAE file {path} must contain W_enc and b_enc")
        w_enc = sae["W_enc"].T.to(device=device, dtype=torch.float32)
        b_enc = sae["b_enc"].to(device=device, dtype=torch.float32)
        if expected_input_dim is None:
            expected_input_dim = int(w_enc.shape[0])
            expected_width = int(b_enc.numel())
        else:
            if int(w_enc.shape[0]) != expected_input_dim:
                raise ValueError("SAE hidden input dimensions differ across layers.")
            if int(b_enc.numel()) != expected_width:
                raise ValueError("SAE widths differ across layers.")
        weights[layer] = (w_enc, b_enc)
    return weights


def sae_width_from_weights(weights: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> int:
    if not weights:
        raise ValueError("No SAE weights loaded.")
    first_layer = next(iter(weights))
    return int(weights[first_layer][1].numel())


def hidden_dim_from_weights(weights: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> int:
    if not weights:
        raise ValueError("No SAE weights loaded.")
    first_layer = next(iter(weights))
    return int(weights[first_layer][0].shape[0])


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
    for layer in out:
        if layer < 0 or layer >= num_layers:
            raise ValueError(f"Layer {layer} out of range [0, {num_layers - 1}]")
    return out


def build_chat_text(tokenizer, sample: Sample, images: list[Image.Image], videos: list[list[Image.Image]], add_generation_prompt: bool) -> str:
    content: list[dict[str, Any]] = []
    for image in images:
        content.append({"type": "image", "image": image})
    for video in videos:
        content.append({"type": "video", "video": video})
    if sample.text.strip():
        content.append({"type": "text", "text": sample.text.strip()})
    if not content:
        content.append({"type": "text", "text": ""})
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def prepare_inputs(
    sample: Sample,
    model,
    tokenizer,
    processor,
    cache_dir: str,
    video_num_frames: int,
    add_generation_prompt: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    images = [image_from_ref(x) for x in sample.images if x is not None]
    video_metas = []
    videos = []
    for ref in sample.videos:
        if ref is None:
            continue
        frames, meta = decode_video_frames(extract_video_ref(ref, cache_dir), video_num_frames)
        videos.append(frames)
        video_metas.append(meta)

    text = build_chat_text(tokenizer, sample, images, videos, add_generation_prompt=add_generation_prompt)
    device = first_real_device(model)
    try:
        inputs = processor(
            text=[text],
            images=images or None,
            videos=videos or None,
            return_tensors="pt",
        )
    except TypeError:
        # Some processors do not accept videos=None or images=None explicitly.
        kwargs: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        if videos:
            kwargs["videos"] = videos
        inputs = processor(**kwargs)
    return move_inputs_to_device(dict(inputs), device), {
        "chat_text": text,
        "video_decode": video_metas,
        "num_images_loaded": len(images),
        "num_videos_loaded": len(videos),
    }


@torch.no_grad()
def capture_token_hiddens(
    model,
    inputs: dict[str, Any],
    layers: list[int],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    captured: dict[int, torch.Tensor] = {}
    handles = []
    stack = decoder_layers(model)
    for layer in layers:
        def make_hook(layer_idx: int):
            def _hook(_module, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = h.detach()[0].to(device=device, dtype=torch.float32)
            return _hook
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


@torch.no_grad()
def generate_prediction(model, tokenizer, inputs: dict[str, Any], max_new_tokens: int) -> tuple[str, list[int]]:
    if max_new_tokens <= 0:
        return "", []
    kwargs = dict(inputs)
    input_ids = kwargs.get("input_ids")
    input_len = int(input_ids.shape[-1]) if torch.is_tensor(input_ids) else 0
    out = model.generate(
        **kwargs,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        use_cache=True,
        pad_token_id=getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None),
    )
    new_ids = out[0, input_len:].detach().cpu().tolist() if input_len else out[0].detach().cpu().tolist()
    return tokenizer.decode(new_ids, skip_special_tokens=True), [int(x) for x in new_ids]


@torch.no_grad()
def token_sae_summary(
    hidden: torch.Tensor,
    w_enc: torch.Tensor,
    b_enc: torch.Tensor,
    top_k: int,
    token_chunk_size: int,
    skip_first_token: bool,
    feature_mode: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    if hidden.ndim != 2:
        raise ValueError(f"Expected hidden with shape [seq, hidden], got {tuple(hidden.shape)}")
    if int(hidden.shape[-1]) != int(w_enc.shape[0]):
        raise ValueError(f"Hidden dim {hidden.shape[-1]} does not match SAE W_enc input dim {w_enc.shape[0]}")
    if skip_first_token and hidden.shape[0] > 1:
        hidden = hidden[1:]
    seq_len = max(1, int(hidden.shape[0]))
    width = int(b_enc.numel())
    sum_act = torch.zeros(width, device=b_enc.device, dtype=torch.float32)
    sum_fire = torch.zeros(width, device=b_enc.device, dtype=torch.float32)
    top_k = min(max(0, int(top_k)), width)
    token_chunk_size = max(1, int(token_chunk_size))

    for start in range(0, hidden.shape[0], token_chunk_size):
        h = hidden[start:start + token_chunk_size]
        acts = torch.relu(h @ w_enc + b_enc)
        if feature_mode == "topk":
            if top_k > 0:
                vals, idx = torch.topk(acts, top_k, dim=-1)
                sparse = torch.zeros_like(acts)
                sparse.scatter_(1, idx, vals)
            else:
                sparse = torch.zeros_like(acts)
        elif feature_mode == "relu":
            sparse = acts
        else:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")
        sum_act += sparse.sum(dim=0)
        sum_fire += (sparse > 0).float().sum(dim=0)
        del acts, sparse

    return (
        (sum_act / seq_len).detach().cpu().numpy().astype(np.float32),
        (sum_fire / seq_len).detach().cpu().numpy().astype(np.float32),
        seq_len,
    )


def init_state(dataset_names: list[str], layers: list[int], sae_width: int) -> dict[str, Any]:
    return {
        name: {
            "seen": 0,
            "ok": 0,
            "failed": 0,
            "scope_failed": 0,
            "generation_failed": 0,
            "activation_sum": {str(layer): np.zeros(sae_width, dtype=np.float64) for layer in layers},
            "rate_sum": {str(layer): np.zeros(sae_width, dtype=np.float64) for layer in layers},
        }
        for name in dataset_names
    }


def save_checkpoint(path: str, state: dict[str, Any], layers: list[int], sae_width: int) -> None:
    os.makedirs(path, exist_ok=True)
    meta = {
        "layers": layers,
        "sae_width": int(sae_width),
        "scope_method": "token_sae_first",
        "datasets": {
            ds: {
                "seen": int(v.get("seen", 0)),
                "ok": int(v.get("ok", 0)),
                "failed": int(v.get("failed", 0)),
                "scope_failed": int(v.get("scope_failed", 0)),
                "generation_failed": int(v.get("generation_failed", 0)),
            }
            for ds, v in state.items()
        },
    }
    arrays = {}
    for ds, info in state.items():
        for layer in layers:
            arrays[f"{safe_name(ds)}__act_layer{layer}"] = info["activation_sum"][str(layer)]
            arrays[f"{safe_name(ds)}__rate_layer{layer}"] = info["rate_sum"][str(layer)]
    tmp_npz = os.path.join(path, "checkpoint_token_sae.npz.tmp")
    with open(tmp_npz, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_npz, os.path.join(path, "checkpoint_token_sae.npz"))
    tmp_json = os.path.join(path, "checkpoint_token_sae.json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp_json, os.path.join(path, "checkpoint_token_sae.json"))


def load_checkpoint(path: str, state: dict[str, Any], layers: list[int], sae_width: int) -> bool:
    meta_path = os.path.join(path, "checkpoint_token_sae.json")
    npz_path = os.path.join(path, "checkpoint_token_sae.npz")
    if not (os.path.exists(meta_path) and os.path.exists(npz_path)):
        return False
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("scope_method") != "token_sae_first":
        raise ValueError(f"Checkpoint {meta_path} is not token_sae_first.")
    if list(meta.get("layers", [])) != list(layers):
        raise ValueError(f"Checkpoint layers {meta.get('layers')} do not match requested layers {layers}.")
    if int(meta.get("sae_width", -1)) != int(sae_width):
        raise ValueError(f"Checkpoint SAE width {meta.get('sae_width')} does not match current width {sae_width}.")
    arrays = np.load(npz_path)
    for ds, info in state.items():
        if ds in meta.get("datasets", {}):
            counts = meta["datasets"][ds]
            for key in ["seen", "ok", "failed", "scope_failed", "generation_failed"]:
                info[key] = int(counts.get(key, 0))
        for layer in layers:
            act_key = f"{safe_name(ds)}__act_layer{layer}"
            rate_key = f"{safe_name(ds)}__rate_layer{layer}"
            if act_key in arrays:
                info["activation_sum"][str(layer)] = arrays[act_key].astype(np.float64)
            if rate_key in arrays:
                info["rate_sum"][str(layer)] = arrays[rate_key].astype(np.float64)
    return True


class TokenSaeChunkWriter:
    def __init__(self, output_dir: str, layers: list[int], chunk_size: int, records_path: str):
        self.output_dir = output_dir
        self.layers = layers
        self.chunk_size = max(1, int(chunk_size))
        self.records_path = records_path
        self.chunk_dir = os.path.join(output_dir, "token_sae_vector_chunks")
        os.makedirs(self.chunk_dir, exist_ok=True)
        self.chunk_index = self._next_chunk_index()
        self.pending_records: list[dict[str, Any]] = []
        self.pending_act: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
        self.pending_rate: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}

    def _next_chunk_index(self) -> int:
        existing = sorted(Path(self.chunk_dir).glob("chunk_*.npz")) if os.path.exists(self.chunk_dir) else []
        if not existing:
            return 0
        last = existing[-1].stem.split("_")[-1]
        return int(last) + 1 if last.isdigit() else len(existing)

    def add(self, record: dict[str, Any], act: dict[int, np.ndarray], rate: dict[int, np.ndarray], top_k: int):
        rec = dict(record)
        rec["scope_method"] = "token_sae_first"
        rec["scope_layers"] = {}
        for layer in self.layers:
            vec = act[layer]
            idx = np.argsort(vec)[::-1][:max(0, int(top_k))]
            rec["scope_layers"][str(layer)] = {
                "activation_norm": float(np.linalg.norm(vec)),
                "top_features": [
                    {"feature": int(i), "activation": float(vec[i]), "activation_rate": float(rate[layer][i])}
                    for i in idx
                    if vec[i] > 0
                ],
            }
            self.pending_act[layer].append(act[layer].astype(np.float16))
            self.pending_rate[layer].append(rate[layer].astype(np.float16))
        self.pending_records.append(rec)
        if len(self.pending_records) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self.pending_records:
            return
        chunk_file = f"chunk_{self.chunk_index:06d}.npz"
        chunk_path = os.path.join(self.chunk_dir, chunk_file)
        arrays: dict[str, Any] = {
            "records": np.array([json.dumps(rec, ensure_ascii=False) for rec in self.pending_records], dtype=object)
        }
        for layer in self.layers:
            arrays[f"act_layer{layer}"] = np.stack(self.pending_act[layer]).astype(np.float16)
            arrays[f"rate_layer{layer}"] = np.stack(self.pending_rate[layer]).astype(np.float16)
        tmp_path = chunk_path + ".tmp"
        with open(tmp_path, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp_path, chunk_path)
        with open(self.records_path, "a", encoding="utf-8") as f:
            for i, rec in enumerate(self.pending_records):
                row = dict(rec)
                row["scope_chunk"] = os.path.relpath(chunk_path, self.output_dir)
                row["scope_chunk_row"] = i
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.chunk_index += 1
        self.pending_records = []
        self.pending_act = {layer: [] for layer in self.layers}
        self.pending_rate = {layer: [] for layer in self.layers}


def load_token_sae_vectors(
    output_dir: str,
    layers: list[int],
    kind: str = "act",
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    chunk_dir = os.path.join(output_dir, "token_sae_vector_chunks")
    records: list[dict[str, Any]] = []
    vectors: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    for chunk_path in sorted(Path(chunk_dir).glob("chunk_*.npz")):
        with np.load(chunk_path, allow_pickle=True) as data:
            records.extend(json.loads(str(x)) for x in data["records"].tolist())
            for layer in layers:
                key = f"{kind}_layer{layer}"
                if key in data:
                    vectors[layer].append(data[key].astype(np.float32))
    return records, {
        layer: (np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.float32))
        for layer, parts in vectors.items()
    }


def load_state_from_output(output_dir: str, layers: list[int], sae_width: int) -> dict[str, Any]:
    meta_path = os.path.join(output_dir, "checkpoint_token_sae.json")
    npz_path = os.path.join(output_dir, "checkpoint_token_sae.npz")
    if not (os.path.exists(meta_path) and os.path.exists(npz_path)):
        raise FileNotFoundError(f"Missing token SAE checkpoint in {output_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if list(meta.get("layers", [])) != list(layers):
        raise ValueError(f"Checkpoint layers in {output_dir} do not match requested layers.")
    if int(meta.get("sae_width", -1)) != int(sae_width):
        raise ValueError(f"Checkpoint SAE width in {output_dir} does not match requested width.")
    arrays = np.load(npz_path)
    state: dict[str, Any] = {}
    for ds, counts in meta.get("datasets", {}).items():
        state[ds] = {
            "seen": int(counts.get("seen", 0)),
            "ok": int(counts.get("ok", 0)),
            "failed": int(counts.get("failed", 0)),
            "scope_failed": int(counts.get("scope_failed", 0)),
            "generation_failed": int(counts.get("generation_failed", 0)),
            "activation_sum": {str(layer): np.zeros(sae_width, dtype=np.float64) for layer in layers},
            "rate_sum": {str(layer): np.zeros(sae_width, dtype=np.float64) for layer in layers},
        }
        for layer in layers:
            act_key = f"{safe_name(ds)}__act_layer{layer}"
            rate_key = f"{safe_name(ds)}__rate_layer{layer}"
            if act_key in arrays:
                state[ds]["activation_sum"][str(layer)] = arrays[act_key].astype(np.float64)
            if rate_key in arrays:
                state[ds]["rate_sum"][str(layer)] = arrays[rate_key].astype(np.float64)
    return state


def cosine_matrix(names: list[str], vectors: dict[str, np.ndarray]) -> pd.DataFrame:
    if not names:
        return pd.DataFrame()
    mat = np.stack([vectors[name] for name in names]).astype(np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sim = mat @ mat.T
    return pd.DataFrame(sim, index=names, columns=names)


def _svg_escape(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _heat_color(value: float, vmin: float, vmax: float) -> str:
    if vmax <= vmin:
        t = 1.0
    else:
        t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
    if t < 0.5:
        u = t / 0.5
        r = int(59 + (245 - 59) * u)
        g = int(130 + (247 - 130) * u)
        b = int(246 + (250 - 246) * u)
    else:
        u = (t - 0.5) / 0.5
        r = int(245 + (220 - 245) * u)
        g = int(247 + (38 - 247) * u)
        b = int(250 + (38 - 250) * u)
    return f"#{r:02x}{g:02x}{b:02x}"


def write_similarity_heatmap(csv_path: str, svg_path: str, title: str) -> None:
    df = pd.read_csv(csv_path, index_col=0)
    names = list(df.index)
    values = df.values.astype(float)
    if values.size == 0:
        return
    n = len(names)
    cell = 76
    left = 210
    top = 120
    width = left + cell * n + 40
    height = top + cell * n + 110
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700">{_svg_escape(title)}</text>',
        f'<text x="{left}" y="70" font-family="Arial, sans-serif" font-size="13" fill="#475569">darker red means higher cosine similarity; blue means lower similarity</text>',
    ]
    for i, name in enumerate(names):
        x = left + i * cell + cell / 2
        parts.append(
            f'<text x="{x}" y="{top - 18}" text-anchor="end" transform="rotate(-42 {x} {top - 18})" '
            f'font-family="Arial, sans-serif" font-size="12" fill="#0f172a">{_svg_escape(name)}</text>'
        )
        y = top + i * cell + cell / 2 + 5
        parts.append(
            f'<text x="{left - 14}" y="{y}" text-anchor="end" font-family="Arial, sans-serif" '
            f'font-size="13" fill="#0f172a">{_svg_escape(name)}</text>'
        )
    for r in range(n):
        for c in range(n):
            value = float(values[r, c])
            x = left + c * cell
            y = top + r * cell
            color = _heat_color(value, vmin, vmax)
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="#e2e8f0"/>')
            parts.append(
                f'<text x="{x + cell / 2}" y="{y + cell / 2 + 5}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="13" fill="#0f172a">{value:.3f}</text>'
            )
    parts.append("</svg>")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def write_token_sae_results(output_dir: str, state: dict[str, Any], layers: list[int], top_k: int) -> None:
    names = list(state.keys())
    pd.DataFrame([
        {
            "dataset": ds,
            "seen": int(info.get("seen", 0)),
            "ok": int(info.get("ok", 0)),
            "failed": int(info.get("failed", 0)),
            "scope_failed": int(info.get("scope_failed", 0)),
            "generation_failed": int(info.get("generation_failed", 0)),
        }
        for ds, info in state.items()
    ]).to_csv(os.path.join(output_dir, "summary.csv"), index=False)

    act_tables = []
    rate_tables = []
    for layer in layers:
        act_vectors = {
            ds: (info["activation_sum"][str(layer)] / max(1, info["ok"])).astype(np.float32)
            for ds, info in state.items()
        }
        rate_vectors = {
            ds: (info["rate_sum"][str(layer)] / max(1, info["ok"])).astype(np.float32)
            for ds, info in state.items()
        }
        act_df = cosine_matrix(names, act_vectors)
        rate_df = cosine_matrix(names, rate_vectors)
        act_df.to_csv(os.path.join(output_dir, f"similarity_token_sae_activation_layer{layer}.csv"))
        rate_df.to_csv(os.path.join(output_dir, f"similarity_token_sae_rate_layer{layer}.csv"))
        act_tables.append(act_df.values)
        rate_tables.append(rate_df.values)

        rows = []
        for ds, vec in act_vectors.items():
            idx = np.argsort(vec)[::-1][:max(0, int(top_k))]
            for rank, feat_idx in enumerate(idx, 1):
                val = float(vec[feat_idx])
                if val <= 0:
                    continue
                rows.append({"dataset": ds, "rank": rank, "feature": int(feat_idx), "mean_activation": val})
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, f"top_token_sae_features_layer{layer}.csv"), index=False)

    if act_tables:
        act_path = os.path.join(output_dir, "similarity_table_token_sae_activation.csv")
        pd.DataFrame(np.mean(np.stack(act_tables), axis=0), index=names, columns=names).to_csv(act_path)
        write_similarity_heatmap(
            act_path,
            os.path.join(output_dir, "similarity_table_token_sae_activation.svg"),
            "Token-SAE mean activation similarity",
        )
    if rate_tables:
        rate_path = os.path.join(output_dir, "similarity_table_token_sae_rate.csv")
        pd.DataFrame(np.mean(np.stack(rate_tables), axis=0), index=names, columns=names).to_csv(rate_path)
        write_similarity_heatmap(
            rate_path,
            os.path.join(output_dir, "similarity_table_token_sae_rate.svg"),
            "Token-SAE activation-rate similarity",
        )


def pca_projection(features: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    if features.shape[0] == 0:
        return np.zeros((0, n_components), dtype=np.float32), np.zeros(n_components, dtype=np.float32)
    x = features.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x = x / norms
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    if x.shape[0] == 1:
        return np.zeros((1, n_components), dtype=np.float32), np.zeros(n_components, dtype=np.float32)
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(vals)[::-1]
    keep = order[: min(n_components, vecs.shape[1])]
    selected_vals = vals[keep]
    selected_vecs = vecs[:, keep].astype(np.float32)
    projected = xc @ selected_vecs
    if projected.shape[1] < n_components:
        pad = np.zeros((projected.shape[0], n_components - projected.shape[1]), dtype=np.float32)
        projected = np.concatenate([projected, pad], axis=1)
    total = float(np.maximum(vals.sum(), 1e-12))
    explained = np.zeros(n_components, dtype=np.float32)
    explained[: len(selected_vals)] = (selected_vals / total).astype(np.float32)
    return projected.astype(np.float32), explained


def _squared_distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return (
        np.sum(x * x, axis=1, keepdims=True)
        + np.sum(centers * centers, axis=1, keepdims=True).T
        - 2.0 * (x @ centers.T)
    )


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iterations: int = 30) -> tuple[np.ndarray, np.ndarray, float]:
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, x.shape[1]), dtype=np.float32), 0.0
    k = max(1, min(int(k), n))
    centers = np.empty((k, x.shape[1]), dtype=np.float32)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    closest = _squared_distances(x, centers[:1]).reshape(-1)
    for i in range(1, k):
        total = float(np.maximum(closest.sum(), 1e-12))
        idx = int(np.searchsorted(np.cumsum(closest / total), rng.random()))
        idx = min(idx, n - 1)
        centers[i] = x[idx]
        closest = np.minimum(closest, _squared_distances(x, centers[i:i + 1]).reshape(-1))

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iterations):
        distances = _squared_distances(x, centers)
        new_labels = np.argmin(distances, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                centers[i] = x[mask].mean(axis=0)
            else:
                centers[i] = x[int(rng.integers(0, n))]
    final_distances = _squared_distances(x, centers)
    labels = np.argmin(final_distances, axis=1).astype(np.int32)
    inertia = float(np.take_along_axis(final_distances, labels[:, None], axis=1).sum())
    return labels, centers, inertia


def approximate_silhouette(x: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    if x.shape[0] == 0 or len(set(labels.tolist())) < 2:
        return 0.0
    distances = np.sqrt(np.maximum(_squared_distances(x, centers), 0.0))
    assigned = distances[np.arange(x.shape[0]), labels]
    distances[np.arange(x.shape[0]), labels] = np.inf
    nearest_other = np.min(distances, axis=1)
    denom = np.maximum(assigned, nearest_other)
    denom[denom == 0] = 1.0
    return float(np.mean((nearest_other - assigned) / denom))


def choose_kmeans(features: np.ndarray, max_clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = features.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, features.shape[1]), dtype=np.float32), {"best_k": 0}
    if n == 1:
        return np.zeros(1, dtype=np.int32), features.copy(), {"best_k": 1, "candidate_scores": [], "approx_silhouette": 0.0, "verdict": "weak"}
    fit_n = min(n, 12000)
    fit_idx = np.sort(rng.choice(n, size=fit_n, replace=False)) if n > fit_n else np.arange(n)
    fit_x = features[fit_idx]
    upper = max(2, min(int(max_clusters), n, 20))
    candidates = sorted(set([2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20]))
    candidates = [k for k in candidates if 1 < k <= upper]
    best = None
    scores = []
    for k in candidates:
        labels, centers, inertia = kmeans(fit_x, k, rng, iterations=25)
        score = approximate_silhouette(fit_x, labels, centers)
        scores.append({"k": k, "approx_silhouette": score, "sample_inertia": inertia})
        if best is None or score > best[0]:
            best = (score, k, centers)
    if best is None:
        labels = np.zeros(n, dtype=np.int32)
        centers = features.mean(axis=0, keepdims=True)
        return labels, centers, {"best_k": 1, "candidate_scores": []}

    _best_score, best_k, centers = best
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(12):
        distances = _squared_distances(features, centers)
        labels = np.argmin(distances, axis=1).astype(np.int32)
        for i in range(best_k):
            mask = labels == i
            if np.any(mask):
                centers[i] = features[mask].mean(axis=0)
    full_score = approximate_silhouette(features[fit_idx], labels[fit_idx], centers)
    quality = {
        "best_k": int(best_k),
        "candidate_scores": scores,
        "approx_silhouette": float(full_score),
        "fit_sample_size": int(fit_n),
        "verdict": "clear" if full_score >= 0.35 else ("moderate" if full_score >= 0.20 else "weak"),
        "note": "Approximate silhouette is for exploratory visualization, not a formal redundancy metric.",
    }
    return labels, centers, quality


def cluster_palette(n: int) -> list[str]:
    base = [
        "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#be123c",
        "#4f46e5", "#65a30d", "#c026d3", "#0d9488", "#b45309", "#64748b", "#1d4ed8",
        "#db2777", "#15803d", "#7c3aed", "#ca8a04", "#0284c7", "#475569",
    ]
    return [base[i % len(base)] for i in range(n)]


def write_cluster_svg(records: list[dict[str, Any]], coords: np.ndarray, labels: np.ndarray, svg_path: str, title: str) -> None:
    if coords.shape[0] == 0:
        return
    width, height = 1280, 860
    left, right, top, bottom = 80, 260, 70, 80
    x = coords[:, 0]
    y = coords[:, 1]
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    px = left + (x - xmin) / (xmax - xmin) * (width - left - right)
    py = height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)
    n_clusters = int(labels.max()) + 1 if labels.size else 0
    colors = cluster_palette(max(1, n_clusters))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="80" y="38" font-family="Arial, sans-serif" font-size="24" font-weight="700">{_svg_escape(title)}</text>',
        '<text x="80" y="62" font-family="Arial, sans-serif" font-size="13" fill="#475569">PCA projection of selected token-SAE features; colors are cluster labels</text>',
        f'<rect x="{left}" y="{top}" width="{width - left - right}" height="{height - top - bottom}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    order = np.argsort(labels)
    for idx in order:
        color = colors[int(labels[idx]) % len(colors)]
        tip = f"{records[idx].get('dataset')} / {records[idx].get('sample_id')} / cluster {int(labels[idx])}"
        parts.append(
            f'<circle cx="{float(px[idx]):.2f}" cy="{float(py[idx]):.2f}" r="2.4" fill="{color}" fill-opacity="0.58">'
            f'<title>{_svg_escape(tip)}</title></circle>'
        )
    legend_x = width - right + 30
    legend_y = top + 6
    for i in range(n_clusters):
        y0 = legend_y + i * 24
        parts.append(f'<rect x="{legend_x}" y="{y0}" width="13" height="13" fill="{colors[i]}"/>')
        parts.append(
            f'<text x="{legend_x + 20}" y="{y0 + 11}" font-family="Arial, sans-serif" '
            f'font-size="12" fill="#0f172a">cluster {i}</text>'
        )
    parts.append("</svg>")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def write_dataset_svg(records: list[dict[str, Any]], coords: np.ndarray, svg_path: str) -> None:
    if coords.shape[0] == 0:
        return
    names = sorted(set(str(r.get("dataset")) for r in records))
    name_to_idx = {name: i for i, name in enumerate(names)}
    labels = np.array([name_to_idx[str(r.get("dataset"))] for r in records], dtype=np.int32)
    write_cluster_svg(records, coords, labels, svg_path, "Dataset labels on token-SAE PCA")


def select_features(
    vectors: np.ndarray,
    records: list[dict[str, Any]],
    selected_feature_count: int,
    mode: str,
) -> np.ndarray:
    n_features = vectors.shape[1]
    count = max(1, min(int(selected_feature_count), n_features))
    if mode == "global":
        scores = vectors.sum(axis=0, dtype=np.float64)
        return np.argsort(scores)[::-1][:count]
    if mode == "variance":
        scores = vectors.var(axis=0).astype(np.float64)
        return np.argsort(scores)[::-1][:count]
    if mode == "balanced":
        datasets = sorted(set(str(r.get("dataset")) for r in records))
        per_ds = max(1, int(np.ceil(count / max(1, len(datasets)))))
        selected: list[int] = []
        selected_set: set[int] = set()
        for ds in datasets:
            mask = np.array([str(r.get("dataset")) == ds for r in records], dtype=bool)
            if not np.any(mask):
                continue
            scores = vectors[mask].mean(axis=0, dtype=np.float64)
            for feat in np.argsort(scores)[::-1][:per_ds]:
                feat = int(feat)
                if feat not in selected_set:
                    selected.append(feat)
                    selected_set.add(feat)
                    if len(selected) >= count:
                        return np.array(selected, dtype=np.int64)
        if len(selected) < count:
            global_scores = vectors.sum(axis=0, dtype=np.float64)
            for feat in np.argsort(global_scores)[::-1]:
                feat = int(feat)
                if feat not in selected_set:
                    selected.append(feat)
                    selected_set.add(feat)
                    if len(selected) >= count:
                        break
        return np.array(selected, dtype=np.int64)
    raise ValueError(f"Unsupported feature selection mode: {mode}")


def finalize_clusters(
    output_dir: str,
    layers: list[int],
    selected_feature_count: int,
    feature_selection: str,
    pca_components: int,
    max_clusters: int,
    seed: int,
    cluster_layer: int | None = None,
) -> None:
    records, vectors_by_layer = load_token_sae_vectors(output_dir, layers, kind="act")
    if not records:
        return
    layer = layers[0] if cluster_layer is None else cluster_layer
    if layer not in vectors_by_layer or vectors_by_layer[layer].shape[0] == 0:
        return
    vectors = vectors_by_layer[layer]
    selected = select_features(vectors, records, selected_feature_count, feature_selection)
    selected_scores = vectors[:, selected].sum(axis=0, dtype=np.float64)
    pd.DataFrame({
        "rank": np.arange(1, len(selected) + 1),
        "feature": selected.astype(int),
        "total_activation": selected_scores,
        "selection_mode": feature_selection,
    }).to_csv(os.path.join(output_dir, f"selected_token_sae_features_layer{layer}.csv"), index=False)

    x = vectors[:, selected].astype(np.float32)
    pca, explained = pca_projection(x, max(2, pca_components))
    cluster_features = pca[:, : max(2, min(pca_components, pca.shape[1]))]
    labels, _centers, quality = choose_kmeans(cluster_features, max_clusters, seed)
    coords = pca[:, :2]

    raw_records = []
    raw_path = os.path.join(output_dir, "raw_inference_records.jsonl")
    if os.path.exists(raw_path):
        raw_records = [json.loads(line) for line in open(raw_path, "r", encoding="utf-8") if line.strip()]
    if not raw_records:
        raw_records = [
            {"run_row_id": rec["run_row_id"], "dataset": rec["dataset"], "sample_id": rec["sample_id"], "status": "ok"}
            for rec in records
        ]

    label_by_row = {int(rec["run_row_id"]): int(labels[i]) for i, rec in enumerate(records)}
    coord_by_row = {int(rec["run_row_id"]): (float(coords[i, 0]), float(coords[i, 1])) for i, rec in enumerate(records)}
    with open(os.path.join(output_dir, "sample_clusters_token_sae.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["run_row_id", "dataset", "sample_id", "status", "cluster", "pca_x", "pca_y"],
        )
        writer.writeheader()
        for rec in raw_records:
            row = int(rec["run_row_id"])
            x0, y0 = coord_by_row.get(row, ("", ""))
            writer.writerow({
                "run_row_id": row,
                "dataset": rec.get("dataset"),
                "sample_id": rec.get("sample_id"),
                "status": rec.get("status"),
                "cluster": label_by_row.get(row, -1),
                "pca_x": x0,
                "pca_y": y0,
            })

    crosstab_rows = []
    for dataset in sorted(set(r["dataset"] for r in records)):
        mask = np.array([r["dataset"] == dataset for r in records])
        counts = np.bincount(labels[mask], minlength=int(labels.max()) + 1 if labels.size else 1)
        row = {"dataset": dataset, "total_ok": int(mask.sum())}
        row.update({f"cluster_{i}": int(v) for i, v in enumerate(counts)})
        crosstab_rows.append(row)
    pd.DataFrame(crosstab_rows).to_csv(os.path.join(output_dir, "clusters_token_sae_by_dataset.csv"), index=False)

    cluster_sizes = np.bincount(labels, minlength=int(labels.max()) + 1 if labels.size else 1).tolist()
    majority_sum = 0
    for i in range(len(cluster_sizes)):
        ds_counts: dict[str, int] = {}
        for rec, label in zip(records, labels):
            if int(label) == i:
                ds_counts[rec["dataset"]] = ds_counts.get(rec["dataset"], 0) + 1
        majority_sum += max(ds_counts.values()) if ds_counts else 0
    quality.update({
        "layer": int(layer),
        "num_ok_samples": int(len(records)),
        "feature_space": "token-level SAE mean activation",
        "feature_selection": feature_selection,
        "selected_feature_count": int(len(selected)),
        "cluster_sizes": [int(x) for x in cluster_sizes],
        "pca_explained_variance_ratio": [float(x) for x in explained[: min(10, len(explained))]],
        "dataset_cluster_purity": float(majority_sum / max(1, len(records))),
    })
    with open(os.path.join(output_dir, "cluster_quality_token_sae.json"), "w", encoding="utf-8") as f:
        json.dump(quality, f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, "cluster_quality_token_sae_report.txt"), "w", encoding="utf-8") as f:
        f.write(
            f"Cluster visualization verdict: {quality['verdict']}\n"
            f"Approximate silhouette: {quality.get('approx_silhouette', 0):.4f}\n"
            f"Best k: {quality.get('best_k')}\n"
            f"Dataset-cluster purity: {quality.get('dataset_cluster_purity', 0):.4f}\n"
            f"Feature selection: {feature_selection}\n"
            f"Feature space: {quality['feature_space']}\n"
            "Interpretation: clear >= 0.35, moderate >= 0.20, otherwise weak.\n"
            "Warning: this is exploratory visualization, not a formal redundancy score.\n"
        )
    write_cluster_svg(records, coords, labels, os.path.join(output_dir, "clusters_token_sae_pca.svg"), "Token-SAE sample clustering")
    write_dataset_svg(records, coords, os.path.join(output_dir, "datasets_token_sae_pca.svg"))


def count_samples(dataset_paths: list[str]) -> dict[str, int]:
    zip_index = ZipIndex()
    counts = {}
    for root in dataset_paths:
        name = dataset_name(root)
        n = 0
        for _sample in iter_samples_for_path(root, zip_index):
            n += 1
        counts[name] = n
    return counts


def ensure_clean_output_dir(output_dir: str, resume: bool, overwrite: bool, merge: bool, dry_run: bool) -> None:
    if dry_run:
        return
    path = Path(output_dir)
    if overwrite and path.exists():
        if str(path.resolve()) in ["/", str(Path.home().resolve())]:
            raise ValueError(f"Refusing to overwrite dangerous path: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    if resume or merge:
        return
    protected = [p for p in path.iterdir() if p.name not in [".cache"]]
    if protected:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Use --resume to continue, --overwrite to delete it, or choose a new --output-dir."
        )


def run_dataset(args, layers: list[int]) -> None:
    dataset_paths = [str(Path(x).resolve()) for x in args.datasets]
    dataset_names = [dataset_name(p) for p in dataset_paths]
    cache_dir = os.path.join(args.output_dir, ".cache")
    os.makedirs(cache_dir, exist_ok=True)

    model, tokenizer, processor = load_model(args.model, args.device_map, args.torch_dtype)
    scope_device = torch.device(args.sae_device if args.sae_device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    sae_weights = load_sae_weights(args.sae_path, layers, cache_dir, scope_device)
    sae_width = sae_width_from_weights(sae_weights)
    hidden_dim = hidden_dim_from_weights(sae_weights)
    model_hidden = getattr(getattr(model, "config", None), "hidden_size", None)
    if model_hidden is not None and int(model_hidden) != int(hidden_dim):
        print(
            f"Warning: model.config.hidden_size={model_hidden} but SAE input dim={hidden_dim}. "
            "This may be valid for wrapped multimodal configs, but verify the SAE/model pair.",
            file=sys.stderr,
        )

    state = init_state(dataset_names, layers, sae_width)
    if args.resume and load_checkpoint(args.output_dir, state, layers, sae_width):
        print(f"Resumed token-SAE checkpoint from {args.output_dir}")

    zip_index = ZipIndex()
    raw_path = os.path.join(args.output_dir, "raw_inference_records.jsonl")
    scope_path = os.path.join(args.output_dir, "token_sae_scope_records.jsonl")
    writer = TokenSaeChunkWriter(args.output_dir, layers, args.record_chunk_size, scope_path)
    run_row_id = sum(int(v["seen"]) for v in state.values()) if args.resume else 0
    started = time.time()

    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as f:
        cfg = vars(args).copy()
        cfg["effective_datasets"] = dataset_paths
        cfg["effective_layers"] = layers
        cfg["sae_width_inferred"] = sae_width
        cfg["sae_hidden_dim_inferred"] = hidden_dim
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    for root in dataset_paths:
        ds = dataset_name(root)
        done_to_skip = int(state[ds]["seen"]) if args.resume else 0
        pbar = tqdm(desc=ds, unit="sample")
        local_seen = 0
        for sample_ordinal, sample in enumerate(iter_samples_for_path(root, zip_index)):
            if args.sample_shard_count > 1 and sample_ordinal % args.sample_shard_count != args.sample_shard_index:
                continue
            if done_to_skip > 0:
                done_to_skip -= 1
                continue
            if args.max_samples_per_dataset and local_seen >= args.max_samples_per_dataset:
                break
            local_seen += 1
            row_id = run_row_id
            run_row_id += 1
            state[ds]["seen"] += 1
            rec = sample_record_base(row_id, sample)
            rec["scope_method"] = "token_sae_first"
            sample_started = time.time()
            try:
                inputs, input_meta = prepare_inputs(
                    sample,
                    model,
                    tokenizer,
                    processor,
                    cache_dir,
                    args.video_num_frames,
                    args.add_generation_prompt,
                )
                rec["input_keys"] = sorted(inputs.keys())
                rec["input_token_count"] = int(inputs["input_ids"].numel()) if "input_ids" in inputs else 0
                rec["num_images_loaded"] = input_meta["num_images_loaded"]
                rec["num_videos_loaded"] = input_meta["num_videos_loaded"]
                rec["video_decode"] = input_meta["video_decode"]
                if args.save_chat_text:
                    rec["chat_text"] = input_meta["chat_text"]

                hiddens = capture_token_hiddens(model, inputs, layers, scope_device)

                generated_text = ""
                generated_token_ids: list[int] = []
                generation_error = None
                if args.max_new_tokens > 0:
                    try:
                        generated_text, generated_token_ids = generate_prediction(
                            model, tokenizer, inputs, args.max_new_tokens
                        )
                    except Exception as gen_exc:
                        generation_error = repr(gen_exc)
                        state[ds]["generation_failed"] += 1

                act_by_layer = {}
                rate_by_layer = {}
                seq_by_layer = {}
                try:
                    for layer in layers:
                        w_enc, b_enc = sae_weights[layer]
                        act, rate, seq_len = token_sae_summary(
                            hiddens[layer],
                            w_enc,
                            b_enc,
                            args.sae_top_k,
                            args.token_chunk_size,
                            args.skip_first_token,
                            args.feature_mode,
                        )
                        act_by_layer[layer] = act
                        rate_by_layer[layer] = rate
                        seq_by_layer[str(layer)] = seq_len
                        state[ds]["activation_sum"][str(layer)] += act.astype(np.float64)
                        state[ds]["rate_sum"][str(layer)] += rate.astype(np.float64)
                except Exception:
                    state[ds]["scope_failed"] += 1
                    raise

                state[ds]["ok"] += 1
                rec.update({
                    "status": "ok",
                    "generated_text": generated_text,
                    "generated_token_ids": generated_token_ids,
                    "generation_error": generation_error,
                    "seq_len_by_layer": seq_by_layer,
                    "elapsed_sec": round(time.time() - sample_started, 4),
                })
                append_jsonl(raw_path, rec)
                writer.add(
                    {"run_row_id": row_id, "dataset": sample.dataset, "sample_id": sample.sample_id},
                    act_by_layer,
                    rate_by_layer,
                    args.scope_top_k,
                )
            except Exception as exc:
                state[ds]["failed"] += 1
                rec.update({
                    "status": "failed",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(limit=8),
                    "elapsed_sec": round(time.time() - sample_started, 4),
                })
                append_jsonl(raw_path, rec)
                append_jsonl(os.path.join(args.output_dir, "errors.jsonl"), rec)
            finally:
                pbar.update(1)
                if state[ds]["seen"] % args.checkpoint_every == 0:
                    writer.flush()
                    save_checkpoint(args.output_dir, state, layers, sae_width)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        pbar.close()
        writer.flush()
        save_checkpoint(args.output_dir, state, layers, sae_width)

    writer.flush()
    save_checkpoint(args.output_dir, state, layers, sae_width)
    write_token_sae_results(args.output_dir, state, layers, args.sae_top_k)
    cluster_layer = layers[0] if args.cluster_layer < 0 else args.cluster_layer
    finalize_clusters(
        args.output_dir,
        layers,
        args.sae_cluster_features,
        args.feature_selection,
        args.pca_components,
        args.max_clusters,
        args.seed,
        cluster_layer=cluster_layer,
    )
    print(f"Done token-SAE scope in {(time.time() - started) / 3600:.2f}h")
    print(f"Main activation similarity table: {os.path.join(args.output_dir, 'similarity_table_token_sae_activation.csv')}")


def merge_output_dirs(args, layers: list[int]) -> None:
    cache_dir = os.path.join(args.output_dir, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    scope_device = torch.device(args.sae_device if args.sae_device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    sae_weights = load_sae_weights(args.sae_path, layers, cache_dir, scope_device)
    sae_width = sae_width_from_weights(sae_weights)

    state: dict[str, Any] = {}
    raw_out = os.path.join(args.output_dir, "raw_inference_records.jsonl")
    scope_out = os.path.join(args.output_dir, "token_sae_scope_records.jsonl")
    open(raw_out, "w", encoding="utf-8").close()
    open(scope_out, "w", encoding="utf-8").close()
    chunk_dir = os.path.join(args.output_dir, "token_sae_vector_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    merged_records: list[dict[str, Any]] = []
    act_parts = {layer: [] for layer in layers}
    rate_parts = {layer: [] for layer in layers}
    next_row = 0

    for src in args.merge_output_dirs:
        src = str(Path(src).resolve())
        src_state = load_state_from_output(src, layers, sae_width)
        for ds, info in src_state.items():
            if ds not in state:
                state[ds] = {
                    "seen": 0,
                    "ok": 0,
                    "failed": 0,
                    "scope_failed": 0,
                    "generation_failed": 0,
                    "activation_sum": {str(layer): np.zeros(sae_width, dtype=np.float64) for layer in layers},
                    "rate_sum": {str(layer): np.zeros(sae_width, dtype=np.float64) for layer in layers},
                }
            for key in ["seen", "ok", "failed", "scope_failed", "generation_failed"]:
                state[ds][key] += int(info.get(key, 0))
            for layer in layers:
                state[ds]["activation_sum"][str(layer)] += info["activation_sum"][str(layer)]
                state[ds]["rate_sum"][str(layer)] += info["rate_sum"][str(layer)]

        records, act = load_token_sae_vectors(src, layers, kind="act")
        _records, rate = load_token_sae_vectors(src, layers, kind="rate")
        if len(records) != len(_records):
            raise ValueError(f"Act/rate record count mismatch in {src}")

        for i, rec in enumerate(records):
            row = dict(rec)
            local_row = int(row["run_row_id"])
            row["source_output_dir"] = src
            row["local_run_row_id"] = local_row
            row["run_row_id"] = next_row
            row["scope_chunk"] = os.path.join("token_sae_vector_chunks", "chunk_000000.npz")
            row["scope_chunk_row"] = next_row
            merged_records.append(row)
            append_jsonl(raw_out, {
                "run_row_id": next_row,
                "dataset": row["dataset"],
                "sample_id": row["sample_id"],
                "status": "ok",
                "source_output_dir": src,
                "local_run_row_id": local_row,
            })
            append_jsonl(scope_out, row)
            next_row += 1

        for layer in layers:
            if act[layer].shape[0] > 0:
                act_parts[layer].append(act[layer])
                rate_parts[layer].append(rate[layer])

    arrays: dict[str, Any] = {
        "records": np.array([json.dumps(rec, ensure_ascii=False) for rec in merged_records], dtype=object)
    }
    for layer in layers:
        if act_parts[layer]:
            arrays[f"act_layer{layer}"] = np.concatenate(act_parts[layer], axis=0).astype(np.float16)
            arrays[f"rate_layer{layer}"] = np.concatenate(rate_parts[layer], axis=0).astype(np.float16)
        else:
            arrays[f"act_layer{layer}"] = np.zeros((0, sae_width), dtype=np.float16)
            arrays[f"rate_layer{layer}"] = np.zeros((0, sae_width), dtype=np.float16)
    with open(os.path.join(chunk_dir, "chunk_000000.npz"), "wb") as f:
        np.savez(f, **arrays)

    with open(os.path.join(args.output_dir, "merge_config.json"), "w", encoding="utf-8") as f:
        json.dump({"source_dirs": args.merge_output_dirs, "layers": layers, "sae_width": sae_width}, f, ensure_ascii=False, indent=2)

    save_checkpoint(args.output_dir, state, layers, sae_width)
    write_token_sae_results(args.output_dir, state, layers, args.sae_top_k)
    cluster_layer = layers[0] if args.cluster_layer < 0 else args.cluster_layer
    finalize_clusters(
        args.output_dir,
        layers,
        args.sae_cluster_features,
        args.feature_selection,
        args.pca_components,
        args.max_clusters,
        args.seed,
        cluster_layer=cluster_layer,
    )
    print(f"Merged {len(args.merge_output_dirs)} output dirs into {args.output_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean QwenScope token-SAE redundancy analysis for multimodal VQA datasets.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sae-path", default=DEFAULT_SAE)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--merge-output-dirs", nargs="*", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)

    parser.add_argument("--layers", default="10", help="Layer spec, e.g. 10, 0,6,12,18,23, or all.")
    parser.add_argument("--num-layers", type=int, default=24)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--sae-device", default="", help="Device for SAE projection, e.g. cuda:0 or cpu. Default: cuda:0 if available.")

    parser.add_argument("--video-num-frames", type=int, default=8)
    parser.add_argument("--sae-top-k", type=int, default=100, help="Top-k SAE features retained per token when --feature-mode=topk.")
    parser.add_argument("--scope-top-k", type=int, default=32, help="Top-k features written into per-sample JSON records.")
    parser.add_argument("--token-chunk-size", type=int, default=256)
    parser.add_argument("--feature-mode", choices=["topk", "relu"], default="topk")
    parser.add_argument("--skip-first-token", action="store_true")

    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--record-chunk-size", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=0, help="Default 0: do not generate; this script mainly analyzes input/prefill activations.")
    parser.add_argument("--add-generation-prompt", action="store_true", help="Add assistant generation prompt to the chat template. Keep off for pure input-side analysis.")
    parser.add_argument("--save-chat-text", action="store_true", help="Save rendered chat text in raw records for debugging. This can make logs large.")

    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--max-clusters", type=int, default=20)
    parser.add_argument("--sae-cluster-features", type=int, default=2048)
    parser.add_argument("--feature-selection", choices=["balanced", "global", "variance"], default="balanced")
    parser.add_argument("--cluster-layer", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--sample-shard-index", type=int, default=0)
    parser.add_argument("--sample-shard-count", type=int, default=1)
    parser.add_argument("--max-samples-per-dataset", type=int, default=0)

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.sample_shard_count < 1:
        raise ValueError("--sample-shard-count must be >= 1")
    if args.sample_shard_index < 0 or args.sample_shard_index >= args.sample_shard_count:
        raise ValueError("--sample-shard-index must be in [0, sample_shard_count)")
    if any(dataset_name(x) == "MetaVQA-Train" for x in args.datasets):
        raise ValueError("MetaVQA-Train has been removed. Delete it from --datasets.")

    layers = parse_layers(args.layers, args.num_layers)
    ensure_clean_output_dir(
        args.output_dir,
        resume=args.resume,
        overwrite=args.overwrite,
        merge=bool(args.merge_output_dirs),
        dry_run=args.dry_run,
    )

    if args.dry_run:
        dataset_paths = [str(Path(x).resolve()) for x in args.datasets]
        print(json.dumps(count_samples(dataset_paths), ensure_ascii=False, indent=2))
        return

    if args.merge_output_dirs:
        merge_output_dirs(args, layers)
        return

    run_dataset(args, layers)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(traceback.format_exc(), file=sys.stderr)
        raise
