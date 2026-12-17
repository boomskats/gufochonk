#!/usr/bin/env python3
"""Export NemoChonk Nano MTP (depth=3, 1-layer SparseMQA + Latent Shortcut MoE) sidecar GGUF.

Retains packed MXFP4 routed experts losslessly and quantizes 2D dense projections to Q8_0
(keeping norms, router gate, and biases in F32), matching the trunk GGUF conventions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

DEFAULT_LLAMA_DIR = Path(
    os.environ.get("NEMOCHONK_LLAMA_DIR", str(Path(__file__).resolve().parents[2] / "llama.cpp"))
)
SRC = Path.home() / "models" / "NemoChonk-Nano-95B-A7B-Preview"
OUT = Path.home() / "models" / "NemoChonk-Nano-MTP-MXFP4-Q8_0.gguf"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", nargs="?", type=Path, default=SRC, help="HF checkpoint directory")
    ap.add_argument("out", nargs="?", type=Path, default=OUT, help="Output MTP GGUF path")
    ap.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_DIR, help="Path to llama.cpp checkout")
    return ap.parse_args()


_ARGS = _parse_args()
sys.path.insert(0, str(_ARGS.llama_dir))
sys.path.insert(0, str(_ARGS.llama_dir / "gguf-py"))

import gguf
from conversion.base import ModelBase

TENSOR_MAP = {
    "mtp_norm_e.weight": ("mtp.norm_e.weight", gguf.GGMLQuantizationType.F32),
    "mtp_norm_h.weight": ("mtp.norm_h.weight", gguf.GGMLQuantizationType.F32),
    "mtp_linear.weight": ("mtp.linear.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_norm.weight": ("mtp.norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.attention_norm.weight": ("mtp.attn_norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.attention.wq.weight": ("mtp.attn_q.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.attention.wk.weight": ("mtp.attn_k.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.attention.wv.weight": ("mtp.attn_v.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.attention.wo.weight": ("mtp.attn_output.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.attention.indexer.q_input_norm.weight": ("mtp.indexer.q_norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.attention.indexer.q_input_norm.bias": ("mtp.indexer.q_norm.bias", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.attention.indexer.wq_b.weight": ("mtp.indexer.attn_q_b.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.attention.indexer.wk.weight": ("mtp.indexer.attn_k.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.attention.indexer.k_norm.weight": ("mtp.indexer.k_norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.attention.indexer.k_norm.bias": ("mtp.indexer.k_norm.bias", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.attention.indexer.weights_proj.weight": ("mtp.indexer.proj.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.ffn_norm.weight": ("mtp.ffn_norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.shortcut_moe_pre_norm.weight": ("mtp.ffn_shortcut_norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.gate.weight": ("mtp.ffn_gate_inp.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.router_biases": ("mtp.exp_probs_b.bias", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.routed_expert_down_proj.weight": ("mtp.ffn_routed_down.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.routed_expert_norm.weight": ("mtp.ffn_routed_norm.weight", gguf.GGMLQuantizationType.F32),
    "mtp_layers.0.routed_expert_up_proj.weight": ("mtp.ffn_routed_up.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.shared_experts.w1.weight": ("mtp.ffn_up_shexp.weight", gguf.GGMLQuantizationType.Q8_0),
    "mtp_layers.0.shared_experts.w2.weight": ("mtp.ffn_down_shexp.weight", gguf.GGMLQuantizationType.Q8_0),
}


def main() -> None:
    src = _ARGS.src
    out = _ARGS.out
    partial = out.with_suffix(out.suffix + ".partial")

    idx = json.loads((src / "consolidated.safetensors.index.json").read_text())
    wmap: dict[str, str] = idx["weight_map"]
    params = json.loads((src / "params.json").read_text())
    n_experts = int(params["moe"]["num_experts"])
    assert n_experts == 512

    files: dict[str, object] = {}
    def get_tensor(name: str) -> torch.Tensor:
        fname = wmap[name]
        if fname not in files:
            files[fname] = safe_open(src / fname, framework="pt")
        return files[fname].get_tensor(name)

    writer = gguf.GGUFWriter(partial, arch="mistral5_mtp")
    writer.add_name("NemoChonk Nano 95B A7B Preview MTP")
    writer.add_uint32("mistral5_mtp.depth", int(params["mtp"]["depth"]))
    writer.add_uint32("mistral5_mtp.n_layers", int(params["mtp"]["n_layers"]))
    writer.add_uint32("mistral5_mtp.embedding_length", int(params["dim"]))
    writer.add_uint32("mistral5_mtp.vocab_size", int(params["vocab_size"]))
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4_MOE)

    # 1. Repack 512 MXFP4 routed experts (w1 -> up, w2 -> down)
    for wid, gguf_name in (("w1", "mtp.ffn_up_exps.weight"), ("w2", "mtp.ffn_down_exps.weight")):
        chunks = []
        for eid in range(n_experts):
            w_name = f"mtp_layers.0.experts.{eid}.{wid}.weight"
            s_name = w_name + "_scale"
            packed = ModelBase.repack_mxfp4_blocks(get_tensor(w_name), get_tensor(s_name))
            chunks.append(packed)
        stacked = np.stack(chunks, axis=0)
        shape = gguf.quant_shape_from_byte_shape(stacked.shape, gguf.GGMLQuantizationType.MXFP4)
        print(f"{gguf_name:32s} MXFP4 shape={tuple(reversed(shape))} bytes={stacked.nbytes}", flush=True)
        writer.add_tensor(gguf_name, stacked, raw_dtype=gguf.GGMLQuantizationType.MXFP4)

    # 2. Export dense & norm tensors
    for raw_name, (gguf_name, qtype) in TENSOR_MAP.items():
        t = get_tensor(raw_name).to(torch.float32).numpy()
        data = gguf.quants.quantize(t, qtype) if qtype != gguf.GGMLQuantizationType.F32 else t
        shape = gguf.quant_shape_from_byte_shape(data.shape, qtype) if data.dtype == np.uint8 else data.shape
        print(f"{gguf_name:32s} {qtype.name:5s} shape={tuple(reversed(shape))} bytes={data.nbytes}", flush=True)
        writer.add_tensor(gguf_name, data, raw_dtype=qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    # Validate
    r = gguf.GGUFReader(str(partial))
    counts = Counter(t.tensor_type.name for t in r.tensors)
    print("MTP tensor inventory:", counts)
    assert counts["MXFP4"] == 2 and counts["Q8_0"] == 12 and counts["F32"] == 13
    assert len(r.tensors) == 27
    partial.rename(out)
    print(f"Wrote {out} ({out.stat().st_size / 1e9:.3f} GB)")


if __name__ == "__main__":
    main()
