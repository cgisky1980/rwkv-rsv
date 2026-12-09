# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "safetensors", "torch"]
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# priority = "explicit"
# ///
"""训练器 state 导出（.pth，BF16 [H,V,K]）→ rwkv-rsv 模式 state（.safetensors，F32）。

只接受 `blocks.N.att.time_state` 张量：逐值扩为 F32，保留训练端 `[H,V,K]` 轴序，
metadata 明写 `axes=H,V,K`；装载端（`rwkv-rsv::state_io`）负责转置到实测布局。

用法（Python 一律 uv run）：
  uv run tools/state_convert.py \
    --in state-final.pth --out converted/dispatch.safetensors \
    --mode dispatch --vocab vocab.json --base-model rwkv-3B-g1m-1130-int8.st \
    --run-id 20261209-dispatch-smoke --protocol-sha256 <hex> --prompt-sha256 <hex>
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

STATE_FORMAT = "ai00-x-mode-state"
LAYOUT_VERSION = "1"
MODES = ("chat", "dispatch", "delegate", "clarify")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="RWKV state tuner export -> rwkv-rsv mode state")
    ap.add_argument("--in", dest="inp", required=True, help="训练器导出的 state .pth")
    ap.add_argument("--out", dest="out", required=True, help="输出 .safetensors")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--vocab", required=True, help="部署端 vocab.json")
    ap.add_argument("--base-model", required=True, help="部署端基座 .st（同源模型）")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--protocol-sha256", required=True)
    ap.add_argument("--prompt-sha256", required=True)
    ap.add_argument("--source-sha256", default="", help="训练基座来源 hash（缺省=base-model hash）")
    ap.add_argument("--created-at", default="")
    ap.add_argument("--strict-layout", default="H,V,K", help="训练端轴序（固定 H,V,K）")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    t0 = datetime.now(timezone.utc)
    print(f"loading {inp} ...", file=sys.stderr)
    loaded = torch.load(inp, map_location="cpu", weights_only=True)
    if hasattr(loaded, "state_dict"):
        loaded = loaded.state_dict()
    if not isinstance(loaded, dict):
        raise SystemExit("state 文件必须是 {key: tensor} 字典")

    layers: dict[int, np.ndarray] = {}
    for key, tensor in loaded.items():
        if not key.endswith(".att.time_state") or not key.startswith("blocks."):
            raise SystemExit(f"非法张量键（只允许 blocks.N.att.time_state）: {key}")
        idx = int(key.split(".")[1])
        if not torch.is_tensor(tensor):
            raise SystemExit(f"{key} 不是 tensor")
        if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise SystemExit(f"{key} dtype 非法: {tensor.dtype}（只接受 BF16/F16/F32）")
        arr = tensor.to(torch.float32).contiguous().numpy()
        if arr.ndim != 3:
            raise SystemExit(f"{key} 形状必须是 [H,V,K]，实际 {tuple(arr.shape)}")
        if not np.isfinite(arr).all():
            raise SystemExit(f"{key} 含 NaN/Inf")
        layers[idx] = arr

    if not layers:
        raise SystemExit("没有任何 blocks.N.att.time_state")
    expected = list(range(max(layers) + 1))
    if sorted(layers) != expected:
        raise SystemExit(f"层号不连续: 得 {sorted(layers)}，期望 0..{max(layers)}")
    shapes = {arr.shape for arr in layers.values()}
    if len(shapes) != 1:
        raise SystemExit(f"各层 time_state 形状不一致: {sorted(shapes)}")
    h, v, k = next(iter(shapes))
    if h * v * k == 0:
        raise SystemExit("time_state 存在零尺寸")

    tensors = {f"blocks.{i}.att.time_state": layers[i] for i in expected}
    vocab_sha = sha256_file(Path(args.vocab))
    base_sha = sha256_file(Path(args.base_model))
    source_sha = args.source_sha256 or base_sha
    meta = {
        "format": STATE_FORMAT,
        "layout_version": LAYOUT_VERSION,
        "mode": args.mode,
        "axes": args.strict_layout,
        "n_layer": str(len(expected)),
        "n_embd": str(h * v),
        "n_head": str(h),
        "head_size": str(v),
        "vocab_sha256": vocab_sha,
        "source_sha256": source_sha,
        "base_model_sha256": base_sha,
        "protocol_sha256": args.protocol_sha256,
        "prompt_sha256": args.prompt_sha256,
        "run_id": args.run_id,
        "created_at": args.created_at or t0.isoformat().replace("+00:00", "Z"),
    }
    if v != k:
        print(
            f"WARN: time_state 非方阵 [{h},{v},{k}]；装载端会按 [H,V,K]→[H,K,V] 转置",
            file=sys.stderr,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=meta)
    file_sha = sha256_file(out)
    report = {
        "out": str(out),
        "mode": args.mode,
        "layers": len(expected),
        "shape": [h, v, k],
        "dtype": "F32",
        "file_sha256": file_sha,
        "meta": meta,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
