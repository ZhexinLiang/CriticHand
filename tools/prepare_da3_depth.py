"""Depth-Anything-3 (DA3NESTED-GIANT-LARGE-1.1, metric, with the known intrinsics) of every window of a window list ->
<out>/<stem>.npz (depth (81, H/2, W/2) float16 metres at half the video resolution, is_metric, K). Used for the hand-free scene of the
control video, its normalization and L_depth. Existing outputs are skipped; shard with --shard/--n_shards.

  python tools/prepare_da3_depth.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/da3 --model DA3NESTED-GIANT-LARGE-1.1
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from critichand.data import load_items, read_window, stem_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="DA3NESTED-GIANT-LARGE-1.1 directory")
    ap.add_argument("--n_frames", type=int, default=81)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(a.model).to("cuda").eval()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.json)[a.shard::a.n_shards]
    for n, it in enumerate(items):
        dst = out / (stem_of(it) + ".npz")
        if dst.exists(): continue
        t0 = time.time()
        frames = list(read_window(it, a.n_frames)); k = it["K"]                                 # padded with the last frame if short
        H, W = frames[0].shape[:2]
        K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], np.float32)
        with torch.no_grad():
            pred = model.inference(frames, intrinsics=np.repeat(K[None], len(frames), 0), process_res=504)
        d = np.stack([cv2.resize(x.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_LINEAR) for x in pred.depth])
        tmp = str(dst)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, depth=d.astype(np.float16), is_metric=int(pred.is_metric), K=K); os.replace(tmp, dst)
        print(f"[{n + 1}/{len(items)}] {dst.stem}: {H}x{W}x{len(frames)} median {np.median(d):.3f} m  {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
