"""Frozen ACE-Ego-Hand backbone features of every window of a window list -> <out>/<stem>.pt (the trainer computes them on the fly
for windows without a cache, so this only saves time: each training window is seen several times). Windows of whole source videos
(with "stem", e.g. splits/train_egodemo_1h.json) are read from the source video; cut windows (e.g. splits/test_cut.json, for
predict.py) from the window video. Shard with --shard/--n_shards.

  python tools/cache_ace_features.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/ace_features \
      --checkpoint ace_ego_hand_k.pt --model_root Wan2.2-Fun-5B-Control --caption caption_embed.pt --mano <folder holding mano/> --vae Wan2.2_VAE
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from critichand.data import load_items, stem_of  # noqa: E402
from critichand.models.ace import AceBackbone  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True); ap.add_argument("--out", required=True)
    for k in ("checkpoint", "model_root", "caption", "mano", "vae"): ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    bb = AceBackbone({k: getattr(a, k) for k in ("checkpoint", "model_root", "caption", "mano", "vae")}, "cuda:0")
    items = load_items(a.json)[a.shard::a.n_shards]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    for it in items:
        dst = out / (stem_of(it) + ".pt")
        if dst.exists(): continue
        torch.save(bb(it["file_path"], int(it["src_start"]) if it.get("stem") else 0, 81, whole_clip=bool(it.get("stem"))), str(dst) + ".tmp"); os.replace(str(dst) + ".tmp", dst)
        done += 1
        if done % 50 == 0: print(f"{done} / {len(items)} windows ({(time.time() - t0) / done:.1f} s each)", flush=True)


if __name__ == "__main__":
    main()
