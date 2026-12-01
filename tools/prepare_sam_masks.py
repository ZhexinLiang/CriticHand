"""SAM 3.1 hand masks (text prompt "hand") of every window of a window list -> <out_dir>/<stem>.npz
(bits = np.packbits of the (81, H, W) bool mask at the video resolution, shape). Existing outputs are skipped; shard with --shard/--n_shards.

  python tools/prepare_sam_masks.py --json splits/train_egodemo_1h.json --out_dir $WORK_ROOT/sam --ckpt sam3.1_multiplex.pt
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from critichand.data import load_items, read_window, stem_of  # noqa: E402


def build_processor(ckpt, device="cuda"):
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return Sam3Processor(build_sam3_image_model(checkpoint_path=ckpt, device=device, load_from_HF=False))


def mask_one_frame(proc, img, prompt, score_thresh):
    """Union of the SAM instances with score > score_thresh, (H, W) uint8."""
    out = proc.set_text_prompt(prompt=prompt, state=proc.set_image(img))
    masks, scores = out["masks"], out["scores"]
    if masks is None or len(masks) == 0: return np.zeros((img.height, img.width), np.uint8)
    masks = torch.as_tensor(masks.detach().cpu() if torch.is_tensor(masks) else np.asarray(masks)).float()
    scores = torch.as_tensor(scores.detach().cpu() if torch.is_tensor(scores) else np.asarray(scores)).float()
    keep = scores > score_thresh
    if not keep.any(): return np.zeros((img.height, img.width), np.uint8)
    return (masks[keep] > 0.5).any(dim=0).to(torch.uint8).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ckpt", required=True, help="SAM 3.1 checkpoint (sam3.1_multiplex.pt)")
    ap.add_argument("--n_frames", type=int, default=81)
    ap.add_argument("--prompt", default="hand"); ap.add_argument("--score_thresh", type=float, default=0.3)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.json)[a.shard::a.n_shards]
    proc = build_processor(a.ckpt)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, it in enumerate(items):
            dst = out / (stem_of(it) + ".npz")
            if dst.exists(): continue
            frames = read_window(it, a.n_frames)                                                # padded with the last frame if short
            m = np.stack([mask_one_frame(proc, Image.fromarray(f), a.prompt, a.score_thresh) for f in frames])
            tmp = str(dst)[:-4] + ".tmp.npz"
            np.savez(tmp, bits=np.packbits(m.astype(bool)), shape=np.array(m.shape)); os.replace(tmp, dst)
            if i % 10 == 0: print(f"[{i + 1}/{len(items)}] {dst.stem}: hand pixels {m.mean() * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
