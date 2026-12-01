"""Evaluate per-video predictions on the test videos of a dataset (metrics: critichand/metrics.py, Suppl. E.4).

  python evaluate.py --data $DATA_ROOT/datasets/egodemo_egopro_standard --pred <dir> [--out metrics.json]

--data: a dataset folder with manifests/split.json (test video ids, file names), mano/ (GT MANO npz) and cameras_json/.
--pred: <video id>.npz per test video with joints3d (T, 2, 21, 3) camera-space metres (left, right; MANO16 + 5 fingertips) and
        valid (T, 2) on the GT timeline (optionally source_frame_ids, checked against the GT).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from critichand.gt import GTMano
from critichand.metrics import Evaluator


def load_camera(path):
    """-> K dict (scalars, or (T,) if K changes over the video), image (W, H), source frame ids."""
    d = json.loads(Path(path).read_text()); fr = d["frames"]; fr = list(fr.values()) if isinstance(fr, dict) else fr
    Ks, wh = [], []
    for f in fr:
        k = f.get("K", f.get("intrinsics"))
        if isinstance(k, dict): k = [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]
        Ks.append(k); wh.append([f.get("width", d.get("width", d.get("image_width"))), f.get("height", d.get("height", d.get("image_height")))])
    K = np.asarray(Ks, np.float64); wh = np.asarray(wh, np.int64)
    if not (wh == wh[0]).all(): raise ValueError(f"{path}: the image size changes")
    if K[..., 0, 1].any() or K[..., 1, 0].any(): raise ValueError(f"{path}: skewed intrinsics are not supported")
    M = K[0] if (K == K[0]).all() else K
    sfid = np.asarray([int(f.get("source_frame_id", i)) for i, f in enumerate(fr)])
    return dict(fx=M[..., 0, 0], fy=M[..., 1, 1], cx=M[..., 0, 2], cy=M[..., 1, 2]), wh[0], sfid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--mano_dir", default=os.path.join(os.environ.get("CKPT_ROOT", "."), "mano"), help="folder with MANO_RIGHT.pkl")
    a = ap.parse_args()
    data, pred = Path(a.data), Path(a.pred)
    man = json.loads((data / "manifests/split.json").read_text()); rec = {r["clip_id"]: r for r in man.get("records", [])}
    name = lambda v: Path(v["right"] if isinstance(v, dict) else v).name
    ev = Evaluator(GTMano(a.mano_dir)); samples = []
    for i, vid in enumerate(man["test"]):
        r = rec.get(vid, {})
        g = dict(np.load(data / "mano" / (name(r["mano"]) if r.get("mano") else vid + ".npz")))
        K, wh, sfid = load_camera(data / "cameras_json" / (name(r["camera"]) if r.get("camera") else vid + ".json"))
        p = dict(np.load(pred / f"{vid}.npz"))
        if "source_frame_ids" in p and not (np.array_equal(p["source_frame_ids"], g["source_frame_ids"]) and np.array_equal(sfid, g["source_frame_ids"])):
            raise ValueError(f"{vid}: source frame ids differ")
        samples.append(ev.clip(p["joints3d"], p["valid"], g, K, wh))
        if (i + 1) % 50 == 0: print(f"{i + 1}/{len(man['test'])} videos", flush=True)
    res = Evaluator.summarize(samples)
    print(json.dumps(res, indent=1))
    if a.out: Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
