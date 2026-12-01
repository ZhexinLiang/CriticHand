"""Predictions of a (trained or released) hand model on the test windows, assembled per test video for evaluate.py.

  python predict.py --config configs/labelfree_ace.yaml --ckpt $WORK_ROOT/runs/labelfree_ace/final.pt \
      --json splits/test_cut.json --out $WORK_ROOT/pred/labelfree_ace [--feat_dir <cached features>]

--config  the training config (model type and released weights)
--ckpt    a train.py checkpoint, or "released" for the released model
--json    the cut test windows (tools/cut_windows.py --json splits/test.json): 81-frame windows covering every frame of every test
          video, the last one aligned to the video end
--feat_dir  ACE-Ego-Hand: cached backbone features of the cut windows (tools/cache_ace_features.py on the cut window list), else computed on the fly;
          ViDiHand: its cached features of the cut windows (required)
Output: <out>/windows/<stem>.npz (joints, exists per window) and <out>/<dataset>/<video id>.npz (joints3d (T, 2, 21, 3), valid (T, 2),
source_frame_ids) on the GT timeline: windows in start order, a later window only fills the frames not yet covered.
Joints: the predicted MANO (MANO's 16 joints + the 5 fingertip vertices, camera space).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from critichand.data import load_items
from critichand.render import build_mano_and_renderer, install_safe_mano
from train import load_config

TIPS = [744, 320, 443, 554, 671]


def mano_joints(pred, mano):
    """Prediction dict -> (F, 2, 21, 3) camera-space joints (MANO16 + 5 tips), numpy."""
    from vidihand_model.models.mano_utils import rotmat_to_axis_angle
    F_ = pred["go"].shape[0]; out = np.zeros((F_, 2, 21, 3), np.float32)
    for k in (0, 1):
        go = rotmat_to_axis_angle(pred["go"][:, k].reshape(F_, 3, 3).float())
        hp = rotmat_to_axis_angle(pred["hp"][:, k].reshape(F_ * 15, 3, 3).float()).reshape(F_, 45)
        o = mano[k == 1](global_orient=go, hand_pose=hp, betas=pred["betas"][:, k].float())
        out[:, k] = (torch.cat([o.joints[:, :16], o.vertices[:, TIPS]], 1) + pred["cam_trans"][:, k].float()[:, None]).detach().cpu().numpy()
    return out


def read_video(path):
    import cv2
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f[..., ::-1])
    cap.release()
    return np.ascontiguousarray(np.stack(fr))


def predict(cfg, a, items):
    install_safe_mano()
    dev = torch.device("cuda"); mano, _ = build_mano_and_renderer(dev); model = cfg["model"]
    ckpt = None if a.ckpt == "released" else a.ckpt
    if model == "ace":
        from critichand.models.ace import build_ace_projector, load_ace_cache, ace_forward
        net = build_ace_projector(dev, mano, cfg["ace_released_ckpt"], ckpt).eval(); bb = []
    elif model == "mint":
        from critichand.models.mint import MintHands
        mano[False].shapedirs[:, 0, :] *= -1                                                    # MINT's left MANO (flipped shapedirs x)
        net = MintHands(dev, mano, cfg["mint_released_ckpt"], ckpt).eval()
    else:
        from critichand.models.vidihand import build_vidihand_projector
        net = build_vidihand_projector(cfg["projector_config"], ckpt or cfg["projector_ckpt"], dev, mano)[0].eval()
    wdir = Path(a.out) / "windows"; wdir.mkdir(parents=True, exist_ok=True); done = 0
    for it in items:
        stem = Path(it["file_path"]).stem; o = wdir / f"{stem}.npz"
        if o.exists(): continue
        cam = json.loads(Path(it["camera_path"]).read_text()); k = cam["frames"][0]["intrinsics"]
        with torch.no_grad():
            if model == "mint":                                                                 # the window video at its native size + K there
                pr = net(read_video(it["file_path"]), {kk: float(k[kk]) for kk in ("fx", "fy", "cx", "cy")})
            else:                                                                               # K at the 16-snapped size
                th, tw = (int(cam["image_height"]) // 16) * 16, (int(cam["image_width"]) // 16) * 16
                sx, sy = tw / int(cam["image_width"]), th / int(cam["image_height"])
                K = {"fx": k["fx"] * sx, "fy": k["fy"] * sy, "cx": k["cx"] * sx, "cy": k["cy"] * sy, "image_width": tw, "image_height": th}
                if model == "ace":
                    fp = Path(a.feat_dir or "/nonexistent") / f"{stem}.pt"
                    if fp.exists(): c = load_ace_cache(a.feat_dir, stem)
                    else:
                        if not bb:
                            from critichand.models.ace import AceBackbone
                            bb.append(AceBackbone(cfg["ace_assets"], str(dev)))
                        c = bb[0](it["file_path"], 0, 81, whole_clip=False)
                    pr = ace_forward(net, c, K, dev)
                else:
                    c = torch.load(Path(a.feat_dir) / f"{stem}_vace_features.pt", map_location="cpu", weights_only=False)
                    gs = c["grid_sizes"].tolist()
                    lat = c["layer_features"][c["default_layer"]].reshape(gs[0], gs[1], gs[2], -1).permute(3, 0, 1, 2).contiguous()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pr = net.forward_batched([lat.to(dev, torch.bfloat16)], n_video_frames=int(c["n_video_frames"]), intrinsics_list=[K])
            pr = {kk: (v.float() if torch.is_tensor(v) else v) for kk, v in (pr[0] if isinstance(pr, list) else pr).items()}
            J = mano_joints(pr, mano)
        np.savez(o, joints=J.astype(np.float32), exists=pr["exists_2d"].cpu().numpy().astype(np.float32))
        done += 1
        if done % 100 == 0: print(f"[predict] {done} windows", flush=True)
    print(f"[predict] {done} new windows", flush=True)


def assemble(a, items):
    by_vid = {}
    for it in items: by_vid.setdefault((it["dataset"], it["clip_id"]), []).append(it)
    missing = 0
    for (ds, vid), its in by_vid.items():
        gt = np.load(its[0]["gt_mano"], allow_pickle=False); T = len(gt["valid"])
        J = np.zeros((T, 2, 21, 3), np.float32); V = np.zeros((T, 2), bool); filled = np.zeros(T, bool)
        for it in sorted(its, key=lambda x: int(x["src_start"])):
            w = Path(a.out) / "windows" / (Path(it["file_path"]).stem + ".npz")
            if not w.exists(): missing += 1; continue
            d = np.load(w); s = int(it["src_start"]); m = min(int(it["n_real"]), d["joints"].shape[0], T - s)
            sel = ~filled[s:s + m]
            J[s:s + m][sel] = d["joints"][:m][sel]; V[s:s + m][sel] = d["exists"][:m][sel] > 0.5; filled[s:s + m] = True
        od = Path(a.out) / ds; od.mkdir(parents=True, exist_ok=True)
        np.savez(od / f"{vid}.npz", joints3d=J, valid=V, source_frame_ids=gt["source_frame_ids"])
    print(f"[assemble] {len(by_vid)} videos, {missing} windows missing", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json", default="splits/test_cut.json"); ap.add_argument("--out", required=True)
    ap.add_argument("--feat_dir", default=None); ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--stages", nargs="+", default=["predict", "assemble"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config); a.feat_dir = os.path.expandvars(a.feat_dir) if a.feat_dir else cfg.get("feat_dir")
    items = load_items(a.json)
    if a.datasets: items = [it for it in items if it["dataset"] in a.datasets]
    if "predict" in a.stages: predict(cfg, a, items[a.shard::a.n_shards])
    if "assemble" in a.stages: assemble(a, items)


if __name__ == "__main__":
    main()
