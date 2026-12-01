"""ViDiHand only: windows of whole source videos -> cut 81-frame window videos + camera jsons + a window list for them, the input of
ViDiHand's feature caching (cached backbone features <feat_dir>/<stem>_vace_features.pt, see README). Short windows are padded with
the last frame (n_real kept).

  label-free windows:   python tools/cut_windows.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/cut
                        -> $WORK_ROOT/cut/{videos,cameras}/, splits/train_egodemo_1h_cut.json
  joint setting:        python tools/cut_windows.py --json splits/train_labeled.json --out $WORK_ROOT/cut_gt --joint_n 4800 \
                            --feat_dir $WORK_ROOT/cut_gt/features
                        cuts only the labeled windows a 9,600-step joint run reads (the first 400 updates x 12 of the trainer's
                        order) and writes splits/train_labeled_vidihand.json: all windows in the original order (so that the order is
                        unchanged), those 4,800 replaced by their cut versions with feat_dir set.
"""
import argparse
import ast
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from critichand.data import load_items  # noqa: E402

N = 81
OUT = None


def process(it):
    cam = json.load(open(it["src_camera"]))
    W, H, fps = int(cam["image_width"]), int(cam["image_height"]), float(cam["fps"])
    meta = ast.literal_eval(cam["frames"]) if isinstance(cam["frames"], str) else cam["frames"]
    intr = lambda d: ast.literal_eval(d) if isinstance(d, str) else d
    s = int(it["src_start"]); cap = cv2.VideoCapture(it["file_path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, s)
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != s: raise RuntimeError(f"{it['file_path']}: seek to {s} failed")
    fr = []
    while len(fr) < int(it["n_real"]):
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    n_real = len(fr); fr += [fr[-1]] * (N - n_real)
    vp, cp = OUT / "videos" / f"{it['stem']}.mp4", OUT / "cameras" / f"{it['stem']}.json"
    if not vp.exists():
        w = imageio.get_writer(str(vp), fps=fps, codec="libx264", quality=9, macro_block_size=16, ffmpeg_log_level="error")
        for f in fr: w.append_data(f)
        w.close()
    fm = [meta[min(s + j, len(meta) - 1)] for j in range(N)]
    json.dump({"image_width": W, "image_height": H, "num_frames": N, "fps": fps, "intrinsics": intr(fm[0]["intrinsics"]),
               "frames": [{"frame_id": j, "source_frame_id": int(f.get("source_frame_id", s + j)), "intrinsics": intr(f["intrinsics"])}
                          for j, f in enumerate(fm)]}, open(cp, "w"))
    return {"file_path": str(vp), "control_file_path": str(vp), "camera_path": str(cp), "n_real": n_real}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--joint_n", type=int, default=0, help="joint setting: cut only the first n labeled windows of the trainer's order")
    ap.add_argument("--seed", type=int, default=0, help="the trainer's seed (its labeled-window order is shuffled with seed + 1)")
    ap.add_argument("--feat_dir", default=None, help="joint setting: where the ViDiHand features of the cut windows will be")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    OUT = Path(a.out); (OUT / "videos").mkdir(parents=True, exist_ok=True); (OUT / "cameras").mkdir(parents=True, exist_ok=True)
    raw = json.loads(Path(a.json).read_text()); items = load_items(a.json)
    if a.joint_n:
        order = list(range(len(items))); random.Random(a.seed + 1).shuffle(order); idx = order[: a.joint_n]
    else:
        idx = list(range(len(items)))
    with Pool(a.workers) as p: cut = p.map(process, [items[i] for i in idx], chunksize=4)
    if a.joint_n:
        full = list(raw)
        for i, c in zip(idx, cut): full[i] = {**raw[i], **c, "feat_dir": a.feat_dir}
        dst = Path(a.json).with_name(Path(a.json).stem + "_vidihand.json")
    else:
        full = sorted(({**{k: v for k, v in raw[i].items() if k != "stem"}, **c} for i, c in zip(idx, cut)), key=lambda x: Path(x["file_path"]).stem)
        dst = Path(a.json).with_name(Path(a.json).stem + "_cut.json")
    json.dump(full, open(dst, "w"), indent=0)
    print(f"{len(cut)} windows cut to {OUT}; padded: {sum(c['n_real'] < N for c in cut)}; window list -> {dst}", flush=True)


if __name__ == "__main__":
    main()
