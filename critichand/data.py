"""81-frame windows.

Window items (json lists, see splits/ and README):
  ACE-Ego-Hand / MINT   windows of whole source videos: {"stem", "file_path" (source video), "src_start", "src_wh", "K" (fx, fy, cx, cy
                        at src_wh), "n_real" (frames inside the video), ...}
  ViDiHand              cut 81-frame window videos with cached backbone features: {"file_path" (window video, names the feature
                        file), "control_file_path" (the RGB video), "camera_path" (camera json), ...}
"""
import json
import os
from pathlib import Path

import numpy as np
import torch


def load_items(path):
    """Window list json; ${VAR} in its paths (e.g. ${DATA_ROOT}, ${WORK_ROOT}) expanded from the environment."""
    ex = lambda v: os.path.expandvars(v) if isinstance(v, str) else v
    return [{k: ex(v) for k, v in it.items()} for it in json.loads(Path(os.path.expandvars(str(path))).read_text())]


def stem_of(it):
    return it.get("stem") or Path(it["file_path"]).stem


def read_window(item, n, wh=None):
    """RGB uint8 (n, H, W, 3) frames src_start.. of a whole source video, optionally resized to wh = (W, H); padded with the last
    frame when the video is shorter than the window (padded frames are excluded from the losses through item["n_real"])."""
    import cv2
    cap = cv2.VideoCapture(item["file_path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, int(item["src_start"])); fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok: break
        if wh is not None and (f.shape[1], f.shape[0]) != tuple(wh): f = cv2.resize(f, tuple(wh), interpolation=cv2.INTER_AREA)
        fr.append(f[..., ::-1])
    cap.release(); fr += [fr[-1]] * (n - len(fr))
    return np.stack(fr)


class WindowData:
    """A window of a whole source video: frames resized to the 16-snapped size, K at that size."""
    def __init__(self, item, n_frames=81):
        W0, H0 = item["src_wh"]; self.target_h, self.target_w = (H0 // 16) * 16, (W0 // 16) * 16
        k = item["K"]; sx, sy = self.target_w / W0, self.target_h / H0
        self.intrinsics = {"fx": k["fx"] * sx, "fy": k["fy"] * sy, "cx": k["cx"] * sx, "cy": k["cy"] * sy,
                           "image_width": self.target_w, "image_height": self.target_h}
        self.rgb_frames = read_window(item, n_frames, (self.target_w, self.target_h)); self.latent = None; self.n_video_frames = n_frames


class FeatureWindowData:
    """A cut window video with cached ViDiHand backbone features (<feat_dir>/<window stem>_vace_features.pt), K of frame 0 at the
    16-snapped size of the camera json."""
    def __init__(self, item, feat_dir, n_frames=81):
        import cv2
        cam = json.loads(Path(item["camera_path"]).read_text())
        self.target_h, self.target_w = (int(cam["image_height"]) // 16) * 16, (int(cam["image_width"]) // 16) * 16
        seg_name = os.path.splitext(os.path.basename(item["file_path"]))[0]
        feat_path = os.path.join(feat_dir, f"{seg_name}_vace_features.pt")
        if not os.path.exists(feat_path):
            raise FileNotFoundError(f"missing cached features: {feat_path}")
        cache = torch.load(feat_path, map_location="cpu", weights_only=False)
        layer_features = cache["layer_features"][cache["default_layer"]]
        gs = cache["grid_sizes"].tolist()                                                      # [F_lat, H_pat, W_pat]
        self.latent = layer_features.reshape(gs[0], gs[1], gs[2], -1).permute(3, 0, 1, 2).contiguous()   # [C, F_lat, H, W]
        self.n_video_frames = int(cache["n_video_frames"])
        k = cam["frames"][0]["intrinsics"]; sx, sy = self.target_w / cam["image_width"], self.target_h / cam["image_height"]
        self.intrinsics = {"fx": k["fx"] * sx, "fy": k["fy"] * sy, "cx": k["cx"] * sx, "cy": k["cy"] * sy,
                           "image_width": self.target_w, "image_height": self.target_h}
        cap = cv2.VideoCapture(item["control_file_path"]); out = []
        while len(out) < n_frames:
            ok, fr = cap.read()
            if not ok: break
            if fr.shape[1] != self.target_w or fr.shape[0] != self.target_h:
                fr = cv2.resize(fr, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA)
            out.append(fr[..., ::-1])
        cap.release()
        self.rgb_frames = np.stack(out)
