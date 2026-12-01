"""Ground-truth MANO annotations -> camera-space joints, and the supervised loss of the joint setting (Eq. 6, Suppl. D.5).

Annotation files (one per source video, npz): global_orient (T, 2, 1, 3, 3), hand_pose (T, 2, 15, 3, 3) rotation matrices, betas (T, 2, 10),
cam_trans (T, 2, 3), valid (T, 2) bool; slot 0 = left, slot 1 = right. Both hands use the RIGHT MANO model (full 45-dim pose, no PCA);
the left hand is mirrored in x before the translation. Joints = MANO's 16 joints + 5 fingertip vertices.
"""
from pathlib import Path

import numpy as np
import torch

PARAM_KEYS = ("global_orient", "hand_pose", "betas", "cam_trans")
TIP_VERTICES = (744, 320, 443, 554, 671)


class GTMano:
    def __init__(self, mano_dir, device="cpu"):
        import inspect
        for name, value in dict(bool=bool, int=int, float=float, complex=complex, object=object, unicode=str, str=str).items():
            if name not in np.__dict__: setattr(np, name, value)                               # the MANO pickles use chumpy's old type names
        if not hasattr(inspect, "getargspec"): inspect.getargspec = inspect.getfullargspec
        import smplx
        self.device = device
        self.layer = smplx.MANOLayer(str(mano_dir), is_rhand=True, num_pca_comps=45).to(device).eval()
        for p in self.layer.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _side(self, rot, betas, trans, side):
        t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=self.device)
        rot = t(rot)
        out = self.layer(global_orient=rot[:, :1], hand_pose=rot[:, 1:], betas=t(betas))
        sign = t([-1 if side == 0 else 1, 1, 1])
        precise = np.asarray(trans).dtype == np.float64
        dtype = torch.float64 if precise else torch.float32
        J = torch.cat((out.joints[:, :16], out.vertices[:, list(TIP_VERTICES)]), 1)
        return ((J * sign).to(dtype) + torch.as_tensor(trans, dtype=dtype, device=self.device)[:, None]).cpu().numpy()

    def joints(self, params):
        """params: the annotation dict -> joints (T, 2, 21, 3), NaN where not valid."""
        T = len(params["cam_trans"]); dt = np.float64 if params["cam_trans"].dtype == np.float64 else np.float32
        out = np.full((T, 2, 21, 3), np.nan, dt)
        rot = np.concatenate([params["global_orient"], params["hand_pose"]], axis=2)
        for side in (0, 1):
            rows = np.flatnonzero(params["valid"][:, side])
            for s in range(0, len(rows), 256):
                ix = rows[s:s + 256]
                out[ix, side] = self._side(rot[ix, side], params["betas"][ix, side], params["cam_trans"][ix, side], side)
        return out


def gt_cache(items, path, mano_dir):
    """GT joints (F, 2, 21, 3) + valid (F, 2) of every window item (keys: stem, gt_mano (annotation npz of its source video), src_start,
    n_real), computed once per source video and cached at `path`."""
    if Path(path).exists(): return dict(np.load(path, allow_pickle=True))["gt"].item()
    from critichand.data import stem_of
    ev = GTMano(mano_dir); out = {}; by_clip = {}
    for it in items: by_clip.setdefault(it["gt_mano"], []).append(it)
    for i, (mp, its) in enumerate(by_clip.items()):
        g = np.load(mp); e = max(int(it["src_start"]) + int(it["n_real"]) for it in its)
        ref = {k: g[k][:e] for k in PARAM_KEYS}; ref["valid"] = g["valid"][:e]
        J = np.asarray(ev.joints(ref), np.float32); V = g["valid"][:e].astype(bool)
        for it in its:
            s = int(it["src_start"]); n = int(it["n_real"]); out[stem_of(it)] = (J[s:s + n], V[s:s + n])
        if i % 200 == 0: print(f"[gt] {i}/{len(by_clip)} videos", flush=True)
    np.savez(path, gt=np.array(out, dtype=object))
    return out


def joint_loss(J, G, V, K):
    """L_GT on the GT-valid hands: 10 x L1 camera-space joints + 10 x L1 wrist-relative joints (metres) + 2D reprojection L1 / 100 (px);
    per-coordinate errors capped at 0.5 m / 100 px. J, G (F, 2, 21, 3); V (F, 2) bool; K dict at the native resolution."""
    if V.sum() == 0: return J.sum() * 0
    Jv, Gv = J[V], G[V]
    l3 = (Jv - Gv).abs().clamp(max=0.5).mean(); lr = ((Jv - Jv[:, :1]) - (Gv - Gv[:, :1])).abs().clamp(max=0.5).mean()
    prj = lambda X: torch.stack([K["fx"] * X[..., 0] / X[..., 2].clamp_min(1e-3) + K["cx"], K["fy"] * X[..., 1] / X[..., 2].clamp_min(1e-3) + K["cy"]], -1)
    l2 = (prj(Jv) - prj(Gv)).abs().clamp(max=100.0).mean()
    return 10 * l3 + 10 * lr + l2 / 100
