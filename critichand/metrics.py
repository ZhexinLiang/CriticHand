"""Evaluation metrics (Suppl. E.4).

A prediction of one test video = joints3d (T, 2, 21, 3) camera-space meters (slot 0 = left, slot 1 = right; MANO's 16 joints + the
5 fingertip vertices 744, 320, 443, 554, 671) and valid (T, 2) (the hand is claimed). The GT joints are decoded from the GT MANO
(critichand/gt.py). Per frame and side:
  * a hand is on screen if one of its joints projects inside the image (in front of the camera);
  * each claimed predicted hand is matched to the GT hand with the highest IoU(predicted 2D box, GT 2D box enlarged by 10 %)
    + 0.5 x [same side]; it is a TP if that GT hand has its own side and a positive IoU, else a FP; an unmatched on-screen GT hand
    is a FN (off-screen hands count for nothing);
  * a missed hand (FN) is replaced by a placeholder: the MANO mean hand with its wrist at 0.5 m on the ray through the image center
    (except for PA-MPJPE*, see below).
Metrics (* = with the missed-hand placeholder, over TP + FN hands):
  F1 / FAcc          hand detection F1 over all hands / share of frames without a FP or FN
  EPE2D*             (2D error* in the paper) 2D joint error (px) of the on-screen GT joints, capped at the image diagonal
  MPJPE*             camera-space joint error (mm)
  Wrist3D*           camera-space wrist error (mm)
  MPJPE* (wrist-aligned) / PA-MPJPE*   joint error after aligning the wrists / after a similarity (Procrustes) alignment;
                     a missed hand's PA error is the RMS radius of the GT joints about their centroid
  Root depth         |predicted - GT wrist depth| (mm) of the TP hands
  Jitter             |second difference| (mm) of the predicted joints over runs of 3 consecutive TP frames
FAcc and Wrist3D* are extra outputs that the paper does not use.
Samples are pooled over all videos of a dataset (every hand, joint and window counts once).
"""
import numpy as np

FN_DEPTH, MIN_Z, CLAIM = 0.5, 0.01, 0.5


def project(X, K, min_depth=MIN_Z):
    """(T, ..., 3) -> (T, ..., 2) px; K: dict fx, fy, cx, cy of scalars or (T,) per frame."""
    X = np.asarray(X)
    k = {n: (np.asarray(v, np.float64).reshape(len(X), *[1] * (X.ndim - 2)) if np.ndim(v) else np.float64(v)) for n, v in K.items()}
    Xd = X.astype(np.float64); z = np.maximum(Xd[..., 2], min_depth)
    return np.stack([k["fx"] * Xd[..., 0] / z + k["cx"], k["fy"] * Xd[..., 1] / z + k["cy"]], -1)


def _iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
    if i <= 0.0: return 0.0
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return float(i / u) if u > 0 else 0.0


def _enlarge(b, f=0.10):
    pw, ph = (b[2] - b[0]) * f * 0.5, (b[3] - b[1]) * f * 0.5
    return np.array([b[0] - pw, b[1] - ph, b[2] + pw, b[3] + ph])


def match(pred_box, gt_box, claimed, pred_on, gt_on):
    """Per frame and side: TP / FP / FN / TN (T, 2) and the per-side counts."""
    T = len(pred_box); tp = np.zeros((T, 2), bool); fp = np.zeros((T, 2), bool); fn = np.zeros((T, 2), bool)
    for t in range(T):
        g = [_enlarge(gt_box[t, s]) for s in (0, 1)]; m = set()
        for p in (s for s in (0, 1) if claimed[t, s]):
            ov = [_iou(pred_box[t, p], g[s]) for s in (0, 1)]
            s = int(np.argmax([ov[s] + 0.5 * (s == p) for s in (0, 1)]))
            if ov[s] <= 0.0 or s != p: fp[t, p] = True
            else: m.add(s)
        for s in (0, 1):
            if s in m: tp[t, s] = True
            else: fn[t, s] = True
    tp, fn, fp = tp & gt_on, fn & gt_on, fp & pred_on
    tn = ~(claimed & pred_on) & ~gt_on
    counts = np.stack([np.stack([x[:, s].sum() for x in (tp, fp, fn, tn)]) for s in (0, 1)])
    return tp, fp, fn, counts, (~(fp | fn).any(-1)).astype(np.float32)


def _masked_mean(v, m):
    n = m.sum(-1); r = np.where(m, np.nan_to_num(v, nan=np.inf, posinf=np.inf), 0.0).sum(-1) / np.maximum(n, 1)
    return np.where(n > 0, r, np.nan)


def _procrustes(P, G):
    """Similarity alignment of each P (B, J, 3) onto G."""
    P, G = P.astype(np.float64), G.astype(np.float64)
    mp, mg = P.mean(1, keepdims=True), G.mean(1, keepdims=True); Pc, Gc = P - mp, G - mg
    H = np.einsum("bji,bjk->bik", Pc, Gc); U, _, Vt = np.linalg.svd(H); V = Vt.transpose(0, 2, 1); UT = U.transpose(0, 2, 1)
    d = np.linalg.det(V @ UT); D = np.broadcast_to(np.eye(3), (len(P), 3, 3)).copy(); D[:, 2, 2] = np.where(np.sign(d) == 0, 1.0, np.sign(d))
    R = V @ D @ UT; RH = R @ H; PtP = np.einsum("bji,bjk->bik", Pc, Pc)
    tr = lambda M: M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2]
    s = np.where(tr(PtP) > 1e-12, tr(RH) / np.maximum(tr(PtP), 1e-12), 1.0)
    return s[:, None, None] * (Pc @ R.transpose(0, 2, 1)) + mg


def _pa_errors(P, G, valid):
    """PA-MPJPE (mm) per sample over its valid joints (samples grouped by joint mask)."""
    err = np.full(len(P), np.nan)
    masks, grp = np.unique(valid, axis=0, return_inverse=True); grp = grp.reshape(-1)
    for g, jm in enumerate(masks):
        ix = np.flatnonzero(grp == g)
        if ix.size == 0 or jm.sum() < 3: continue
        fin = np.isfinite(P[ix][:, jm]).all(axis=(1, 2)); err[ix[~fin]] = np.inf; ix = ix[fin]
        if len(ix): err[ix] = np.linalg.norm(_procrustes(P[ix][:, jm], G[ix][:, jm]) - G[ix][:, jm].astype(np.float64), axis=-1).mean(-1) * 1000.0
    return err


def _rms_radius(G, valid):
    G = np.asarray(G, np.float64); n = valid.sum(-1); g = np.where(valid[..., None], G, 0.0)
    c = g.sum(-2) / np.maximum(n[:, None], 1); r = np.where(valid, ((g - c[:, None]) ** 2).sum(-1), 0.0)
    return np.where(n >= 3, np.sqrt(r.sum(-1) / np.maximum(n, 1)) * 1000.0, np.nan)


class Evaluator:
    def __init__(self, gt_mano):
        """gt_mano: critichand.gt.GTMano (also gives the MANO mean hand of the placeholder)."""
        from scipy.spatial.transform import Rotation
        self.gt = gt_mano
        mean = gt_mano.layer.hand_mean.detach().cpu().numpy().reshape(15, 3)
        rot = np.concatenate([np.eye(3, dtype=np.float32)[None], Rotation.from_rotvec(mean.astype(np.float64)).as_matrix().astype(np.float32)])[None]
        self.mean_hand = np.stack([(lambda J: J - J[:1])(gt_mano._side(rot, np.zeros((1, 10), np.float32), np.zeros((1, 3), np.float64), s)[0])
                                   for s in (0, 1)])                                            # (2, 21, 3) wrist-relative

    def placeholder(self, K, wh):
        W, H = wh; x = (W / 2 - K["cx"]) / K["fx"] * FN_DEPTH; y = (H / 2 - K["cy"]) / K["fy"] * FN_DEPTH
        wrist = np.stack(np.broadcast_arrays(x, y, FN_DEPTH), -1)
        if wrist.ndim == 2: wrist = wrist[:, None, None]
        return self.mean_hand.astype(np.float64) + wrist

    def clip(self, joints3d, valid, gt_params, K, wh):
        """Samples of one video. joints3d (T, 2, 21, 3), valid (T, 2); gt_params: the GT MANO npz dict; K: dict (scalars or (T,));
        wh: image (W, H)."""
        gp = {k: gt_params[k] for k in ("global_orient", "hand_pose", "betas")}
        gp["cam_trans"] = np.asarray(gt_params["cam_trans"], np.float64)
        gp["valid"] = np.asarray(gt_params["valid"], bool) & np.isfinite(gp["cam_trans"]).all(-1)
        Gd = self.gt.joints(gp)                                                                 # float64, NaN = no GT hand
        T = len(Gd); P = np.asarray(joints3d); W, H = wh
        if P.shape != (T, 2, 21, 3): raise ValueError(f"prediction {P.shape} vs GT {T} frames")
        avail = np.isfinite(P).all(axis=(-1, -2)); claimed = np.asarray(valid, np.float32) > CLAIM
        if (claimed & ~avail).any(): raise ValueError("a claimed hand has no finite joints")
        # matching (GT in float64)
        Pp, Gp = project(P, K), project(Gd, K)
        inside = lambda uv, X: np.isfinite(X).all(-1) & (X[..., 2] > MIN_Z) & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
        gt_on = inside(Gp, Gd).any(-1); pred_on = claimed & inside(Pp, P).any(-1)
        box = lambda uv: np.concatenate([uv.min(-2), uv.max(-2)], -1)
        pb, gb = box(Pp), box(Gp); pb[~avail] = 0; gb[~np.isfinite(Gd).all(axis=(-1, -2))] = 0
        tp, fp, fn_m, counts, perfect = match(pb, gb, claimed, pred_on, gt_on)
        # errors (GT in float32, zero where missing)
        P = P.astype(np.float64 if P.dtype == np.float64 else np.float32); P2 = Pp.astype(np.float32)
        G = Gd.astype(np.float32); vj = np.isfinite(G).all(-1); G = np.where(vj[..., None], G, 0.0).astype(np.float32)
        G2 = project(G, K).astype(np.float32)
        vis = (G2[..., 0] >= 0) & (G2[..., 0] < W) & (G2[..., 1] >= 0) & (G2[..., 1] < H) & (G[..., 2] > 1e-6) & vj & (G[..., 2] > MIN_Z)
        fn = vis.any(-1) & ~tp
        out = {"counts": counts[None], "facc": perfect}
        keep = tp.reshape(-1)
        Pm = P.reshape(-1, 21, 3).astype(np.float64)[keep]; Gm = G.reshape(-1, 21, 3).astype(np.float64)[keep]; vm = vj.reshape(-1, 21)[keep]
        out["root_depth"] = (np.abs(Pm[..., 2] - Gm[..., 2]) * 1000.0)[:, 0][vm[:, 0]].astype(np.float32)
        acc = lambda X: np.linalg.norm(X[2:].astype(np.float64) - 2.0 * X[1:-1].astype(np.float64) + X[:-2].astype(np.float64), axis=-1) * 1000.0
        run = lambda s: (tp[2:, s] & tp[1:-1, s] & tp[:-2, s])[:, None] & vj[2:, s] & vj[1:-1, s] & vj[:-2, s]
        out["jitter"] = np.concatenate([acc(P[:, s])[run(s)].ravel() for s in (0, 1)])
        # with the missed-hand placeholder: TP hands then FN hands
        ph = np.broadcast_to(self.placeholder(K, wh), G.shape)
        Q = np.where(fn.reshape(T, 2, 1, 1), ph, P).reshape(-1, 21, 3); Gf = G.reshape(-1, 21, 3).astype(np.float64); v = vj.reshape(-1, 21)
        tpi, fni = np.flatnonzero(tp.reshape(-1)), np.flatnonzero(fn.reshape(-1)); ix = np.concatenate([tpi, fni])
        rel = (Q - Q[:, :1]) - (Gf - Gf[:, :1])
        out["mpjpe_wrist"] = _masked_mean(np.linalg.norm(rel[ix], axis=-1) * 1000, v[ix])
        out["pa_mpjpe"] = np.concatenate([_pa_errors(Q[tpi], Gf[tpi], v[tpi]), _rms_radius(Gf[fni], v[fni])])
        out["mpjpe"] = _masked_mean(np.linalg.norm(Q[ix] - Gf[ix], axis=-1) * 1000, v[ix])
        out["wrist3d"] = np.linalg.norm(Q[ix, 0] - Gf[ix, 0], axis=-1) * 1000
        uv = np.where(fn.reshape(T, 2, 1, 1), project(ph, K), P2)
        out["epe2d"] = np.minimum(np.linalg.norm(uv - G2, axis=-1), np.hypot(W, H))[vis]
        return out

    @staticmethod
    def summarize(samples):
        """Pool the samples of all videos of a dataset -> metrics."""
        cat = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
        tp, fp, fn, _ = cat["counts"].sum((0, 1))
        r = {"F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"), "FAcc": float(cat["facc"].mean())}
        names = {"epe2d": "EPE2D*", "mpjpe": "MPJPE*", "wrist3d": "Wrist3D*", "root_depth": "RootDepth", "mpjpe_wrist": "MPJPE*-wrist",
                 "pa_mpjpe": "PA-MPJPE*", "jitter": "Jitter"}
        r.update({n: float(cat[k].mean()) if cat[k].size else float("nan") for k, n in names.items()})
        r.update(tp=int(tp), fp=int(fp), fn=int(fn))
        return r
