"""Per-clip conditioning of the critic, computed ONCE per clip from the frozen initial model ("teacher") and the SAM hand masks,
never from the current prediction (Sec. 3.2-3.5 and Suppl. D):
  scene    DA3 metric depth with the real hands erased inside the SAM mask dilated `dil` px (background-only inpainting in inverse
           depth, the forearm is not used as a source) -> hand-free scene depth
  pct      per-frame p2 / p85 of the real frame's DA3 depth (fixed normalization of the control video)
  region   critic mask m: per SAM blob (two largest >= 300 px) its bbox enlarged by pad_frac * size + pad_px; frame 0 kept
  hand     hand cells of the loss weight W: SAM mask dilated hand_dil px, inside m
  missed   hand slots the teacher calls absent but SAM shows (one residual SAM blob per missing slot): the render gate
           (teacher-present | SAM-matched) and the 2D attraction targets (blob centroids)
The regions (scene, region, hand) can also be taken from the predicted hands, with similar accuracy (Suppl. C.4); finding the missed
hands uses SAM.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from critichand.render import render_mesh, depth_percentiles, verts_from_pred

_POOL = None


def _pool():
    global _POOL
    if _POOL is None: _POOL = ThreadPoolExecutor(max_workers=16)                                 # per-frame CPU work (cv2 releases the GIL)
    return _POOL


def stem_of(it):
    return it.get("stem") or Path(it["file_path"]).stem


def load_sam(item, F_, sam_dir, H=None, W=None):
    """SAM hand masks (F, H, W) bool (tools/prepare_sam_masks.py: <stem>.npz bit-packed, or <stem>.pt uint8), resized (nearest) to H x W."""
    pk = Path(sam_dir) / (stem_of(item) + ".npz")
    if pk.exists():
        z = np.load(pk); sh = tuple(int(x) for x in z["shape"]); m = np.unpackbits(z["bits"], count=int(np.prod(sh))).reshape(sh)[:F_] > 0
    else:
        m = torch.load(Path(sam_dir) / (stem_of(item) + ".pt"), weights_only=False).numpy()[:F_] > 0
    if H is not None and W is not None and m.shape[1:] != (H, W):
        m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
    return m


def sam_box_region(sam, H, W, pad_frac=0.8, pad_px=32.0):
    reg = np.zeros((len(sam), H, W), bool)
    for f in range(len(sam)):
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(sam[f].astype(np.uint8))
        for j in sorted([j for j in range(1, n_) if st_[j, cv2.CC_STAT_AREA] >= 300], key=lambda j: -st_[j, cv2.CC_STAT_AREA])[:2]:
            x, y, w_, h_ = st_[j, cv2.CC_STAT_LEFT], st_[j, cv2.CC_STAT_TOP], st_[j, cv2.CC_STAT_WIDTH], st_[j, cv2.CC_STAT_HEIGHT]
            pad = pad_frac * max(w_, h_) + pad_px
            reg[f, int(max(0, y - pad)):int(min(H, y + h_ + pad)), int(max(0, x - pad)):int(min(W, x + w_ + pad))] = True
    reg[0] = False
    return reg


def missed_hand_targets(tp, mano, R, K, H, W, F_, sam, device):
    """-> ex_t (Fp,2) bool teacher presence, has (Fp,2) bool SAM-matched missed slots, tgt (Fp,2,2) blob centroids (px)."""
    Fp = tp["exists_2d"].shape[0]; ex_t = (tp["exists_2d"].float() > 0.5).cpu().numpy()
    on = torch.ones(Fp, device=device); off = torch.zeros(Fp, device=device)
    _, _, sL = render_mesh(tp, mano, R, K, H, W, F_, vis=(on, off)); _, _, sR = render_mesh(tp, mano, R, K, H, W, F_, vis=(off, on))
    sil_t = [(sL > 0.5).cpu().numpy(), (sR > 0.5).cpu().numpy()]
    k40 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    tgt = np.zeros((Fp, 2, 2), np.float32); has = np.zeros((Fp, 2), bool)
    for f in range(min(F_, Fp)):
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(sam[f].astype(np.uint8))
        comps = [j for j in range(1, n_) if st_[j, cv2.CC_STAT_AREA] >= 300]
        pres = [k for k in (0, 1) if ex_t[f, k]]
        cover = np.zeros((H, W), bool)
        for k in pres: cover |= cv2.dilate(sil_t[k][f].astype(np.uint8), k40) > 0
        free, cen, area = [], {}, {}
        for j in comps:                                      # residual of each blob after removing the present hands' pixels
            resid = (lab_ == j) & ~cover
            if resid.sum() >= 300:
                ys_, xs_ = np.nonzero(resid); free.append(j); cen[j] = (float(xs_.mean()), float(ys_.mean())); area[j] = int(resid.sum())
        miss = [k for k in (0, 1) if not ex_t[f, k]]
        if not free or not miss: continue
        if len(miss) == 1:
            k = miss[0]; o = 1 - k
            ref = float(np.nonzero(sil_t[o][f])[1].mean()) if ex_t[f, o] and sil_t[o][f].any() else W / 2.0
            side = [j for j in free if (cen[j][0] < ref if k == 0 else cen[j][0] > ref)]
            if not side: continue
            j = max(side, key=lambda q: area[q]); tgt[f, k] = cen[j]; has[f, k] = True
        else:                                                # both missing: two largest blobs, left -> left, right -> right
            big = sorted(free, key=lambda q: -area[q])[:2]
            if len(big) == 2:
                jl, jr = sorted(big, key=lambda q: cen[q][0]); tgt[f, 0], tgt[f, 1] = cen[jl], cen[jr]; has[f] = True
            else:
                j = big[0]; k = 0 if cen[j][0] < W / 2 else 1; tgt[f, k] = cen[j]; has[f, k] = True
    return ex_t, has, tgt


def bg_fill(uf, hole, band_px=31, margin=0.10, radius=9):
    """Fill the hole with the local BACKGROUND (uf = normalized inverse depth in [0, 1], larger = nearer): pixels nearer than the hole
    band's median (+margin) connected to the band (the forearm) are excluded as sources; Telea inpainting on hole + foreground, only
    the hole pixels are replaced."""
    band = (cv2.dilate(hole.astype(np.uint8), np.ones((band_px, band_px), np.uint8)) > 0) & ~hole
    region = hole.copy()
    if band.any():
        near = (uf > np.median(uf[band]) + margin) & ~hole
        n, lab = cv2.connectedComponents(near.astype(np.uint8))
        ids = np.unique(lab[band & near]); ids = ids[ids > 0]
        if len(ids): region |= np.isin(lab, ids)
    u16 = (np.clip(uf, 0, 1) * 65535).astype(np.uint16)
    filled = cv2.inpaint(u16, region.astype(np.uint8), radius, cv2.INPAINT_TELEA).astype(np.float32) / 65535.0
    return np.where(hole, filled, uf)


def hand_free_scene(depth_small, sil, depth, H, W, device="cuda", scale=1.0, dil=25):
    """depth_small (F, h, w) metric depth (half resolution, numpy); sil (F, H, W) hand mask whose dilation (dil px at full resolution) is
    erased; depth (F, H, W) rendered hand depth (only used for the scale when scale is None). -> (scene (F, H, W) torch, scale)."""
    F_, h, w = depth_small.shape
    with torch.no_grad():
        sil_s = torch.nn.functional.interpolate(sil[None].float(), size=(h, w), mode="area")[0].cpu().numpy() > 0.5
        dep = depth.detach(); msk = sil.detach() > 0.5
        md = np.array([float(dep[f][msk[f]].median()) if msk[f].any() else np.nan for f in range(F_)])
    ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); r = max(1, int(dil) // 2)
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    def hand_depth(f):
        m = cv2.erode(sil_s[f].astype(np.uint8), ke) > 0
        return np.median(depth_small[f][m]) if m.any() else np.nan
    zh = np.array(list(_pool().map(hand_depth, range(F_))))
    rat = zh / md; rat = rat[np.isfinite(rat) & (rat > 0)]
    if scale is None: scale = float(np.median(rat)) if rat.size else 1.0
    scene = depth_small / scale
    inv = 1.0 / np.maximum(scene, 1e-6); lo, hi = np.percentile(inv, 0.5), np.percentile(inv, 99.5)
    u = np.clip((inv - lo) / (hi - lo), 0, 1)
    bg = np.empty_like(scene)

    def fill(f):
        hole = cv2.dilate(sil_s[f].astype(np.uint8), kd) > 0
        bg[f] = 1.0 / np.maximum(lo + bg_fill(u[f], hole) * (hi - lo), 1e-6)
    list(_pool().map(fill, range(F_)))
    bg_t = torch.from_numpy(bg).to(device)[None]
    return torch.nn.functional.interpolate(bg_t, size=(H, W), mode="bilinear", align_corners=False)[0], scale


@torch.no_grad()
def build_frozen_cond(item, tp, mano, R, K, H, W, F_, device, da3, sam_dir, dil=25, p2_scale=1.0, pad_frac=0.8, pad_px=32.0,
                      missed=True, hand_dil=15):
    """All frozen conditioning of one clip, as CPU tensors (cached by the trainer). tp: teacher prediction (float);
    da3: (F, H, W) float32 metric depth."""
    sam = load_sam(item, F_, sam_dir, H, W)
    reg = sam_box_region(sam, H, W, pad_frac, pad_px)
    kh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hand_dil + 1, 2 * hand_dil + 1))
    hand = np.stack([cv2.dilate(m.astype(np.uint8), kh) > 0 for m in sam]) & reg
    Fp = tp["exists_2d"].shape[0]
    if missed:
        ex_t, has, tgt = missed_hand_targets(tp, mano, R, K, H, W, F_, sam, device)
    else:
        ex_t = (tp["exists_2d"].float() > 0.5).cpu().numpy(); has = np.zeros((Fp, 2), bool); tgt = np.zeros((Fp, 2, 2), np.float32)
    gs = torch.from_numpy(ex_t.astype(np.float32)).to(device)
    d_t, _, s_t = render_mesh(tp, mano, R, K, H, W, F_, vis=(gs[:, 0], gs[:, 1]))          # teacher-present hands only
    sam_t = torch.from_numpy(sam.astype(np.float32)).to(device)
    da3_s = np.stack([cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for x in da3[:F_]])
    scale = 1.0
    bg, _ = hand_free_scene(da3_s, sam_t, d_t, H, W, device, scale=scale, dil=dil)
    p2, p85 = depth_percentiles(torch.from_numpy(np.ascontiguousarray(da3[:F_])).to(device))
    drawn = ex_t | has
    return dict(bg=bg.half().cpu(), p2=(p2 * p2_scale).cpu(), p85=p85.cpu(), reg=torch.from_numpy(reg), hand=torch.from_numpy(hand),
                gate=torch.from_numpy(drawn.astype(np.float32)), has=torch.from_numpy(has), tgt=torch.from_numpy(tgt), scale=float(scale),
                n_missed=int(has.sum()), teacher_present=ex_t.mean(0).tolist())


def attraction_presence(pred, mano, K, W, tgt, has, device, R, H, F_):
    """Missed-hand terms on the SAM-matched missed slots: L_att = squared 2D distance (normalized by W) between the centroid of the
    hand's soft silhouette and the SAM blob centroid; L_pres = BCE(exists_2d, 1). -> (L_att, L_pres, mean distance px)."""
    zero = torch.zeros((), device=device)
    if not bool(has.any()): return zero, zero, float("nan")
    has, tgt = has.to(device), tgt.to(device)
    V = verts_from_pred(pred, mano, device)
    z = V[..., 2].clamp(min=1e-3)
    uc = (K["fx"] * V[..., 0] / z + K["cx"]).mean(-1); vc = (K["fy"] * V[..., 1] / z + K["cy"]).mean(-1)
    n = min(F_, V.shape[0]); on, off = torch.ones(V.shape[0], device=device), torch.zeros(V.shape[0], device=device)
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, H, 1); xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, W)
    uc, vc = uc.clone(), vc.clone()
    for k, vis in ((0, (on, off)), (1, (off, on))):
        if not bool(has[:n, k].any()): continue
        _, _, sk = render_mesh(pred, mano, R, K, H, W, F_, vis=vis); sk = sk[:n]
        area = sk.sum((1, 2)); ok = area > 20                   # (almost) no silhouette in the image: keep the projected vertex mean
        uc[:n, k] = torch.where(ok, (sk * xs).sum((1, 2)) / area.clamp(min=1.0), uc[:n, k])
        vc[:n, k] = torch.where(ok, (sk * ys).sum((1, 2)) / area.clamp(min=1.0), vc[:n, k])
    du, dv = (uc - tgt[..., 0])[has], (vc - tgt[..., 1])[has]
    L_att = ((du / W) ** 2 + (dv / W) ** 2).mean()
    ex = pred["exists_2d"][has].clamp(1e-4, 1 - 1e-4)
    L_pres = torch.nn.functional.binary_cross_entropy(ex, torch.ones_like(ex))
    return L_att, L_pres, float(torch.sqrt(du ** 2 + dv ** 2).mean())
