"""CriticHand training: adapt the output head of a released 3D hand model (ACE-Ego-Hand, MINT or ViDiHand) against a frozen
Wan2.2-Fun-A14B-Control critic, label-free or jointly with labeled data.

  python train.py --config configs/labelfree_ace.yaml

Per critic step (one 81-frame window):
  hand model (trainable head) -> MANO -> differentiable render (depth, silhouette) of the gated hands
  control video = N(hand depth) composited over N(hand-free scene depth), antialiased; N fixed per clip from the DA3 depth
  critic input  = [control latent | mask latents | latent of the video with the critic mask m erased], text prompt fixed
  loss          = L_FM (flow matching at t in [940, 1000], weight 1 on hand cells / 0.2 on the rest of m) + L_depth + missed-hand
                  terms (L_att, L_pres) + a weak root-depth range prior
Only the head is optimized; the critic, the VAE, the backbones and the initial model ("teacher", which fixes the gate) are frozen.
Joint setting: the first joint_gt.per_rank micro-steps of every update are labeled windows with the supervised loss L_GT.
Checkpoints: {"model_state": head state_dict, "step", "cfg"} in output_dir (step_<n>.pt, final.pt).
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from critichand.conditioning import attraction_presence, build_frozen_cond, load_sam
from critichand.critic import A14BCritic, box_unknown_cells, official_mask_latents
from critichand.data import FeatureWindowData, WindowData, load_items, read_window, stem_of
from critichand.render import build_mano_and_renderer, control_aa, install_safe_mano, joints_from_pred, OP_TO_MANO21, render_mesh


def load_config(path):
    """YAML with ${VAR} environment variables expanded (data and model locations, see README)."""
    return yaml.safe_load(os.path.expandvars(Path(path).read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    install_safe_mano()                     # global orient without the rotation-matrix -> axis-angle round trip (singular near 180 deg)

    device = torch.device("cuda")
    seed = int(cfg.get("seed", 0)); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    NF = int(cfg.get("n_frames", 81)); icfg = cfg.get("inpaint", {}); scfg = cfg["scene_depth"]; mcfg = cfg.get("missed_hand") or {}
    cond_cache = {}

    mano, R = build_mano_and_renderer(device)
    model = cfg["model"]; ace, mint = model == "ace", model == "mint"
    if mint:
        from critichand.models.mint import MintHands
        mano[False].shapedirs[:, 0, :] *= -1                                                    # MINT's left MANO (flipped shapedirs x)
        projector = MintHands(device, mano, cfg["mint_released_ckpt"], cfg.get("mint_ckpt"))
        teacher = MintHands(device, mano, cfg["mint_released_ckpt"], cfg.get("mint_teacher_ckpt"), frozen=projector.frozen)
    elif ace:
        from critichand.models.ace import build_ace_projector, load_ace_cache, ace_forward
        projector = build_ace_projector(device, mano, cfg["ace_released_ckpt"], cfg.get("ace_ckpt"))
        teacher = build_ace_projector(device, mano, cfg["ace_released_ckpt"], cfg.get("ace_teacher_ckpt"))
    else:
        from critichand.models.vidihand import build_vidihand_projector
        projector, _ = build_vidihand_projector(cfg["projector_config"], cfg["projector_ckpt"], device, mano)
        teacher, _ = build_vidihand_projector(cfg["projector_config"], cfg.get("teacher_ckpt", cfg["projector_ckpt"]), device, mano)
    teacher.eval().requires_grad_(False)
    print(f"[init] model {model}: {sum(p.numel() for p in projector.parameters() if p.requires_grad) / 1e6:.2f}M trainable parameters", flush=True)
    ace_bb = []

    def ace_feats(item):
        """Cached ACE backbone features of a window (<ace_feat_dir>/<stem>.pt), else computed on the fly from the source video."""
        p = Path(cfg["ace_feat_dir"]) / (stem_of(item) + ".pt")
        if p.exists(): return load_ace_cache(cfg["ace_feat_dir"], stem_of(item))
        if not ace_bb:
            from critichand.models.ace import AceBackbone
            ace_bb.append(AceBackbone(cfg["ace_assets"], str(device)))
        return ace_bb[0](item["file_path"], int(item["src_start"]), NF, whole_clip=True)

    tm, t_mark = {}, [0.0]

    def tick(name=None):
        torch.cuda.synchronize(device); now = time.time()
        if name is not None: tm[name] = tm.get(name, 0.0) + now - t_mark[0]
        t_mark[0] = now

    def prepare(item, train_proj):
        """Everything up to the critic input: prediction, teacher prediction, frozen conditioning, rendered hands, control video."""
        tick()
        data = WindowData(item, NF) if item.get("stem") else FeatureWindowData(item, item.get("feat_dir", cfg.get("feat_dir")), NF)
        H, W = data.target_h, data.target_w
        rgb = data.rgb_frames[:NF].astype(np.uint8)
        F_ = len(rgb)
        lat = None if data.latent is None else data.latent.to(device, torch.bfloat16)
        ac = ace_feats(item) if ace else None
        if mint:                                                                                # native-resolution frames + K
            fr_n = read_window(item, F_)
            sx_, sy_ = fr_n.shape[2] / float(data.intrinsics["image_width"]), fr_n.shape[1] / float(data.intrinsics["image_height"])
            K_n = {"fx": data.intrinsics["fx"] * sx_, "fy": data.intrinsics["fy"] * sy_, "cx": data.intrinsics["cx"] * sx_, "cy": data.intrinsics["cy"] * sy_}
        tick("load")
        with torch.set_grad_enabled(train_proj), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not (ace or mint)):   # ACE / MINT: own precision
            pr = ace_forward(projector, ac, data.intrinsics, device) if ace else projector(fr_n, K_n) if mint else \
                projector.forward_batched([lat], n_video_frames=data.n_video_frames, intrinsics_list=[data.intrinsics])
        pr = {k: (v.float() if torch.is_tensor(v) else v) for k, v in (pr[0] if isinstance(pr, list) else pr).items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not (ace or mint)):
            tp = ace_forward(teacher, ac, data.intrinsics, device) if ace else teacher(fr_n, K_n) if mint else \
                teacher.forward_batched([lat], n_video_frames=data.n_video_frames, intrinsics_list=[data.intrinsics])
        tp = tp[0] if isinstance(tp, list) else tp; tick("projector")
        key = stem_of(item)
        if key not in cond_cache:                                                               # frozen per-clip conditioning
            tpf = {k: (v.float() if torch.is_tensor(v) else v) for k, v in tp.items()}
            da3_c = np.load(Path(scfg["da3_dir"]) / (key + ".npz"))["depth"].astype(np.float32)[:F_]
            if da3_c.shape[1:] != (H, W):
                import cv2
                da3_c = np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR) for x in da3_c])
            cond_cache[key] = build_frozen_cond(item, tpf, mano, R, data.intrinsics, H, W, F_, device, da3_c, scfg["sam_dir"],
                                                dil=int(scfg.get("dil", 25)), p2_scale=float(scfg.get("p2_scale", 1.0)),
                                                pad_frac=float(icfg.get("pad_frac", 0.8)), pad_px=float(icfg.get("pad_px", 32)),
                                                missed=bool(mcfg.get("enabled", True)), hand_dil=int((cfg.get("fm_hand_weight") or {}).get("dil", 15)))
        cond = cond_cache[key]; gate = cond["gate"].to(device); vis = (gate[:, 0], gate[:, 1]); tick("frozen_cond")
        while len(cond_cache) > int(cfg.get("cond_cache_clips", 10 ** 9)):                      # FIFO cap on CPU RAM (never the current clip)
            old = next(k_ for k_ in cond_cache if k_ != key); cond_cache.pop(old)
        d, m, s = render_mesh(pr, mano, R, data.intrinsics, H, W, F_, vis=vis)
        bg = cond["bg"].to(device).float(); pct = (cond["p2"].to(device), cond["p85"].to(device))
        ctrl = control_aa(pr, mano, R, data.intrinsics, H, W, F_, bg, pct=pct, vis=vis); tick("render")
        return dict(data=data, rgb=rgb, pred=pr, tp=tp, d=d, m=m, s=s, bg=bg, ctrl=ctrl, reg=cond["reg"].to(device), H=H, W=W, F=F_, cond=cond)

    # ------------------------------------------------------------------ setup
    critic = A14BCritic(cfg["a14b"], cfg["prompt"], device)
    params = [p for p in projector.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 3e-5)), weight_decay=float(cfg.get("wd", 0.0)))
    items = load_items(cfg["train_json"])
    n0 = len(items)                                                                             # windows with DA3 depth + SAM masks (+ features)
    has = lambda d, it, ext: (Path(d) / (stem_of(it) + ext)).exists()
    items = [it for it in items if has(scfg["da3_dir"], it, ".npz") and (has(scfg["sam_dir"], it, ".npz") or has(scfg["sam_dir"], it, ".pt"))
             and (it.get("stem") or has(it.get("feat_dir", cfg.get("feat_dir")), it, "_vace_features.pt"))]
    print(f"[init] {len(items)}/{n0} training windows have DA3 depth + SAM masks" + ("" if ace or mint else " + backbone features"), flush=True)
    zcfg = cfg.get("z_range") or {}
    w_z, z_lo, z_hi = float(zcfg.get("weight", 0)), float(zcfg.get("min", 0.15)), float(zcfg.get("max", 0.55))
    out_dir = Path(cfg["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    accum = int(cfg.get("grad_accum_steps", 12)); cache = {}; t0 = time.time()
    gn = torch.zeros(())
    hwcfg = cfg.get("fm_hand_weight") or {}

    def hand_weighted(w_box, P_, z0_):
        """FM loss weight W: 1 on the latent cells of the hand (SAM + dil px), rest_w on the other cells of the critic mask."""
        if not hwcfg: return w_box
        wh = box_unknown_cells(P_["cond"]["hand"].to(device), *z0_.shape[2:]).float(); wh[:, :, 0] = 0
        return wh + float(hwcfg.get("rest_w", 0.2)) * (w_box - wh).clamp(min=0)

    def pad_latents(w_, item):
        """No FM loss on the latent frames made only of padding (latent t >= 1 covers frames 4t-3 .. 4t)."""
        nr = int(item.get("n_real", NF))
        if nr < NF: w_[:, :, (nr + 2) // 4 + 1:] = 0

    vcfg = cfg.get("val") or {}
    val_items = []
    if int(vcfg.get("n_clips", 0)) > 0:                                                         # held out from training (deterministic)
        perm = list(range(len(items))); random.Random(12345).shuffle(perm)
        vset = set(perm[: int(vcfg["n_clips"])]); val_items = [items[i] for i in sorted(vset)]
        items = [it for i, it in enumerate(items) if i not in vset]
        print(f"[val] {len(val_items)} held-out windows, {len(items)} training windows", flush=True)
    val_ts = [float(t) for t in vcfg.get("ts", [960, 980])]; val_noises = int(vcfg.get("noises", 4))

    def val_loss():
        """FM loss on the held-out windows with fixed noises x fixed t (same for every checkpoint)."""
        tot = torch.zeros(2, device=device)
        projector.eval()
        for it_v in val_items:
            with torch.no_grad():
                Pv = prepare(it_v, False)
                rgb_v = torch.from_numpy(Pv["rgb"]).to(device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
                mc_v = Pv["reg"].float()[None, None]
                z0v = critic.encode(rgb_v); mvlv = critic.encode(rgb_v * (mc_v < 0.5)); mlv = official_mask_latents(mc_v, z0v)
                wv = box_unknown_cells(Pv["reg"], *z0v.shape[2:]).float(); wv[:, :, 0] = 0
                wv = hand_weighted(wv, Pv, z0v); pad_latents(wv, it_v)
                clv = critic.encode(Pv["ctrl"][None, None].expand(1, 3, -1, -1, -1) * 2 - 1)
                yv = torch.cat([clv, mlv.to(clv.dtype), mvlv.to(clv.dtype)], 1)
                Fl, h, w = z0v.shape[2:]; seq_len = math.ceil(h * w / 4 * Fl)
                full_ref = torch.zeros(1, z0v.shape[1], h, w, device=device, dtype=critic.dtype)
                for j in range(val_noises):
                    for tt in val_ts:
                        kk = int(torch.argmin((critic.timesteps - tt).abs())); t2, sg2 = critic.timesteps[kk].to(device), float(critic.sigmas[kk])
                        nz = torch.randn(z0v.shape, generator=torch.Generator().manual_seed(7000 + j)).to(device)
                        nsy = ((1 - sg2) * z0v.float() + sg2 * nz).to(critic.dtype); tg = nz - z0v.float()
                        with torch.autocast("cuda", dtype=critic.dtype):
                            pp = critic.tr(x=nsy, context=critic.context, t=t2.expand(1), seq_len=seq_len, y=yv.to(critic.dtype), full_ref=full_ref)
                        pp = (pp if torch.is_tensor(pp) else torch.stack(pp)).float(); wg_ = wv.expand_as(tg)
                        tot[0] += ((pp - tg) ** 2 * wg_).sum() / wg_.sum(); tot[1] += 1
            del Pv
        projector.train()
        return float(tot[0] / tot[1].clamp(min=1))

    att_w, pres_w = float(mcfg.get("att_w", 10.0)), float(mcfg.get("pres_w", 0.1))
    dcfg = cfg.get("depth_loss") or {}; dep_w = float(dcfg.get("weight", 0.0))

    # joint setting: the first jcfg.per_rank micro-steps of every update are labeled windows with L_GT
    jcfg = cfg.get("joint_gt") or {}; jg_n = int(jcfg.get("per_rank", 0)) if jcfg else 0; jg_w = float(jcfg.get("weight", 1.0)); gt_hist = []
    if jg_n:
        assert jg_n < accum, "joint_gt.per_rank < grad_accum_steps (the update must fall on a critic micro-step)"
        from critichand.gt import gt_cache, joint_loss
        gt_items = load_items(jcfg["json"]); gt = gt_cache(gt_items, jcfg["gt_cache"], cfg["mano_dir"])
        gt_order = list(range(len(gt_items))); random.Random(seed + 1).shuffle(gt_order)
        print(f"[init] joint training: per update {jg_n} labeled windows (of {len(gt_items)}) + {accum - jg_n} critic windows "
              f"(of {len(items)}); lambda_GT {jg_w}", flush=True)

        def gt_loss(itg):
            G, V = gt[stem_of(itg)]; n = len(V)
            if ace or mint:                                                                     # windows of whole videos: K at src_wh
                W0, H0 = itg["src_wh"]; K = {kk: float(itg["K"][kk]) for kk in ("fx", "fy", "cx", "cy")}
                if mint: pr = projector(read_window(itg, NF), K)
                else: pr = ace_forward(projector, ace_feats(itg), {**K, "image_width": W0, "image_height": H0}, device)
            else:                                                                               # ViDiHand: cut windows with cached features
                k_ = json.load(open(itg["camera_path"]))["frames"][0]["intrinsics"]; K = {kk: float(k_[kk]) for kk in ("fx", "fy", "cx", "cy")}
                d_ = FeatureWindowData(itg, itg.get("feat_dir", cfg.get("feat_dir")), NF)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pr = projector.forward_batched([d_.latent.to(device, torch.bfloat16)], n_video_frames=d_.n_video_frames, intrinsics_list=[d_.intrinsics])
                pr = {k: (v.float() if torch.is_tensor(v) else v) for k, v in pr[0].items()}
            G = torch.from_numpy(G).to(device); V = torch.from_numpy(V).to(device)
            L = joint_loss(joints_from_pred(pr, mano)[:n], G, V, K)
            if ace: L = L + joint_loss(pr["direct_joints_cam"][:n][:, :, OP_TO_MANO21].float(), G, V, K)   # ACE's direct joint head as well
            return L + F.binary_cross_entropy(pr["exists_2d"][:n].float().clamp(1e-5, 1 - 1e-5), V.float())

    # ------------------------------------------------------------------ training
    order = list(range(len(items))); random.Random(seed).shuffle(order)
    for step in range(int(cfg["max_steps"])):                                                   # step = micro-step (one window)
        u_, j_ = divmod(step, accum)
        if j_ < jg_n:                                                                           # labeled micro-step (joint setting)
            itg = gt_items[gt_order[((u_ * jg_n + j_)) % len(gt_order)]]
            with torch.autocast("cuda", enabled=False): Lg = gt_loss(itg)
            (jg_w * Lg / accum).backward(); gt_hist.append(float(Lg))
            continue
        it = items[order[((u_ * (accum - jg_n) + j_ - jg_n)) % len(order)]]
        t_step = time.time()
        P = prepare(it, True)
        key = stem_of(it)
        tick()
        if key not in cache:                                                                    # frozen video latents: once per window
            with torch.no_grad():
                rgb = torch.from_numpy(P["rgb"]).to(device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1    # (1,3,F,H,W) [-1,1]
                mcond = P["reg"].float()[None, None]                                            # critic mask m, 1 = generate
                z0 = critic.encode(rgb)
                mvl = critic.encode(rgb * (mcond < 0.5))                                        # video with m erased
                ml = official_mask_latents(mcond, z0)
                wgt = box_unknown_cells(P["reg"], *z0.shape[2:]).float(); wgt[:, :, 0] = 0      # loss on the cells of m, latent frames >= 1
                wgt = hand_weighted(wgt, P, z0); pad_latents(wgt, it)
            cache[key] = tuple(x.cpu() for x in (z0, mvl, ml, wgt))
            if len(cache) > int(cfg.get("latent_cache_clips", len(items))): cache.pop(next(iter(cache)))
        z0, mvl, ml, wgt = (x.to(device) for x in cache[key]); tick("video_latents")
        cl, ctrl_backward = critic.encode_ctrl_chunked(P["ctrl"][None, None].expand(1, 3, -1, -1, -1) * 2 - 1)
        tick("ctrl_encode")
        y = torch.cat([cl, ml.to(cl.dtype), mvl.to(cl.dtype)], dim=1)
        fm, sg = critic.fm_loss(z0, y, wgt, rng); tick("dit_forward")
        z_root = P["pred"]["cam_trans"][..., 2]
        z_reg = (F.relu(z_lo - z_root).pow(2) + F.relu(z_root - z_hi).pow(2)).mean() if w_z > 0 else torch.zeros((), device=device)
        L_att = L_pres = torch.zeros((), device=device); att_px = float("nan")
        if mcfg.get("enabled", True):                                                           # missed hands
            has_ = P["cond"]["has"]; nr_ = int(it.get("n_real", NF))
            if nr_ < P["F"]: has_ = has_.clone(); has_[nr_:] = False                            # not on padded frames
            L_att, L_pres, att_px = attraction_presence(P["pred"], mano, P["data"].intrinsics, P["W"], P["cond"]["tgt"], has_, device,
                                                        R=R, H=P["H"], F_=P["F"])
        L_dep = torch.zeros((), device=device)
        if dep_w > 0:                                                                           # L_depth: rendered hand depth vs DA3 on SAM pixels
            dmap = np.load(Path(dcfg["dir"]) / (key + ".npz"))["depth"][: P["F"]].astype(np.float32)
            if dmap.shape[1:] != (P["H"], P["W"]):
                import cv2
                dmap = np.stack([cv2.resize(x, (P["W"], P["H"]), interpolation=cv2.INTER_LINEAR) for x in dmap])
            dmap = torch.from_numpy(dmap).to(device)
            sm = torch.from_numpy(load_sam(it, P["F"], scfg["sam_dir"], P["H"], P["W"])).to(device).float()
            r_ = int(dcfg.get("sam_erode", 3))
            if r_ > 0: sm = 1 - F.max_pool2d((1 - sm)[:, None], 2 * r_ + 1, 1, r_)[:, 0]           # erode: no mixed hand / background depths
            ok = (P["m"] > 0.5) & (sm > 0.5) & (dmap > 0); ok[int(it.get("n_real", NF)):] = False
            if int(ok.sum()) >= 100: L_dep = (P["d"] - dmap).abs()[ok].mean()
        loss = float(cfg.get("fm_weight", 1.0)) * fm + w_z * z_reg + att_w * L_att + pres_w * L_pres + dep_w * L_dep
        if loss.requires_grad: (loss / accum).backward(retain_graph=True)   # critic -> control latent (leaf) + other terms -> head; keep the render graph
        tick("dit_backward")
        ctrl_backward()                                     # control latent grad -> VAE (chunk by chunk) -> control pixels -> head
        tick("ctrl_backward")
        del P, cl, y
        if (step + 1) % accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(params, float(cfg.get("max_grad_norm", 1.0)))
            opt.step(); opt.zero_grad(set_to_none=True)
        if step % int(cfg.get("log_every", 10)) == 0:
            print(f"step {step:6d}/{cfg['max_steps']}  loss={loss.item():.4f} fm={fm.item():.4f} sigma={sg:.3f}  z={z_root.median().item():.3f}"
                  f"[{z_root.min().item():.3f},{z_root.max().item():.3f}] zr={z_reg.item():.2e}  gn={float(gn):.3g}  att={att_px:.1f}px "
                  f"pres={float(L_pres):.3f} dep={float(L_dep) * 1000:.1f}mm  window={key[:40]}  dt={time.time() - t_step:.1f}s  "
                  f"peak_mem={torch.cuda.max_memory_allocated(device) / 1e9:.1f}GB  {time.time() - t0:.0f}s"
                  + (f"  gt_loss={np.mean(gt_hist[-20:]):.4f}" if gt_hist else ""), flush=True)
            tm.clear()
        if (step + 1) % int(cfg.get("save_every", 600)) == 0 or (val_items and step == 0):
            if step > 0:
                torch.save({"model_state": projector.state_dict(), "step": step + 1, "cfg": cfg}, out_dir / f"step_{step + 1}.pt")
            if val_items:
                tv = time.time(); vl = val_loss(); vstep = 0 if step == 0 else step + 1
                vr = json.loads((out_dir / "val_loss.json").read_text()) if (out_dir / "val_loss.json").exists() else {}
                vr[str(vstep)] = vl; (out_dir / "val_loss.json").write_text(json.dumps(vr, indent=1))
                best = min(vr, key=lambda k_: vr[k_])
                print(f"[val] step {vstep} (update {vstep // accum}): held-out loss {vl:.5f}  ({time.time() - tv:.0f}s)  "
                      f"best so far: step {best} {vr[best]:.5f}", flush=True)
    torch.save({"model_state": projector.state_dict(), "step": int(cfg["max_steps"]), "cfg": cfg}, out_dir / "final.pt")


if __name__ == "__main__":
    main()
