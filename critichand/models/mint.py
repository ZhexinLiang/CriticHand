"""MINT: the frozen 0.9B aggregator + camera / FoV heads run on the fly; only hand_head + hand_presence_head (6.98M) are trained.
Follows MINT's own inference route (32-frame windows overlapping by 1, the overlap frame of a later window dropped; MINT's K = mean of
the predicted FoV intrinsics; translation re-solved under the supplied K by the point-to-ray solve). Output = the common prediction
dict (critichand/render.py) for our smplx MANO (flat_hand_mean=False: hand_mean subtracted in axis-angle). Requires MINT_ROOT (the MINT
repository) and the released MINT checkpoint (model.safetensors)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

from critichand import env

SIZE_HW, WINDOW = (378, 518), 32


def _mint_on_path():
    p = env.root("MINT_ROOT")
    if p not in sys.path: sys.path.append(p)
    return Path(p)


def rot6d_to_mat(r6):
    """MINT's Gram-Schmidt (rows b0, b1, b2)."""
    a0, a1 = r6[..., 0:3], r6[..., 3:6]
    b0 = a0 / a0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b1 = a1 - (b0 * a1).sum(-1, keepdim=True) * b0; b1 = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.stack([b0, b1, torch.cross(b0, b1, dim=-1)], dim=-2)


def solve_shift(J, Kp, K):
    """J (..., 21, 3) in the camera of the 3x3 matrix Kp -> shift that moves J to the supplied K (dict fx, fy, cx, cy): project with Kp,
    re-solve the wrist by point-to-ray least squares under K (differentiable)."""
    fxp, fyp, cxp, cyp = Kp[0, 0], Kp[1, 1], Kp[0, 2], Kp[1, 2]
    fx, fy, cx, cy = (float(K[k]) for k in ("fx", "fy", "cx", "cy"))
    Z = J[..., 2].clamp_min(1e-4)
    u = J[..., 0] / Z * fxp + cxp; v = J[..., 1] / Z * fyp + cyp
    rays = torch.nn.functional.normalize(torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], -1), dim=-1)
    P = torch.eye(3, device=J.device) - rays[..., :, None] * rays[..., None, :]
    rel = J - J[..., :1, :]
    A = P.mean(-3); b = (P @ rel[..., None]).squeeze(-1).mean(-2)
    t = torch.linalg.solve(A, -b)
    depth = (fx * fy / (fxp * fyp)).sqrt() * J[..., 0, 2]                                  # fallback for an ill-conditioned solve
    prior = torch.stack([(u[..., 0] - cx) / fx, (v[..., 0] - cy) / fy, torch.ones_like(u[..., 0])], -1) * depth[..., None]
    ev = torch.linalg.eigvalsh(A.detach()); ok = (ev[..., 0] > 0) & (ev[..., -1] / ev[..., 0].clamp_min(1e-12) <= 1e6) & torch.isfinite(t).all(-1)
    ok = ok & ((rel[..., 2] + t[..., None, 2]) > 1e-3).all(-1)
    t = torch.where(ok[..., None], t, prior)
    return t - J[..., 0, :]


class _Frozen:
    """The frozen MINT trunk shared by student and teacher; memoizes the last clip so the teacher reuses the student's tokens."""
    def __init__(self, device, released_ckpt):
        import yaml
        mint = _mint_on_path()
        from model_train.models import build_model
        from model_train.utils.weight_loader import load_state_dict_file
        mcfg = dict(yaml.safe_load(open(mint / "configs/training/mint_step2.yaml"))["model"]); mcfg["pretrained"] = None; mcfg["_ckpt_provided"] = True
        self.model = build_model(mcfg); self.sd = load_state_dict_file(str(released_ckpt))
        missing, _ = self.model.load_state_dict(self.sd, strict=False)
        assert not missing, missing[:5]
        self.model = self.model.to(device).eval().requires_grad_(False); self.device = device; self._key = None; self._val = None

    @torch.no_grad()
    def tokens(self, frames):
        """frames uint8 (N, H, W, 3) numpy -> per window (start, end, last-layer tokens, patch_start_idx, pose_enc)."""
        key = (id(frames), frames.shape)
        if key == self._key: return self._val
        from model_train.data.transforms import preprocess_frames
        from mint.inference.engine import _window_bounds
        x = preprocess_frames(frames, SIZE_HW); N = x.shape[0]; bb = self.model.backbone; out = []
        for s, e in _window_bounds(N, WINDOW, 1, full_tail=False):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                bb.clean_kv_cache()
                imgs, _ = bb._normalize_input(x[s:e].unsqueeze(0).to(self.device))
                agg, psi = bb._aggregate_features(imgs)
                pe = bb._predict_camera(agg)["pose_enc"]
            out.append((s, e, agg[-1], psi, pe[0].float()))
        bb.clean_kv_cache()
        self._key, self._val = key, out
        return out


class MintHands(nn.Module):
    """Trainable MINT hand + presence heads on the shared frozen trunk. state_dict() = the two heads only."""
    def __init__(self, device, mano_models, released_ckpt, ckpt=None, frozen=None):
        super().__init__()
        self._f = [frozen or _Frozen(device, released_ckpt)]                                 # plain list: not a submodule
        import copy
        m = self._f[0].model
        self.hand_head = copy.deepcopy(m.hand_head).requires_grad_(True)
        self.hand_presence_head = copy.deepcopy(m.hand_presence_head).requires_grad_(True)
        if ckpt is not None: self.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=False)["model_state"], strict=True)
        self.to(device); self._mano = mano_models; self.device = device
        self._hand_mean = {s: mano_models[s == 1].hand_mean.detach().reshape(15, 3).to(device) for s in (0, 1)}

    @property
    def frozen(self):
        return self._f[0]

    def forward(self, frames, K):
        """frames uint8 (N, H0, W0, 3) numpy (native video resolution); K: dict fx, fy, cx, cy at H0 x W0."""
        from vidihand_model.models.mano_utils import rotmat_to_axis_angle, mano_forward_batch_full
        from smplx.lbs import batch_rodrigues
        from model_train._vendor.lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
        N, H0, W0 = frames.shape[:3]; hands, logits, pes = [], [], []
        for wi, (s, e, tok, psi, pe) in enumerate(self.frozen.tokens(frames)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.hand_head(tok, psi)
                if hasattr(self.hand_head, "pop_auxiliary_predictions"): self.hand_head.pop_auxiliary_predictions()
                if hasattr(self.hand_head, "pop_diagnostic_metrics"): self.hand_head.pop_diagnostic_metrics()
                pl = self.hand_presence_head(tok, psi)
            j0 = 0 if wi == 0 else 1
            hands.append(h[0][j0:].float()); logits.append(pl[0][j0:].float()); pes.append(pe[j0:])
        hand = torch.cat(hands).reshape(N, 2, 109); logit = torch.cat(logits).reshape(N, 2); pe = torch.cat(pes)
        _, intr = pose_encoding_to_extri_intri(pe[None].cpu(), image_size_hw=(H0, W0))
        Kp = intr[0].mean(0).to(self.device).float()
        go = rot6d_to_mat(hand[..., 3:9])
        hp_aa = rotmat_to_axis_angle(rot6d_to_mat(hand[..., 9:99].reshape(N, 2, 15, 6)).reshape(-1, 3, 3)).reshape(N, 2, 15, 3)
        hp_aa = torch.cat([hp_aa[:, :1] * torch.tensor([1.0, -1.0, -1.0], device=self.device), hp_aa[:, 1:]], 1)   # left: undo the mirror
        hp_aa = torch.stack([hp_aa[:, s] - self._hand_mean[s] for s in (0, 1)], 1)              # absolute -> flat_hand_mean=False
        hp = batch_rodrigues(hp_aa.reshape(-1, 3)).reshape(N, 2, 15, 3, 3)
        betas = hand[..., 99:109]; wrist = hand[..., :3]
        ct, J = [], []
        for s in (0, 1):
            j, _ = mano_forward_batch_full(go[:, s], hp[:, s], betas[:, s], self._mano[s == 1])
            ct.append(wrist[:, s] - j[:, 0]); J.append(j - j[:, :1] + wrist[:, s, None])
        cam_trans, J = torch.stack(ct, 1), torch.stack(J, 1)
        cam_trans = cam_trans + solve_shift(J, Kp, K)
        return {"go": go.unsqueeze(2), "hp": hp, "betas": betas, "cam_trans": cam_trans, "exists_2d": torch.sigmoid(logit),
                "presence_logits": logit, "K_mint": Kp}
