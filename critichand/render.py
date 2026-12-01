"""MANO, differentiable mesh rendering and the depth control video.

All hand models output the same prediction dict per window:
  go (F, 2, 1, 3, 3) global orient, hp (F, 2, 15, 3, 3) finger pose, betas (F, 2, 10), cam_trans (F, 2, 3), exists_2d (F, 2)
with slot 0 = left hand, slot 1 = right hand, for smplx MANO (use_pca=False, flat_hand_mean=False).
"""
import torch

from critichand import env  # noqa: F401  (puts VIDIHAND_ROOT on sys.path)

OP_TO_BENCH = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]   # OpenPose-21 -> MANO16 + 5 tips


# ----------------------------------------------------------------------------------------------------------------------------
# MANO
# ----------------------------------------------------------------------------------------------------------------------------
def mano_forward_batch_full_safe(go_rotmat, hp_rotmat, betas, mano_model):
    """Singularity-free MANO forward (same outputs as vidihand_model.models.mano_utils.mano_forward_batch_full: joints_21, verts_778).
    The rotation-matrix -> axis-angle conversion of the global orient explodes near 180 deg; here MANO runs with an identity global
    orient (its pose mean for the global orient is zero, so this is exact) and the rotation is applied around the root joint,
    x' = R (x - J0) + J0, as smplx's kinematic chain does. The finger pose still goes through axis-angle (flat_hand_mean=False)."""
    from vidihand_model.models.mano_utils import rotmat_to_axis_angle, _MANO_TIP_IDS, _MANO_TO_OP
    B = go_rotmat.shape[0]
    R = go_rotmat.reshape(B, 3, 3)
    hp_aa = rotmat_to_axis_angle(hp_rotmat.reshape(B * 15, 3, 3)).reshape(B, 45)
    out = mano_model(global_orient=torch.zeros(B, 3, device=R.device, dtype=hp_aa.dtype), hand_pose=hp_aa, betas=betas)
    J0 = out.joints[:, :1]
    rot = lambda x: torch.einsum("bij,bnj->bni", R.to(x.dtype), x - J0) + J0
    verts, joints = rot(out.vertices), rot(out.joints)
    tips = verts[:, _MANO_TIP_IDS]
    joints_21 = torch.cat([joints, tips], dim=1)[:, _MANO_TO_OP]
    return joints_21, verts


def install_safe_mano():
    """Replace vidihand's mano_forward_batch_full by the safe version for every caller (they import it lazily)."""
    import vidihand_model.models.mano_utils as mu
    if getattr(mu, "_safe_installed", False): return
    mu._orig_mano_forward_batch_full = mu.mano_forward_batch_full
    mu.mano_forward_batch_full = mano_forward_batch_full_safe
    mu._safe_installed = True


def verts_from_pred(pred, mano, dev):
    """Camera-space vertices (F, 2, 778, 3) of a prediction dict."""
    from vidihand_model.models.mano_utils import mano_forward_batch_full
    F = pred["go"].shape[0]; V = []
    for k, right in ((0, False), (1, True)):
        _, v = mano_forward_batch_full(pred["go"][:, k].reshape(F, 3, 3).to(dev), pred["hp"][:, k].reshape(F, 15, 3, 3).to(dev),
                                       pred["betas"][:, k].to(dev), mano[right])
        V.append(v + pred["cam_trans"][:, k].to(dev).unsqueeze(1))
    return torch.stack(V, 1)


def joints_from_pred(pr, mano):
    """Differentiable camera-space MANO joints (F, 2, 21, 3), order MANO16 + 5 tips."""
    from vidihand_model.models.mano_utils import mano_forward_batch_full
    F_ = pr["go"].shape[0]; J = []
    for s in (0, 1):
        j, _ = mano_forward_batch_full(pr["go"][:, s].reshape(F_, 3, 3), pr["hp"][:, s], pr["betas"][:, s], mano[s == 1])
        J.append(j[:, OP_TO_BENCH] + pr["cam_trans"][:, s, None])
    return torch.stack(J, 1)


# ----------------------------------------------------------------------------------------------------------------------------
# renderer (nvdiffrast)
# ----------------------------------------------------------------------------------------------------------------------------
class MeshRenderer:
    """Both hands as one mesh per frame (right faces shifted by 778); a slot with vis 0 is moved far behind the camera."""

    def __init__(self, mano_faces_l, mano_faces_r, device):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.rast_ctx = dr.RasterizeCudaContext(device=device)
        self.device = device
        self.faces_l = mano_faces_l.to(device=device, dtype=torch.int32)
        self.faces_r = (mano_faces_r + 778).to(device=device, dtype=torch.int32)
        self.faces_both = torch.cat([self.faces_l, self.faces_r], dim=0).contiguous()
        col_l = torch.tensor((0.15, 0.20, 0.80), device=device).view(1, 3).expand(778, 3)
        col_r = torch.tensor((0.80, 0.15, 0.15), device=device).view(1, 3).expand(778, 3)
        self.colors_both = torch.cat([col_l, col_r], dim=0).contiguous()

    def _clip(self, verts_left, verts_right, vis_left, vis_right, intr, H, W):
        N = verts_left.shape[0]
        BEHIND = 1e3
        vl = verts_left + (1 - vis_left).view(N, 1, 1) * BEHIND
        vr = verts_right + (1 - vis_right).view(N, 1, 1) * BEHIND
        verts_cat = torch.cat([vl, vr], dim=1)
        fx, fy, cx, cy = intr.unbind(-1)
        eps_z = 0.05
        z = verts_cat[..., 2].clamp(min=eps_z)
        u = fx.unsqueeze(-1) * verts_cat[..., 0] / z + cx.unsqueeze(-1)
        v = fy.unsqueeze(-1) * verts_cat[..., 1] / z + cy.unsqueeze(-1)
        ndc_z = ((z - eps_z) / (5.0 - eps_z) * 2 - 1).clamp(-1.0, 1.0)
        pos_clip = torch.stack([2 * u / W - 1, 1 - 2 * v / H, ndc_z, torch.ones_like(ndc_z)], dim=-1).contiguous()
        return verts_cat, pos_clip

    def render_rgb_and_depth(self, verts_left, verts_right, vis_left, vis_right, intr, H, W):
        """-> rgb (N,H,W,3), camera-space z depth (N,H,W) (0 outside the hands), hard mask (N,H,W)."""
        N = verts_left.shape[0]
        verts_cat, pos_clip = self._clip(verts_left, verts_right, vis_left, vis_right, intr, H, W)
        rast, _ = self.dr.rasterize(self.rast_ctx, pos_clip, self.faces_both, resolution=[H, W])
        col = self.colors_both.unsqueeze(0).expand(N, -1, -1).contiguous()
        rgb, _ = self.dr.interpolate(col, rast, self.faces_both)
        rgb = self.dr.antialias(rgb, rast, pos_clip, self.faces_both)
        depth, _ = self.dr.interpolate(verts_cat[..., 2:3].contiguous(), rast, self.faces_both)
        mask = (rast[..., 3:4] > 0).to(rgb.dtype)
        return (torch.flip(rgb * mask, dims=[1]), torch.flip(depth.squeeze(-1) * mask.squeeze(-1), dims=[1]),
                torch.flip(mask.squeeze(-1), dims=[1]))                                       # nvdiffrast rows are bottom-up

    def render_silhouette(self, verts_left, verts_right, vis_left, vis_right, intr, H, W):
        """Soft antialiased silhouette (N, H, W) in [0, 1] (edge pixels on both sides carry gradient)."""
        N = verts_left.shape[0]
        verts_cat, pos_clip = self._clip(verts_left, verts_right, vis_left, vis_right, intr, H, W)
        rast, _ = self.dr.rasterize(self.rast_ctx, pos_clip, self.faces_both, resolution=[H, W])
        one = torch.ones(N, verts_cat.shape[1], 1, device=verts_cat.device, dtype=verts_cat.dtype)
        sil, _ = self.dr.interpolate(one, rast, self.faces_both)
        sil = self.dr.antialias(sil, rast, pos_clip, self.faces_both)
        return torch.flip(sil[..., 0], dims=[1])


def build_mano_and_renderer(device):
    """smplx MANO (left, right) + renderer."""
    import smplx
    from vidihand_model.models.mano_utils import MANO_CHECKPOINT_DIR
    mano_r = smplx.create(MANO_CHECKPOINT_DIR, model_type="mano", is_rhand=True, use_pca=False, flat_hand_mean=False).to(device).eval()
    mano_l = smplx.create(MANO_CHECKPOINT_DIR, model_type="mano", is_rhand=False, use_pca=False, flat_hand_mean=False).to(device).eval()
    for m in (mano_l, mano_r):
        for p in m.parameters():
            p.requires_grad_(False)
    fl = torch.as_tensor(mano_l.faces, dtype=torch.long); fr = torch.as_tensor(mano_r.faces, dtype=torch.long)
    return {False: mano_l, True: mano_r}, MeshRenderer(fl, fr, device)


def _project(pred, mano_models, renderer, intrinsics, H, W, silhouette=False, vis=None, dtype=torch.float32):
    from vidihand_model.models.mano_utils import mano_forward_batch_full
    F, K = pred["go"].shape[0], 2
    go = pred["go"].reshape(F * K, 3, 3); hp = pred["hp"].reshape(F * K, 15, 3, 3)
    bt = pred["betas"].reshape(F * K, 10); ct = pred["cam_trans"].reshape(F * K, 3)
    left_idx = torch.arange(0, F * K, 2, device=go.device); right_idx = torch.arange(1, F * K, 2, device=go.device)
    _, verts_l = mano_forward_batch_full(go[left_idx], hp[left_idx], bt[left_idx], mano_models[False])
    _, verts_r = mano_forward_batch_full(go[right_idx], hp[right_idx], bt[right_idx], mano_models[True])
    verts_l = verts_l + ct[left_idx].unsqueeze(1); verts_r = verts_r + ct[right_idx].unsqueeze(1)
    intr = torch.tensor([intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]], device=go.device, dtype=dtype).view(1, 4).expand(F, 4)
    vis_l = torch.ones(F, device=go.device, dtype=verts_l.dtype); vis_r = torch.ones(F, device=go.device, dtype=verts_r.dtype)
    if vis is not None: vis_l, vis_r = vis_l * vis[0], vis_r * vis[1]
    if silhouette:
        return renderer.render_silhouette(verts_l, verts_r, vis_l, vis_r, intr, H, W)
    return renderer.render_rgb_and_depth(verts_l, verts_r, vis_l, vis_r, intr, H, W)


def render_mesh(pred, mano, R, intr, H, W, F_, vis=None):
    """-> mesh depth d (F,H,W), hard mask m, soft silhouette s. vis: optional (left, right) per-frame 0/1 gates."""
    _, d, m = _project(pred, mano, R, intr, H, W, vis=vis)
    s = _project(pred, mano, R, intr, H, W, silhouette=True, vis=vis)
    return d[:F_], m[:F_], s[:F_].clamp(0, 1)


def depth_percentiles(D):
    """Per-frame p2 / p85 of D (detached), as the VideoX-Fun depth annotator."""
    flat = D.detach().flatten(1); n = flat.shape[1]
    return (flat.kthvalue(max(1, int(round(0.02 * n))), dim=1).values, flat.kthvalue(max(1, int(round(0.85 * n))), dim=1).values)


def control_aa(pred, mano, R, intr, H, W, F_, bg, pct, vis=None):
    """Depth control video (F, H, W) in [0, 1]: N(hand depth) composited over N(scene depth bg) with the hard visibility, then the
    nvdiffrast antialias of the composite (silhouette-edge gradient w.r.t. the vertices). N(x) = clip(1 - (x - p2) / (p85 - p2), 0, 1),
    pct = (p2, p85) fixed per clip; brighter = nearer. vis: optional (left, right) 0/1 gates."""
    dev = bg.device; V = verts_from_pred(pred, mano, dev)[:F_].float(); N = V.shape[0]
    gl = vis[0][:F_].float() if vis is not None else torch.ones(N, device=dev)
    gr = vis[1][:F_].float() if vis is not None else torch.ones(N, device=dev)
    vc = torch.cat([V[:, 0] + (1 - gl).view(N, 1, 1) * 1e3, V[:, 1] + (1 - gr).view(N, 1, 1) * 1e3], 1)
    eps_z = 0.05; z = vc[..., 2].clamp(min=eps_z)
    u = intr["fx"] * vc[..., 0] / z + intr["cx"]; v = intr["fy"] * vc[..., 1] / z + intr["cy"]
    ndc_z = ((z - eps_z) / (5.0 - eps_z) * 2 - 1).clamp(-1.0, 1.0)
    pos = torch.stack([2 * u / W - 1, 1 - 2 * v / H, ndc_z, torch.ones_like(ndc_z)], -1).contiguous()
    rast, _ = R.dr.rasterize(R.rast_ctx, pos, R.faces_both, resolution=[H, W])
    dep, _ = R.dr.interpolate(vc[..., 2:3].contiguous(), rast, R.faces_both)
    msk = rast[..., 3:4] > 0
    bg_gl = torch.flip(bg[:F_].float(), dims=[1])[..., None]
    p2, p85 = pct
    nrm = lambda x: (1.0 - (x - p2.view(-1, 1, 1, 1)) / (p85 - p2).clamp(min=1e-6).view(-1, 1, 1, 1)).clamp(0, 1)
    comp = R.dr.antialias(torch.where(msk, nrm(dep), nrm(bg_gl)).contiguous(), rast, pos, R.faces_both)
    return torch.flip(comp[..., 0], dims=[1])
