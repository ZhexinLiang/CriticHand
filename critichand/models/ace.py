"""ACE-Ego-Hand: the trainable projector (MemorySegmentBetasTransformer, 20.3M) on cached features of its frozen backbone
(tools/cache_ace_features.py: Wan2.2-Fun-5B tap-15 grid + raymap rays). Output = the common prediction dict (critichand/render.py)
for our smplx MANO. Requires ACE_ROOT (the ACE-Ego-Hand repository) and the released ACE-Ego-Hand checkpoint."""
import os
import sys
from pathlib import Path

import torch

from critichand import env

TAP = 15


def _ace_on_path():
    p = env.root("ACE_ROOT")
    if p not in sys.path: sys.path.append(p)                       # appended: the ACE repo's top-level modules must not shadow ours
    return Path(p)


def build_ace_projector(device, mano_models, released_ckpt, ckpt=None):
    """ckpt: None -> the released ACE-Ego-Hand projector (from released_ckpt); else one of our checkpoints ({"model_state": ...})."""
    import yaml
    ace = _ace_on_path()
    from ace_ego_hand.archs.projector.memory_projector import MemorySegmentBetasTransformer
    opt = yaml.safe_load(open(ace / "options/ace_ego_hand_k.yml"))
    pk = dict(opt["projector"]); pk.pop("self_ray_decode", None); pk["latent_channels"] = 3072
    proj = MemorySegmentBetasTransformer(**pk)
    proj.self_ray_decode = bool(opt["backbone"].get("self_ray_decode", False))
    proj.mixed_pnp_detach_mano = bool(opt["backbone"].get("mixed_pnp_detach_mano", False))
    src = torch.load(str(ckpt or released_ckpt), map_location="cpu", weights_only=False)
    if "projectors" in src: state = {k[len(f"l{TAP}."):]: v for k, v in src["projectors"].items() if k.startswith(f"l{TAP}.")}
    else: state = src["model_state"]
    proj.load_state_dict(state, strict=True)
    proj = proj.to(device)
    proj.set_mano_models(mano_models)                                       # {False: left, True: right}
    return proj


def load_ace_cache(ace_dir, stem):
    return torch.load(Path(ace_dir) / f"{stem}.pt", map_location="cpu", weights_only=False)


def ace_forward(proj, cache, intrinsics, device):
    """intrinsics: the clip's K dict (fx, fy, cx, cy, image_width, image_height) at any resolution; rescaled to the ACE encode size."""
    w, h = cache["enc_wh"]; sx, sy = w / float(intrinsics["image_width"]), h / float(intrinsics["image_height"])
    intr = {"fx": intrinsics["fx"] * sx, "fy": intrinsics["fy"] * sy, "cx": intrinsics["cx"] * sx, "cy": intrinsics["cy"] * sy,
            "image_width": w, "image_height": h}
    rays = None if cache.get("rays") is None else cache["rays"].unsqueeze(0).to(device)
    out = proj.forward_batched(cache["feat"].unsqueeze(0).to(device, torch.float32), n_video_frames=int(cache["n_video_frames"]),
                               intrinsics_list=[intr], pred_rays=rays)
    return out[0]


# ----------------------------------------------------------------------------------------------------------------------------
# frozen backbone (feature extraction; tools/cache_ace_features.py and, for windows without a cache, the trainer)
# ----------------------------------------------------------------------------------------------------------------------------
class AceBackbone:
    """The frozen ACE-Ego-Hand backbone. assets: dict with the released files
      checkpoint (ace_ego_hand_k.pt), model_root (Wan2.2-Fun-5B backbone dir), caption (caption embedding), mano (MANO dir), vae (VAE dir)."""

    def __init__(self, assets, device="cuda:0", seed=179):
        import random, yaml
        import numpy as np
        ace = _ace_on_path()
        torch.set_num_threads(2)                                            # numerics as the official ACE-Ego-Hand inference
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        random.seed(seed); np.random.seed(seed); torch.random.default_generator.manual_seed(seed)
        if str(device).startswith("cuda"): torch.cuda.manual_seed(seed)
        os.environ["ACE_EGO_HAND_MANO_DIR"] = str(assets["mano"])
        os.environ["ACE_EGO_HAND_VAE_ROOT"] = str(assets["vae"])
        from ace_ego_hand.models.geodit_model import GeoDitModel
        from ace_ego_hand.video_vae import load_vae
        self.option = yaml.safe_load((ace / "options/ace_ego_hand_k.yml").read_text())
        self.option["paths"]["model_root"] = str(assets["model_root"])
        self.option["paths"]["caption_embed"] = str(assets["caption"])
        self.option["paths"]["videox_config"] = str(ace / self.option["paths"]["videox_config"])
        self.device = torch.device(device)
        self.model = GeoDitModel(self.option, self.device)
        self.model.load_inference(str(assets["checkpoint"]))
        self.vae = load_vae(self.device)

    @staticmethod
    def decode_window(video, start, n_frames, wh):
        """Frames start.. of a source video, resized, RGB in [-1, 1]; padded with the last frame when the video is shorter."""
        import cv2, numpy as np
        cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start: raise RuntimeError(f"{video}: seek to {start} failed")
        fr = []
        while len(fr) < n_frames:
            ok, f = cap.read()
            if not ok: break
            if f.shape[1] != wh[0] or f.shape[0] != wh[1]: f = cv2.resize(f, wh, interpolation=cv2.INTER_AREA)
            fr.append(f[:, :, ::-1].copy())
        cap.release()
        if not fr: raise RuntimeError(f"{video}: no frame decoded from {start}")
        fr += [fr[-1]] * (n_frames - len(fr))
        return torch.from_numpy(np.stack(fr).astype(np.float32) / 255.0 * 2.0 - 1.0).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def __call__(self, video, start=0, n_frames=81, whole_clip=True):
        """Features of the window [start, start + n_frames) of a source video (whole_clip), or of a cut window video (start 0)."""
        import cv2
        from ace_ego_hand.video_vae import decode_video, encode
        from ace_ego_hand.archs.wan_backbone import fold_tokens
        from infer_video import _encode_size
        cap = cv2.VideoCapture(video); W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
        w, h = _encode_size(W, H, 832)
        pixels = self.decode_window(video, start, n_frames, (w, h)) if (start or whole_clip) else decode_video(video, n_frames, resize_hw=(w, h))
        ctrl = encode(self.vae, pixels, self.device).float()
        net = self.model.net; tap = int(self.option.get("backbone", {}).get("tap_layers", [15])[0])
        taps, _, grid = net.extract_features(ctrl.unsqueeze(0).to(self.device))
        feat = fold_tokens(taps[tap], grid).float()
        rays = net.raymap_heads[f"l{tap}"](feat).mean(dim=2) if (net.raymap and net.self_ray_pe) else None
        return {"feat": feat[0].to(torch.bfloat16).cpu(), "rays": None if rays is None else rays[0].float().cpu(),
                "enc_wh": (w, h), "src_wh": (W, H), "n_video_frames": n_frames, "tap": tap}
