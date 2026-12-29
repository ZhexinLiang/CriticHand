"""ViDiHand: the trainable projection head (TransformerDecoderMANOHeadXAttnHeatmap, 37.3M) on cached features of its frozen
VACE backbone (DiT layer-15 features at denoising step 34, extracted with ViDiHand's own feature caching). Its output already is the
common prediction dict (critichand/render.py). Requires VIDIHAND_ROOT."""
import torch
import yaml

from critichand import env  # noqa: F401


def build_vidihand_projector(cfg_path, ckpt_path, device, mano_models_gpu):
    """ViDiHand projector with its released configuration, initialized from ckpt_path (released projector.pt or one of ours)."""
    import vidihand_model.models.mano_utils as mu
    from critichand.render import install_safe_mano
    install_safe_mano(mu)                                                   # the projector calls ViDiHand's own MANO forward
    from vidihand_model.models import TransformerDecoderMANOHeadXAttnHeatmap
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    model = TransformerDecoderMANOHeadXAttnHeatmap(
        n_joints_heatmap=int(cfg["td_heatmap_n_joints"]),
        origin_joint_idx=int(cfg["td_heatmap_origin_joint_idx"]),
        heatmap_range_margin=float(cfg["td_heatmap_range_margin"]),
        pnp_min_visible=int(cfg["td_heatmap_pnp_min_visible"]),
        mano_models=mano_models_gpu,
        temporal_smooth=bool(cfg.get("td_heatmap_temporal_smooth", False)),
        xattn_num_heads=int(cfg["td_xattn_num_heads"]),
        xattn_dropout=float(cfg["td_xattn_dropout"]),
        xattn_bidirectional=bool(cfg.get("td_xattn_bidirectional", True)),
        xattn_use_offset_mlp=bool(cfg.get("td_xattn_use_offset_mlp", True)),
        latent_channels=int(cfg.get("latent_channels", 1536)),
        hidden_dim=int(cfg["v2_td_hidden_dim"]),
        num_shared_decoder_layers=int(cfg["v2_td_num_shared_decoder_layers"]),
        num_cls_decoder_layers=int(cfg["v2_td_num_cls_decoder_layers"]),
        num_reg_decoder_layers=int(cfg["v2_td_num_reg_decoder_layers"]),
        aux_loss=bool(cfg["v2_td_aux_loss"]),
        cam_intrinsics_mode=str(cfg["v2_td_cam_intrinsics_mode"]),
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    old_sd = state["model_state"] if isinstance(state, dict) and "model_state" in state \
        else state.get("model_state_dict", state.get("state_dict", state))
    new_sd = model.state_dict()
    n_kept = n_skipped = 0
    for k, v_old in old_sd.items():
        if k in new_sd and new_sd[k].shape == v_old.shape:
            new_sd[k] = v_old; n_kept += 1
        else:
            n_skipped += 1
    model.load_state_dict(new_sd, strict=False)
    print(f"[projector] init from {ckpt_path}: {n_kept} tensors kept, {n_skipped} skipped")
    return model, cfg
