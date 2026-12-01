"""The frozen video diffusion critic: Wan2.2-Fun-A14B-Control (high-noise expert), its flow-matching loss on the masked video
reconstruction (Sec. 3.3), and the chunked, exact backpropagation through the VAE encoder of the control video (Suppl. D.4)."""
import math
import os

import torch
import torch.nn.functional as F

from critichand import env


class A14BCritic:
    def __init__(self, acfg, prompt, device, dtype=torch.bfloat16):
        from omegaconf import OmegaConf
        from diffusers import FlowMatchEulerDiscreteScheduler
        from videox_fun.models import AutoencoderKLWan, AutoTokenizer, Wan2_2Transformer3DModel, WanT5EncoderModel
        from videox_fun.utils import filter_kwargs
        self.device, self.dtype = device, dtype
        md = acfg["model_dir"]
        cfg = OmegaConf.load(os.path.join(env.root("VIDEOX_FUN_ROOT"), acfg.get("config_path", "config/wan2.2/wan_civitai_i2v.yaml")))
        tk = OmegaConf.to_container(cfg["transformer_additional_kwargs"])
        self.boundary = float(tk.get("boundary", 0.9)); self.expert = acfg.get("expert", "high")
        sub = tk["transformer_high_noise_model_subpath"] if self.expert == "high" else tk["transformer_low_noise_model_subpath"]
        self.tr = Wan2_2Transformer3DModel.from_pretrained(os.path.join(md, sub), transformer_additional_kwargs=tk,
                                                           low_cpu_mem_usage=True, torch_dtype=dtype).to(device)
        self.tr.requires_grad_(False)
        # grad_checkpointing: true = every block, false = none, int k = only the first k of the 40 blocks
        gc = acfg.get("grad_checkpointing", True); nb = len(self.tr.blocks)
        n_ckpt = nb if gc is True else 0 if gc is False else int(gc)
        self.tr.eval()
        from torch.utils.checkpoint import checkpoint
        for b in list(self.tr.blocks)[:n_ckpt]:
            b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(b.forward)
        print(f"[a14b] gradient checkpointing on {n_ckpt}/{nb} blocks", flush=True)
        self.vae = AutoencoderKLWan.from_pretrained(os.path.join(md, cfg["vae_kwargs"].get("vae_subpath", "vae")),
                                                    additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(device, dtype)
        self.vae.requires_grad_(False).eval()
        tok = AutoTokenizer.from_pretrained(os.path.join(md, cfg["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")))
        te = WanT5EncoderModel.from_pretrained(os.path.join(md, cfg["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
                                               additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
                                               low_cpu_mem_usage=True, torch_dtype=dtype)
        t5_dev = torch.device(acfg.get("t5_device", str(device)))                              # "cpu": keep the T5 off the GPU
        te = (te.float() if t5_dev.type == "cpu" else te).to(t5_dev).eval()
        with torch.no_grad():                                                                   # the fixed prompt is encoded once
            ti = tok([prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
            sl = ti.attention_mask.gt(0).sum(dim=1).long()
            emb = te(ti.input_ids.to(t5_dev), attention_mask=ti.attention_mask.to(t5_dev))[0].to(device, dtype)
            self.context = [u[:v] for u, v in zip(emb, sl)]
        del te; torch.cuda.empty_cache()
        self.sched = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(cfg["scheduler_kwargs"])))
        self.timesteps = self.sched.timesteps.float(); self.sigmas = self.sched.sigmas.float()
        t_lo, t_hi = acfg.get("t_range", [self.boundary * 1000, 1000])
        if self.expert == "high": t_lo = max(t_lo, self.boundary * 1000)
        else: t_hi = min(t_hi, self.boundary * 1000)
        self.idx = torch.nonzero((self.timesteps >= t_lo) & (self.timesteps < t_hi + 1e-3)).flatten()
        print(f"[a14b] expert={self.expert} boundary={self.boundary} -> {len(self.idx)} train timesteps in "
              f"[{self.timesteps[self.idx].min():.0f}, {self.timesteps[self.idx].max():.0f}] (sigma "
              f"{self.sigmas[self.idx].min():.3f}-{self.sigmas[self.idx].max():.3f})", flush=True)

    def encode(self, video):                                                                    # (1,3,F,H,W) in [-1,1]
        return self.vae.encode(video.to(self.dtype))[0].mode()

    def encode_ctrl_chunked(self, video):
        """Encode the control video WITH a gradient path in constant memory (a plain differentiable encode of 81 frames does not fit).
        Returns (latent leaf, backward_fn):
          forward  - no-grad pass over the VAE's own 1,4,4,... temporal chunks, snapshotting the causal feature cache before each chunk;
          backward - backward_fn() re-encodes the chunks LAST to FIRST with grad from their snapshotted caches; each chunk's input cache
                     is a leaf, so its gradient is passed on to the previous chunk's output cache: the gradient through the causal
                     cross-chunk cache is kept, identical to a non-chunked differentiable encode.
        Forward = vae.encode(video).mode()."""
        inner, scale = self.vae.model, [s.to(self.device, self.dtype) for s in self.vae.scale]
        x_graph = video.to(self.dtype)
        x = x_graph.detach().requires_grad_(True); T = x.shape[2]; n = 1 + (T - 1) // 4
        sl = [slice(0, 1)] + [slice(1 + 4 * (i - 1), 1 + 4 * i) for i in range(1, n)]
        snaps, outs = [], []
        with torch.no_grad():
            inner.clear_cache()
            for i in range(n):
                snaps.append([c.detach() if torch.is_tensor(c) else c for c in inner._enc_feat_map])
                inner._enc_conv_idx = [0]
                outs.append(inner.encoder(x[:, :, sl[i]], feat_cache=inner._enc_feat_map, feat_idx=inner._enc_conv_idx))
            inner.clear_cache()
        out_leaf = torch.cat(outs, 2).detach().requires_grad_(True)

        def head(o):                                                                            # conv1 -> mu -> latent normalization
            mu = inner.conv1(o).chunk(2, dim=1)[0]
            return (mu - scale[0].view(1, inner.z_dim, 1, 1, 1)) * scale[1].view(1, inner.z_dim, 1, 1, 1)
        with torch.no_grad():
            lat = head(out_leaf)
        lat_leaf = lat.detach().requires_grad_(True)

        def backward_fn():
            if lat_leaf.grad is None: return
            with torch.enable_grad():
                torch.autograd.backward(head(out_leaf), lat_leaf.grad)
            g_out = out_leaf.grad
            g_cache = None                                                                      # grads w.r.t. chunk i's OUTPUT cache
            for i in reversed(range(n)):
                c_in = [c.detach().requires_grad_(True) if torch.is_tensor(c) else c for c in snaps[i]]
                inner._enc_feat_map = list(c_in); inner._enc_conv_idx = [0]
                with torch.enable_grad():
                    o_i = inner.encoder(x[:, :, sl[i]], feat_cache=inner._enc_feat_map, feat_idx=inner._enc_conv_idx)
                    outs_, grads_ = [o_i], [g_out[:, :, i:i + 1]]
                    carry = [None] * len(c_in)                                                  # cache entries passed through unchanged
                    if g_cache is not None:
                        for j, (co, gc) in enumerate(zip(inner._enc_feat_map, g_cache)):
                            if gc is None or not torch.is_tensor(co): continue
                            if co is c_in[j]: carry[j] = gc
                            elif co.requires_grad: outs_.append(co); grads_.append(gc.to(co.dtype))
                    torch.autograd.backward(outs_, grads_)
                g_cache = [(c.grad if torch.is_tensor(c) and c.grad is not None else None) for c in c_in]
                g_cache = [cr if g is None else (g if cr is None else g + cr) for g, cr in zip(g_cache, carry)]
                del o_i, outs_, grads_, c_in
            inner.clear_cache()
            if x.grad is not None and x_graph.requires_grad:
                torch.autograd.backward(x_graph, x.grad)                                        # into the renderer and the hand model
        return lat_leaf, backward_fn

    def fm_loss(self, z0, y, weight, rng):
        """Weighted flow-matching loss (Eq. 4) at one random timestep of the expert's range."""
        k = self.idx[torch.randint(len(self.idx), (1,), generator=rng)]
        t, sg = self.timesteps[k].to(self.device), self.sigmas[k].to(self.device, torch.float32)
        noise = torch.randn(z0.shape, generator=rng).to(self.device, torch.float32)
        z0f = z0.float()
        noisy = ((1 - sg) * z0f + sg * noise).to(self.dtype)
        target = noise - z0f
        Fl, h, w = z0.shape[2:]
        seq_len = math.ceil(h * w / 4 * Fl)
        full_ref = torch.zeros(1, z0.shape[1], h, w, device=self.device, dtype=self.dtype)
        with torch.autocast("cuda", dtype=self.dtype):
            pred = self.tr(x=noisy, context=self.context, t=t.expand(1), seq_len=seq_len, y=y.to(self.dtype), full_ref=full_ref)
        pred = (pred if torch.is_tensor(pred) else torch.stack(pred)).float()
        wgt = weight.expand_as(target)
        loss = ((pred - target) ** 2 * wgt).sum() / wgt.sum().clamp(min=1.0)
        return loss, float(sg)


def official_mask_latents(mask_cond, latents):
    """mask_cond (1,1,F,H,W) 1 = generate -> (1,4,F_lat,h,w), as the Wan2.2-Fun control pipeline."""
    from videox_fun.pipeline.pipeline_wan2_2_fun_control import resize_mask
    mc = torch.cat([torch.repeat_interleave(mask_cond[:, :, 0:1], repeats=4, dim=2), mask_cond[:, :, 1:]], dim=2)
    bs, _, f4, H, W = mc.shape
    mc = mc.view(bs, f4 // 4, 4, H, W).transpose(1, 2)
    return resize_mask(1 - mc, latents, True)


def box_unknown_cells(region, F_lat, h, w):
    """Latent-cell map (1, 1, F_lat, h, w) of a pixel region: a cell counts if any of its pixels / any of its 4 sub-frames is in the
    region; latent frame 0 never."""
    n = F_lat - 1
    unk = F.adaptive_max_pool2d(region.float().unsqueeze(1), (h, w)).squeeze(1)
    m = 1.0 - unk
    m4 = torch.cat([m[:1].expand(4, -1, -1), m[1: 1 + 4 * n]], 0).reshape(F_lat, 4, h, w).permute(1, 0, 2, 3).unsqueeze(0)
    cell_known = m4.amin(1, keepdim=True); cell_known[:, :, :1] = 1.0
    return 1.0 - cell_known
