"""A trained CriticHand checkpoint (train.py: {"model_state": trained head, ...}) -> the model's released checkpoint format, so that the
official inference code of the model runs with the adapted head (everything else is copied from the released checkpoint).

  ACE-Ego-Hand:  python tools/export_checkpoint.py --model ace  --ckpt runs/labelfree_ace/final.pt --released ace_ego_hand_k.pt     --out ace_ego_hand_k.pt
  MINT:          python tools/export_checkpoint.py --model mint --ckpt runs/labelfree_mint/final.pt --released model.safetensors --out model.safetensors
  ViDiHand:      no export needed: pass final.pt to ViDiHand's inference.py as --projector_checkpoint.
"""
import argparse

import torch

TAP = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ace", "mint"])
    ap.add_argument("--ckpt", required=True); ap.add_argument("--released", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_state"]
    if a.model == "ace":                                                                        # projector of the tap-15 features replaced
        src = torch.load(a.released, map_location="cpu", weights_only=False)
        assert set(src["projectors"]) >= {f"l{TAP}.{k}" for k in state}, "not an ACE-Ego-Hand projector state"
        src["projectors"] = {f"l{TAP}.{k}": v.detach().cpu() for k, v in state.items()}
        torch.save(src, a.out)
    else:                                                                                       # hand + presence heads replaced
        from safetensors.torch import load_file, save_file
        sd = load_file(a.released)
        for k, v in state.items():
            assert k.startswith(("hand_head.", "hand_presence_head.")) and k in sd, k
            sd[k] = v.detach().cpu().to(sd[k].dtype).contiguous()
        save_file(sd, a.out)
    print(f"{len(state)} tensors of {a.ckpt} -> {a.out}")


if __name__ == "__main__":
    main()
