"""MANO helpers: rotation matrix -> axis-angle and the MANO forward pass with 21 joints (OpenPose order).

Adapted from ACE-Ego-Hand (https://github.com/ggxxii/ACE-Ego-Hand, ace_ego_hand/mano_utils.py), which is under the following license:

MIT License

Copyright (c) 2026 ACE Robotics

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import os

import torch

# the folder holding mano/ (MANO_LEFT.pkl, MANO_RIGHT.pkl); smplx.create appends mano/
MANO_CHECKPOINT_DIR = os.environ.get("VIDIHAND_MANO_DIR", os.environ.get("CKPT_ROOT", "."))

# 5 finger-tip vertex indices in the 778-vertex MANO mesh (OpenPose order).
_MANO_TIP_IDS = [744, 320, 443, 554, 671]
# Remap smplx's 16-joint output + 5 tips -> 21 OpenPose joints.
_MANO_TO_OP = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def rotmat_to_axis_angle(R):
    """Differentiable (B, 3, 3) -> (B, 3) via Rodrigues inverse."""
    cos_angle = (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2
    cos_angle = torch.clamp(cos_angle, -1 + 1e-7, 1 - 1e-7)
    angle = torch.acos(cos_angle)
    axis = torch.stack([R[:, 2, 1] - R[:, 1, 2],
                        R[:, 0, 2] - R[:, 2, 0],
                        R[:, 1, 0] - R[:, 0, 1]], dim=-1)
    norm = torch.norm(axis, dim=-1, keepdim=True).clamp(min=1e-8)
    axis = axis / norm
    return axis * angle.unsqueeze(-1)


def mano_forward_batch_full(go_rotmat, hp_rotmat, betas, mano_model):
    """Batched differentiable MANO forward, returns ``(joints_21, vertices_778)``.

    Args:
        go_rotmat: (B, 3, 3) or (B, 1, 3, 3) global orient rotmats
        hp_rotmat: (B, 15, 3, 3) hand-pose rotmats
        betas:     (B, 10)
        mano_model: smplx MANO module on the same device as the inputs.

    Returns:
        ``(joints_21, vertices_778)`` torch tensors on the model device.
    """
    B = go_rotmat.shape[0]
    go_aa = rotmat_to_axis_angle(go_rotmat.reshape(B, 3, 3))                 # (B, 3)
    hp_aa = rotmat_to_axis_angle(hp_rotmat.reshape(B * 15, 3, 3)).reshape(B, 45)
    out = mano_model(global_orient=go_aa, hand_pose=hp_aa, betas=betas)
    tips = out.vertices[:, _MANO_TIP_IDS]                                    # (B, 5, 3)
    joints_21 = torch.cat([out.joints, tips], dim=1)[:, _MANO_TO_OP]         # (B, 21, 3)
    return joints_21, out.vertices
