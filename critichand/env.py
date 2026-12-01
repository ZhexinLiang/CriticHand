"""Locations of the third-party code CriticHand builds on (cloned separately, see README):

  VIDEOX_FUN_ROOT  VideoX-Fun (Wan2.2-Fun-A14B-Control critic)
  VIDIHAND_ROOT    ViDiHand code (projector, MANO utilities used by every hand model)
  ACE_ROOT         ACE-Ego-Hand code (projector, backbone)
  MINT_ROOT        MINT code (hand heads, frozen trunk)

Each variable points to the root of the corresponding repository; the root is put on sys.path on import.
"""
import os
import sys

ROOTS = {k: os.environ.get(k) for k in ("VIDEOX_FUN_ROOT", "VIDIHAND_ROOT", "ACE_ROOT", "MINT_ROOT")}


def root(name):
    p = ROOTS.get(name)
    if not p:
        raise RuntimeError(f"environment variable {name} is not set (see README, Requirements)")
    return p


def add_paths(*names):
    for n in names or ROOTS:
        p = ROOTS.get(n)
        if p and p not in sys.path:
            sys.path.insert(0, p)


add_paths("VIDIHAND_ROOT", "VIDEOX_FUN_ROOT")
