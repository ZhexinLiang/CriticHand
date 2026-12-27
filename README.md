<div align="center">

<h1>Video Diffusion Models as Critics: Learning 3D Hand Reconstruction from Unlabeled Video</h1>

<div>
    <a href="https://zhexinliang.github.io/" target="_blank">Zhexin Liang</a>&emsp;
    <a href="mailto:yuxi003@ntu.edu.sg" target="_blank">Yuxi Wang</a>&emsp;
    <a href="mailto:wenqi.ouyang@ntu.edu.sg" target="_blank">Wenqi Ouyang</a>&emsp;
    <a href="mailto:xingang.pan@ntu.edu.sg" target="_blank">Xingang Pan</a>
</div>
<div>
    S-Lab, Nanyang Technological University
</div>

<div>
    <h4 align="center">
        <a href="https://zhexinliang.github.io/CriticHand_page/" target="_blank">
        <img src="https://img.shields.io/badge/🐳-Project%20Page-blue">
        </a>
        <a href="https://arxiv.org/abs/XXXX.XXXXX" target="_blank">
        <img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg">
        </a>
    </h4>
</div>

<img src="assets/teaser.png" width="100%">

<strong>CriticHand adapts a released 3D hand model to a new domain from unlabeled video alone: a frozen video diffusion model (Wan2.2-Fun-A14B-Control) judges whether the video's hands can be regenerated from the depth of the predicted hands, and only the output head of the hand model is trained.</strong>

</div>

## :mega: Updates
- **2026.12**: Training code released.

## :mag: Overview

<img src="assets/pipeline.png" width="100%">

A released hand model predicts MANO hands for every frame of an unlabeled video. Their rendered depth, composited over a hand-free scene depth (DA3 depth with the hands removed using SAM), forms the control video. A frozen controllable video diffusion model regenerates the masked hand regions of the video under this control; its flow-matching loss, weighted toward the hands, is back-propagated through the frozen model, its VAE encoder and the renderer into the trainable head of the hand model.

## :desktop_computer: Requirements

CriticHand builds on the code of the hand models and of the critic; clone them and point the environment variables to them:

```
git clone https://github.com/<user>/CriticHand.git
cd CriticHand
conda create -n critichand python=3.10 -y
conda activate critichand
pip install -r requirements.txt

export VIDEOX_FUN_ROOT=/path/to/VideoX-Fun      # Wan2.2-Fun-A14B-Control (the critic)
export VIDIHAND_ROOT=/path/to/ViDiHand          # MANO utilities (all models) and the ViDiHand projector
export ACE_ROOT=/path/to/ACE-Ego-Hand           # only for ACE-Ego-Hand
export MINT_ROOT=/path/to/MINT                  # only for MINT
```

Data, weights and outputs are located through three more variables, used in `configs/` and `splits/`:

```
export DATA_ROOT=/path/to/datasets      # videos, camera files and (labeled data) GT MANO; splits/ paths are relative to it
export CKPT_ROOT=/path/to/checkpoints   # see below
export WORK_ROOT=/path/to/work          # preprocessed inputs and training outputs
export VIDIHAND_MANO_DIR=$CKPT_ROOT        # the folder holding mano/ (MANO_LEFT.pkl, MANO_RIGHT.pkl)
```

`$CKPT_ROOT` holds:

```
CKPT_ROOT
├── Wan2.2-Fun-A14B-Control        # the critic
├── mano                           # MANO_LEFT.pkl, MANO_RIGHT.pkl (https://mano.is.tue.mpg.de)
├── ace_ego_hand                   # released ACE-Ego-Hand: ace_ego_hand_k.pt, Wan2.2-Fun-5B-Control, caption_embed.pt, Wan2.2_VAE
├── mint                           # released MINT: model.safetensors
└── vidihand                       # released ViDiHand: projector.pt, projector_config.yaml
```

Each training run uses one GPU; the peak allocated memory is about 88 GB (we used one H200 per run).

## :running_woman: Inference

**1. Cut the test windows** (81-frame windows covering every frame of every test video; ACE-Ego-Hand and MINT read them directly, ViDiHand needs its cached features of them):

```
python tools/cut_windows.py --json splits/test.json --out $WORK_ROOT/cut_test      # -> splits/test_cut.json
```

**2. Predict** with a trained checkpoint (or `--ckpt released` for the released model) and assemble the windows per test video:

```
python predict.py --config configs/labelfree_ace.yaml --ckpt $WORK_ROOT/runs/labelfree_ace/final.pt \
    --json splits/test_cut.json --out $WORK_ROOT/pred/labelfree_ace
```

- `--config`: the training config of the model (model type and released weights).
- `--feat_dir`: cached features of the cut windows (ACE-Ego-Hand: optional, `tools/cache_ace_features.py --json splits/test_cut.json`; ViDiHand: required).
- `--datasets`: only these test datasets.
- Output: `<out>/<dataset>/<video id>.npz` with `joints3d` (T, 2, 21, 3; camera-space metres; left, right; MANO's 16 joints + the 5 fingertip vertices of the predicted MANO) and `valid` (T, 2).

**3. Evaluate:**

```
python evaluate.py --data $DATA_ROOT/datasets/egodemo_egopro_standard --pred $WORK_ROOT/pred/labelfree_ace/egodemo_egopro_standard --out metrics.json
```

- `--data`: a dataset folder with `manifests/split.json`, `mano/` and `cameras_json/`.
- The metrics follow Suppl. E.4: F1, FAcc, EPE2D\*, MPJPE\*, Wrist3D\*, root depth, wrist-aligned MPJPE\*, PA-MPJPE\* and jitter (\* = a missed hand is replaced by the MANO mean hand at 0.5 m on the ray through the image centre).

The trained head can also be used with the official inference code of each model: `tools/export_checkpoint.py` writes it into the released checkpoint format (ACE-Ego-Hand, MINT); ViDiHand loads `final.pt` directly (`--projector_checkpoint`).

## :train: Training

**1. Preprocess the training windows.** Every training window (81 frames of a source video, `splits/`) needs SAM 3.1 hand masks and DA3 metric depth:

```
python tools/prepare_sam_masks.py --json splits/train_egodemo_1h.json --out_dir $WORK_ROOT/sam --ckpt /path/to/sam3.1_multiplex.pt
python tools/prepare_da3_depth.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/da3 --model /path/to/DA3NESTED-GIANT-LARGE-1.1
```

- `--json`: the window list.
- `--out_dir` / `--out`: the output folder (`scene_depth.sam_dir` / `scene_depth.da3_dir` in the configs).
- `--shard` / `--n_shards`: split the list over several processes.

ACE-Ego-Hand features can be cached to save time; otherwise they are computed during training:

```
python tools/cache_ace_features.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/ace_features \
    --checkpoint $CKPT_ROOT/ace_ego_hand/ace_ego_hand_k.pt --model_root $CKPT_ROOT/ace_ego_hand/Wan2.2-Fun-5B-Control \
    --caption $CKPT_ROOT/ace_ego_hand/caption_embed.pt --mano $CKPT_ROOT --vae $CKPT_ROOT/ace_ego_hand/Wan2.2_VAE
```

ViDiHand runs on cut window videos with cached backbone features:

```
python tools/cut_windows.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/cut
python tools/cut_windows.py --json splits/train_labeled.json --out $WORK_ROOT/cut_gt --joint_n 4800 --feat_dir $WORK_ROOT/cut_gt/features   # joint setting
```

Then cache the features of `$WORK_ROOT/cut` (to `$WORK_ROOT/vidihand_features`) and `$WORK_ROOT/cut_gt` with ViDiHand's `cache_features.py`.

**2. Train.**

```
python train.py --config configs/labelfree_ace.yaml
```

- `--config`: one of
  - `configs/labelfree_{ace,mint,vidihand}.yaml`: label-free, 1 h of unlabeled EgoDemo video (`splits/train_egodemo_1h.json`), 400 updates of 12 windows;
  - `configs/joint_{ace,mint,vidihand}.yaml`: the same plus 12 labeled windows per update (`splits/train_labeled.json`), λ<sub>GT</sub> = 1;
  - `configs/joint_ace_gtw{0.3,0.1}.yaml`: the λ<sub>GT</sub> sweep.
- Checkpoints (`step_<n>.pt`, `final.pt`) and the held-out critic loss (`val_loss.json`) are written to `$WORK_ROOT/runs/<config name>`.

## :love_you_gesture: Citation

If you find our work useful for your research, please consider citing the paper:

```
@article{liang2026critichand,
  title={Video Diffusion Models as Critics: Learning 3D Hand Reconstruction from Unlabeled Video},
  author={Liang, Zhexin and Wang, Yuxi and Ouyang, Wenqi and Pan, Xingang},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

### Contact

If you have any questions, please feel free to reach out at `zhexinliang@gmail.com`.
