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
        <a href="https://arxiv.org/abs/2612.43640" target="_blank">
        <img src="https://img.shields.io/badge/arXiv-2612.43640-b31b1b.svg">
        </a>
        <img src="https://visitor-badge.laobi.icu/badge?page_id=ZhexinLiang.CriticHand">
    </h4>
</div>

<img src="assets/teaser.png" width="100%">

<strong>CriticHand adapts a released 3D hand model to a new domain from unlabeled video alone: a frozen video diffusion model (Wan2.2-Fun-A14B-Control) judges whether the video's hands can be regenerated from the depth of the predicted hands, and only the output head of the hand model is trained.</strong>

</div>

## :mega: Updates
- **2026.12**: Training and inference code released.
- **2026.12**: [Trained weights](#trained-weights) released.
- **2026.12**: Paper released on [arXiv](https://arxiv.org/abs/2612.43640).

## :mag: Overview

<img src="assets/pipeline.png" width="100%">

A released hand model predicts MANO hands for every frame of an unlabeled video. Their rendered depth, composited over a hand-free scene depth (DA3 depth with the hands removed), forms the control video. A frozen controllable video diffusion model regenerates the masked hand regions of the video under this control; its flow-matching loss, weighted toward the hands, is back-propagated through the frozen model, its VAE encoder and the renderer into the trainable head of the hand model. A metric-depth loss and a missed-hand module regularize the training.

## :desktop_computer: Requirements

CriticHand builds on the code of the hand models and of the critic; clone them and point the environment variables to them:

```
git clone https://github.com/ZhexinLiang/CriticHand.git
cd CriticHand
conda create -n critichand python=3.10 -y
conda activate critichand
pip install -r requirements.txt

export VIDEOX_FUN_ROOT=/path/to/VideoX-Fun      # Wan2.2-Fun-A14B-Control (the critic)
export VIDIHAND_ROOT=/path/to/ViDiHand          # only for ViDiHand (earlier version, see below)
export ACE_ROOT=/path/to/ACE-Ego-Hand           # only for ACE-Ego-Hand
export MINT_ROOT=/path/to/MINT                  # only for MINT
export PYTHONPATH=$MINT_ROOT/model_train:$MINT_ROOT/model_train/_vendor:$PYTHONPATH   # only for MINT
```

Third-party code and weights are not included in this repository; get them from their official pages and follow their licenses:

| | Code | Weights |
|---|---|---|
| Critic | [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) | [Wan2.2-Fun-A14B-Control](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control) |
| ACE-Ego-Hand | [ACE-Ego-Hand](https://github.com/ggxxii/ACE-Ego-Hand) | [ace_ego_hand_k.pt](https://huggingface.co/ACERobotics/ACE-Ego-Hand), [Wan2.2-Fun-5B-Control](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control) |
| MINT | [MINT](https://github.com/wuji-technology/wuji-ego-mint) | [model.safetensors](https://huggingface.co/ZZJAsher/mint_v1) |
| Hand model | – | [MANO](https://mano.is.tue.mpg.de) |
| Renderer | [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | – |
| Hand masks (training only) | [SAM 3](https://github.com/facebookresearch/sam3) | [sam3.1_multiplex.pt](https://huggingface.co/facebook/sam3.1) (access on request) |
| Metric depth (training only) | [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | [DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) |

- nvdiffrast: `pip install git+https://github.com/NVlabs/nvdiffrast.git`.
- SAM 3 and Depth-Anything-3 are only needed for the preprocessing of the unlabeled training windows. Install each from its repository (`git clone`, then `pip install -e .`). SAM 3 asks for Python 3.12 and PyTorch 2.7 or higher, so use a separate environment for it.
- ACE-Ego-Hand: set up its repository as described there, including `third_party/` (VideoX-Fun) and `ckpt/Wan2.2-Fun-5B-Control/`, from which it loads the VAE; `caption_embed.pt` is written by its `scripts/precompute_caption.py`.
- ViDiHand: the ViDiHand results in the paper were obtained with an earlier version of ViDiHand, which differs from the [official release](https://github.com/NTUYWANG103/ViDiHand) in both code and weights. The ViDiHand configs and trained heads of this repository only work with the earlier version; its weights and inference code (`vidihand-codes.zip`, for `VIDIHAND_ROOT`) are in the [original models](#original-models) folder.

Data, weights and outputs are located through four more variables. The first three are used in `configs/` and `splits/`; `VIDIHAND_MANO_DIR` is read by the MANO code:

```
export DATA_ROOT=/path/to/datasets      # videos, camera files and (labeled data) GT MANO; splits/ paths are relative to it
export CKPT_ROOT=/path/to/checkpoints   # see below
export WORK_ROOT=/path/to/work          # preprocessed inputs and training outputs
export VIDIHAND_MANO_DIR=$CKPT_ROOT     # the folder holding mano/ (MANO_LEFT.pkl, MANO_RIGHT.pkl)
```

`$CKPT_ROOT` holds:

```
CKPT_ROOT
├── Wan2.2-Fun-A14B-Control        # the critic
├── mano                           # MANO_LEFT.pkl, MANO_RIGHT.pkl (https://mano.is.tue.mpg.de)
├── ace_ego_hand                   # released ACE-Ego-Hand: ace_ego_hand_k.pt, Wan2.2-Fun-5B-Control, caption_embed.pt, Wan2.2_VAE
├── mint                           # released MINT: model.safetensors
└── vidihand                       # ViDiHand (earlier version, see above): projector.pt, projector_config.yaml
```

Each training run uses one GPU and takes about one day on an H200; the peak memory is 84–96 GB depending on the hand model and setting.

### Datasets

The dataset folders in `$DATA_ROOT/datasets/` and `splits/` correspond to the datasets of the paper as follows:

| Folder | Name in the paper | Used for |
|---|---|---|
| [`egodemo_egostandard`](https://huggingface.co/datasets/LightwheelAI/EgoDemo) | EgoDemo-Std | unlabeled training, test |
| [`egodemo_egopro_standard`](https://huggingface.co/datasets/LightwheelAI/EgoDemo) | EgoDemo-Pro | unlabeled training, test |
| [`gen_humanego_1h`](https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo) | Gen-HumanEgo | test only |
| [`arctic`](https://arctic.is.tue.mpg.de/) | ARCTIC | labeled training (joint setting), test |
| [`h2o`](https://h2odataset.ethz.ch/) | H2O | labeled training (joint setting), test |
| [`hot3d`](https://facebookresearch.github.io/hot3d/) | HOT3D | labeled training (joint setting), test |
| [`oakink2`](https://github.com/oakink/OakInk2) | OakInk2 | labeled training (joint setting), test |

Each folder holds `mp4/rgb_480p/` (videos), `cameras_json/` (per-frame intrinsics), `mano/` (GT MANO) and `manifests/split.json`.

### Trained weights

The trained heads of the paper are available on [Google Drive](https://drive.google.com/drive/folders/1wzCx40YrUr_zKxomXXXv0bBWEFvVSgps). Each file is named after its config in `configs/` and contains only the head trained by CriticHand; the released model it belongs to (above) is still required. The ViDiHand heads need the earlier ViDiHand version (see [original models](#original-models)).

| Setting | ACE-Ego-Hand | MINT | ViDiHand |
|---|---|---|---|
| Label-free | [labelfree_ace.pt](https://drive.google.com/file/d/16ID4E4n8idUF73FAKk6gVhorvvX-i4o9/view) | [labelfree_mint.pt](https://drive.google.com/file/d/1Q7oJEc44dQTrw2lQ7E_ytHFO_UvpquUZ/view) | [labelfree_vidihand.pt](https://drive.google.com/file/d/1SNXopd-kyZsCEj-aB9Qjtbnlvs6QCwhN/view) |
| Joint, λ<sub>GT</sub> = 1 | [joint_ace.pt](https://drive.google.com/file/d/1n78wvTbfW6km3c08NSq3FKco4-ZLL6hI/view) | [joint_mint.pt](https://drive.google.com/file/d/1uu4KUSSDwswUuBCnac0IEw3OZlegcn12/view) | [joint_vidihand.pt](https://drive.google.com/file/d/1n7ZGsHQMX0cREXzRujaG30ThsZWczSTX/view) |
| Joint, λ<sub>GT</sub> = 0.3 | [joint_ace_gtw0.3.pt](https://drive.google.com/file/d/1GsRHOGuX6wrPvDsEQ2akJLgEZ45WIKPc/view) | – | – |
| Joint, λ<sub>GT</sub> = 0.1 | [joint_ace_gtw0.1.pt](https://drive.google.com/file/d/1WWBHUxSVR3cbuetNWqm_hjDBpTet2UAV/view) | – | – |

Pass a file to `predict.py` with `--ckpt`, together with the config of the same name.

### Original models

The unmodified ACE-Ego-Hand, MINT and ViDiHand weights that the paper starts from and compares with are in a separate [Google Drive folder](https://drive.google.com/drive/folders/1w8YCuJZmfWiQ2RiQyzC2F5q1ySGjhWFX), one subfolder per model with the layout of `$CKPT_ROOT`. The ACE-Ego-Hand and MINT files are identical to the official ones. Run them with `predict.py --ckpt released`. They belong to their authors; please follow their licenses.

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
- Output: `<out>/<dataset>/<video id>.npz` with `joints3d` (T, 2, 21, 3; camera-space meters; left, right; MANO's 16 joints + the 5 fingertip vertices of the predicted MANO) and `valid` (T, 2).

**3. Evaluate:**

```
python evaluate.py --data $DATA_ROOT/datasets/egodemo_egopro_standard --pred $WORK_ROOT/pred/labelfree_ace/egodemo_egopro_standard --out metrics.json
```

- `--data`: a dataset folder with `manifests/split.json`, `mano/` and `cameras_json/`.
- The metrics follow Suppl. E.4: F1, EPE2D\* (the 2D error\* of the paper), MPJPE\*, root depth, wrist-aligned MPJPE\*, PA-MPJPE\* and jitter. The script also prints FAcc (share of frames without a false or missed hand) and Wrist3D\* (camera-space wrist error), which the paper does not use.
- \* = missed hands are included. A missed hand is replaced by the MANO mean hand at 0.5 m on the ray through the image center, except in PA-MPJPE\*, where its error is the RMS radius of the GT joints about their centroid.

The trained head can also be used with the official inference code of each model: `tools/export_checkpoint.py` writes it into the released checkpoint format (ACE-Ego-Hand, MINT); ViDiHand loads `final.pt` directly (`--projector_checkpoint`).

## :train: Training

**1. Preprocess the training windows.** Every unlabeled training window (81 frames of a source video, `splits/`) needs SAM 3.1 hand masks and DA3 metric depth; labeled windows need neither:

```
python tools/prepare_sam_masks.py --json splits/train_egodemo_1h.json --out_dir $WORK_ROOT/sam --ckpt /path/to/sam3.1_multiplex.pt
python tools/prepare_da3_depth.py --json splits/train_egodemo_1h.json --out $WORK_ROOT/da3 --model /path/to/DA3NESTED-GIANT-LARGE-1.1
```

- `--json`: the window list.
- `--out_dir` / `--out`: the output folder (`scene_depth.sam_dir` / `scene_depth.da3_dir` in the configs).
- `--shard` / `--n_shards`: split the list over several processes.
- The SAM masks give the regions where the critic looks and recover the hands that the released model misses. The regions can also be taken from the predicted hands, with similar accuracy (Suppl. C.4); this code uses SAM for both.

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
  journal={arXiv preprint arXiv:2612.43640},
  year={2026}
}
```

### Contact

If you have any questions, please feel free to reach out at `zhexinliang@gmail.com`.
