# GWTraceNet

Official PyTorch implementation of **From Extraction to Updating and Discovery: Improving DINOv2 for Automatic Great Wall Trace Segmentation from Satellite Imagery**.

## News

- **[2026-12]** Released the official **GWTraceNet** codebase.
- **[2026-09]** Released the three regional Great Wall trace segmentation datasets (**GS-GW**, **HB-GW**, and **BJ-GW**).

## Abstract

Surveyed Great Wall routes often connect surviving sections across stretches with no wall remains, while omitting remains beyond recorded corridors. Updating these routes and locating undocumented remains from satellite imagery are challenging, as wall traces often blend into the terrain or resemble other linear features. This study constructs three regional Great Wall trace segmentation datasets comprising 6,083 high-resolution satellite patches with pixel-level annotations, covering desert earthen walls in Gansu and mountain masonry walls in Hebei and Beijing.

To segment narrow, low-contrast wall traces, we propose **GWTraceNet**, an encoder–decoder network adapting pretrained **DINOv2-Small** with three specialized modules: Wavelet-Enhanced Global Aggregation (WEGA), Prior-Guided Complementary Fusion (PGCF) and Gated Context Refinement (GCR).

## Architecture

<p align="center">
  <img src="figures/framework.jpg" width="100%">
</p>
<p align="center">
  <em>Overall architecture of GWTraceNet (DINOv2-Small encoder with WEGA, PGCF, and GCR).</em>
</p>
## Datasets

The three regional datasets span 446 Great Wall sections (737.5 km in total) across arid desert earthen walls in western China and mountainous masonry walls in eastern China, cropped into `512×512` patches at ~0.23 m spatial resolution with section-level spatially disjoint train/test splits.

<p align="center">
  <img src="figures/study_area.jpg" width="100%">
</p>
<p align="center">
  <em>Study areas and representative high-resolution remote sensing imagery strips.</em>
</p>

| Dataset | Coverage (Cities) | Imagery Epoch | Label Geometry | Total Length | Train / Test Patches | Download |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GS-GW** | Jiuquan, Jiayuguan, Zhangye, Jinchang, Wuwei | 2019–2025 | LineString (2 m buffer) | 240.6 km | 1,411 / 557 | [Baidu Netdisk](https://pan.baidu.com/s/1dcAcc4HhpVvB9jLVcNXzng?pwd=x7sd) |
| **HB-GW** | Baoding, Tangshan, Qinhuangdao | 2017–2024 | LineString (4 m buffer) | 262.5 km | 1,624 / 696 | [Baidu Netdisk](https://pan.baidu.com/s/1LATZa13EZL5UM1iczhLdRA?pwd=76p9) |
| **BJ-GW** | Beijing | 2017–2024 | Polygon | 234.4 km | 1,256 / 539 | [Baidu Netdisk](https://pan.baidu.com/s/1tXz_RAtb7cwQvIEHCD56pQ?pwd=7cdh) |

> **Data Usage Notice**: All satellite imagery is used exclusively for non-commercial academic research and remains subject to the applicable terms of Google Earth and the original imagery providers.

### Directory Layout

Organize each regional dataset under `data/` using either standard folders or split text files (`train.txt` / `test.txt`):

```text
data/greatwall_<region>/
├── train/
│   ├── images/
│   │   └── <sample>.{png,tif,tiff,jpg,jpeg}
│   └── masks/
│       └── <sample>.{png,tif,tiff,jpg,jpeg}
└── test/
    ├── images/
    │   └── <sample>.{png,tif,tiff,jpg,jpeg}
    └── masks/
        └── <sample>.{png,tif,tiff,jpg,jpeg}
```

Select the region or override the dataset root via environment variables:

```bash
export GREAT_WALL_REGION=beijing              # beijing | hebei | gansu
export GREAT_WALL_DATA_ROOT=/path/to/dataset  # optional explicit override
```

## Usage

### 1. Environment Setup

Create a Python environment, install PyTorch matching your CUDA version, and install the remaining lightweight dependencies (no custom CUDA extensions required):

```bash
conda create -n gwtracenet python=3.11 -y
conda activate gwtracenet

pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Pretrained Backbone Weights

GWTraceNet uses the official **DINOv2 ViT-S/14** checkpoint. Download it to `model_weights/dinov2_small.pth`:

```bash
mkdir -p model_weights
wget https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth \
  -O model_weights/dinov2_small.pth
```

### 3. Training

```bash
GREAT_WALL_REGION=beijing python train.py -c config/greatwall/gwtracenet.py
```

### 4. Evaluation

Evaluate a trained checkpoint on a labeled test set and optionally save binary masks and TP/FP/FN error maps:

```bash
GREAT_WALL_REGION=beijing python test.py \
  -c config/greatwall/gwtracenet.py \
  --checkpoint model_weights/gwtracenet/beijing/gwtracenet/gwtracenet.ckpt \
  -o results/beijing \
  --save-error-maps
```

### 5. Inference

Run prediction on unlabeled satellite image patches:

```bash
python infer.py \
  -c config/greatwall/gwtracenet.py \
  --checkpoint model_weights/gwtracenet/beijing/gwtracenet/gwtracenet.ckpt \
  --input /path/to/unlabeled_images \
  -o results/unlabeled_preds
```

## Project Structure

```text
GWTraceNet/
├── config/greatwall/
│   ├── _base.py                 # Unified training/evaluation config factory
│   └── gwtracenet.py            # Default GWTraceNet config
├── gwtracenet/
│   ├── datasets/                # GreatWallDataset and augmentations
│   ├── losses/                  # Joint main + global + prior loss
│   ├── models/
│   │   ├── gwtracenet.py        # GWTraceNet encoder-decoder and backbone adapters
│   │   ├── dinov2.py            # DINOv2 ViT backbone
│   │   ├── dinov2_layers/       # DINOv2 building blocks
│   │   ├── sam3_backbone.py     # Optional SAM 3 ViTDet trunk for backbone ablation
│   │   └── modules/             # WEGA, PGCF, GCR, and Haar wavelet ops
│   └── utils/                   # Config loader and segmentation evaluator
├── figures/                     # Architecture and study area figures
├── train.py                     # Training entry point
├── test.py                      # Labeled test evaluation entry point
├── infer.py                     # Unlabeled inference entry point
└── requirements.txt
```



## Acknowledgements

This repository builds upon ideas and components from [DINOv2](https://github.com/facebookresearch/dinov2), and [MambaOut](https://github.com/yuweihao/MambaOut). We thank the authors for their open-source contributions.

## License

This project is released under the GNU General Public License v3.0. See [LICENSE](LICENSE) for details.
