<div align="center">

# ReassembleNet: Learnable Keypoints and Diffusion for 2D Fresco Reconstruction

<p align="center">
  <a href="https://iccv.thecvf.com/Conferences/2025">
    <img src="./docs/ICCV-2025-Logo-Color.png" alt="ICCV 2025" height="58"/>
  </a>
</p>

**[Adeela Islam](https://scholar.google.com/citations?user=0br9IikAAAAJ&hl=en)<sup>1,2</sup> &ensp;·&ensp; [Stefano Fiorini](https://scholar.google.com/citations?user=2O-BN9YAAAAJ&hl=it)<sup>1</sup> &ensp;·&ensp; [Stuart James](https://scholar.google.com/citations?hl=en&user=VbRT0CwAAAAJ&view_op=list_works&sortby=pubdate)<sup>3</sup> &ensp;·&ensp; [Pietro Morerio](https://scholar.google.com/citations?user=lPV9rbkAAAAJ&hl=en)<sup>1</sup> &ensp;·&ensp; [Alessio Del Bue](https://scholar.google.com/citations?user=LUzvbGIAAAAJ&hl=en&oi=ao)<sup>1</sup>**

<sup>1</sup>Fondazione Istituto Italiano di Tecnologia (IIT) &emsp; <sup>2</sup>University of Genova &emsp; <sup>3</sup>Durham University

<br/>

<p align="center">
  <a href="https://adeeislam.github.io/reassemblenet.github.io/"><img src="./docs/badges/project_page.svg" alt="Project Page" height="34"/></a>&nbsp;
  <a href="https://arxiv.org/abs/2505.21117"><img src="./docs/badges/arxiv.svg" alt="arXiv 2505.21117" height="34"/></a>&nbsp;
  <a href="https://arxiv.org/pdf/2505.21117"><img src="./docs/badges/paper_pdf.svg" alt="Paper PDF" height="34"/></a>&nbsp;
  <a href="https://huggingface.co/adeeislam/ReassembleNet"><img src="./docs/badges/hf_models.svg" alt="HF Checkpoints" height="34"/></a>
  <br/>
  <a href="https://huggingface.co/datasets/adeeislam/ReassembleNet-data/tree/main/repair_processed"><img src="./docs/badges/hf_data.svg" alt="HF Processed Data" height="34"/></a>&nbsp;
  <a href="https://huggingface.co/datasets/adeeislam/ReassembleNet-data/tree/main/semi_synthetic"><img src="./docs/badges/semi_synthetic.svg" alt="Semi-Synthetic Data" height="34"/></a>&nbsp;
  <a href="https://repairproject.github.io/RePAIR_dataset/"><img src="./docs/badges/repair_dataset.svg" alt="RePAIR Dataset" height="34"/></a>
</p>

</div>

---

<p align="center">
  <img src="./docs/method.png" alt="ReassembleNet Method Overview" width="96%"/>
</p>

## Overview

Reassembling fractured artifacts is a challenging problem across archaeology, heritage preservation, and spatial reasoning, requiring accurate placement and orientation of irregular, eroded fragments. **ReassembleNet** addresses scalability, multimodality, and real-world complexity through a two-stage framework:

1. **Learnable Keypoint Selection:** Represents each fragment as a boundary graph and learns to select its most informative contour keypoints via Graph Neural Network pooling, lowering computational complexity while preserving fracture geometry.
2. **Multimodal Diffusion Pose Estimation:** Integrates geometric and visual texture features within a conditional diffusion model to iteratively recover the 2D position and orientation of every fragment.

---

## Repository Structure

```text
ReassembleNet/
├── docs/
├── reassemblenet/
├── scripts/
│   ├── process_data.py
│   └── train.py
├── requirements.txt
├── setup.py
└── README.md
```

---

## Environment Setup

Create a Python virtual environment (`Python 3.10+`) and install the dependencies:

```bash
git clone https://github.com/adeeislam/ReassembleNet.git
cd ReassembleNet

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## 📥 Pretrained Model & Data

| Resource | Filename | Download |
| :--- | :--- | :--- |
| Pretrained RePAIR model | `last.pt` | [🤗 Hugging Face](https://huggingface.co/adeeislam/ReassembleNet/resolve/main/ReassembleNet_ckpts/Exp_RePAIR/last.pt) |
| Pretrained keypoint selector | `model_kp.pth` | [🤗 Hugging Face](https://huggingface.co/adeeislam/ReassembleNet/resolve/main/model_kp.pth) |
| ResNet-18 feature extractor | `feature_extractor.pt` | [🤗 Hugging Face](https://huggingface.co/adeeislam/ReassembleNet/resolve/main/feature_extractor.pt) |
| Preprocessed RePAIR dataset | `repair_processed/` | [🤗 Hugging Face](https://huggingface.co/datasets/adeeislam/ReassembleNet-data/tree/main/repair_processed) |
| Semi-synthetic dataset | `fragments.zip` | [🤗 Hugging Face](https://huggingface.co/datasets/adeeislam/ReassembleNet-data/resolve/main/semi_synthetic/fragments.zip) |
| Raw RePAIR 2D dataset | `RePAIR` | [🌐 Website](https://repairproject.github.io/RePAIR_dataset/) · [Zenodo](https://zenodo.org/records/13993088) |

---

## 🚀 Quick Start

Evaluate the pretrained ReassembleNet checkpoint directly on the preprocessed RePAIR dataset—no data preprocessing required:

#### 1. Download the checkpoints and preprocessed dataset

```bash
mkdir -p ReassembleNet_ckpts/Exp_RePAIR

wget -O ReassembleNet_ckpts/Exp_RePAIR/last.pt \
    https://huggingface.co/adeeislam/ReassembleNet/resolve/main/ReassembleNet_ckpts/Exp_RePAIR/last.pt

wget -O model_kp.pth \
    https://huggingface.co/adeeislam/ReassembleNet/resolve/main/model_kp.pth

huggingface-cli download adeeislam/ReassembleNet-data \
    --repo-type dataset --include "repair_processed/*" --local-dir .
```

#### 2. Run evaluation

```bash
PYTHONPATH=. python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py \
    --mode 'test' \
    --kp_path 'model_kp.pth' \
    --resume_checkpoint 'ReassembleNet_ckpts/Exp_RePAIR/last.pt' \
    --batch_size 4 \
    --diffusion_steps 600 \
    --exp_name 'Exp_RePAIR' \
    --dataset 'repair' \
    --dataset_path 'repair_processed' \
    --loader_num_workers 0 \
    --use_geometry_global_local_texture True \
    --use_learnable_kp_selection True
```

### Evaluation Metrics
- **$\mathcal{Q}_{\text{pos}}$ (`qpos`, $\uparrow$):** Area-weighted overlap ratio between predicted and ground-truth fragment polygons.
- **Rotation RMSE (`rot rmse`, $\downarrow$):** Root Mean Square Error of predicted fragment orientations in degrees ($^\circ$).
- **Translation RMSE (`trans rmse`, $\downarrow$):** Normalized Root Mean Square Error of predicted fragment translations ($\%$).

---

## Data Processing

If starting from the raw RePAIR dataset instead of `repair_processed`, download `feature_extractor.pt` and run [process_data.py](./scripts/process_data.py):

```bash
wget -O feature_extractor.pt \
    https://huggingface.co/adeeislam/ReassembleNet/resolve/main/feature_extractor.pt

PYTHONPATH=. python scripts/process_data.py \
    --root path/to/RePAIR \
    --output repair_processed \
    --weights feature_extractor.pt \
    --views 4 \
    --points 100 \
    --split both
```

*(Optional) Download the semi-synthetic dataset:*

```bash
mkdir -p semi_synthetic

wget -O semi_synthetic/fragments.zip \
    https://huggingface.co/datasets/adeeislam/ReassembleNet-data/resolve/main/semi_synthetic/fragments.zip
```

---

## Training

To train ReassembleNet:

```bash
PYTHONPATH=. python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py \
    --mode 'train' \
    --kp_path 'model_kp.pth' \
    --epochs 1000 \
    --batch_size 8 \
    --diffusion_steps 600 \
    --exp_name 'Exp_RePAIR_train' \
    --dataset 'repair' \
    --dataset_path 'repair_processed' \
    --transfer_learning False \
    --loader_num_workers 4 \
    --use_geometry_global_local_texture True \
    --use_learnable_kp_selection True
```

Checkpoints are saved to `ReassembleNet_ckpts/<exp_name>/last.pt`.

---

## Citation

If you find **ReassembleNet** useful in your research, please consider citing our ICCV 2025 paper:

```bibtex
@inproceedings{islam2025reassemblenet,
  title={Reassemblenet: Learnable keypoints and diffusion for 2d fresco reconstruction},
  author={Islam, Adeela and Fiorini, Stefano and James, Stuart and Morerio, Pietro and Del Bue, Alessio},
  booktitle={2025 IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={9048--9057},
  year={2025},
  organization={IEEE}
}
```
## 🙏 Acknowledgements

We gratefully acknowledge the [RePAIR Project](https://www.repairproject.eu/) (Reconstructing the Past: Artificial Intelligence and Robotics meet Cultural Heritage), the [dataset](https://repairproject.github.io/RePAIR_dataset/) authors, and the open-source community for their valuable contributions.

---

<div align="center">

**If you find our work useful, please consider giving this repository a ⭐!**


</div>