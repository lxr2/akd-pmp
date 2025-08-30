# Advancing Multiple Instance Learning with Continual Learning for Whole Slide Imaging

[![arXiv](https://img.shields.io/badge/arXiv-2505.10649-b31b1b.svg)](https://arxiv.org/abs/2505.10649)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)

## ⚠️ Disclaimer

**Experimental code** for reproducing results from our paper "Advancing Multiple Instance Learning with Continual Learning for Whole Slide Imaging" (CVPR). The code is provided as-is and not be optimized. It is intended primarily for academic research and paper replication purposes.

## Setup

Install dependencies similar to [CLAM](https://github.com/mahmoodlab/CLAM) plus [Lightning Fabric](https://lightning.ai/docs/fabric/stable/):
```bash
conda create -n cmil python=3.8
conda activate cmil
# Follow CLAM installation, then:
pip install lightning
```

## Data Preparation

- **Skin Cancer**: Download from [MICIL](https://github.com/cvblab/MICIL), update `data_root` in `configs/csc_*.yaml`
- **Camelyon-TCGA**: Follow [CLAM](https://github.com/mahmoodlab/CLAM) preparation, update `data_root` in `configs/c16_*.yaml`
- You need to read the source code and place the extracted WSI features and data splits in the appropriate locations

## Training

### Skin Cancer
```bash
# TransMIL
python main_cl.py --preset configs/csc_transmil_cl.yaml --cl_method prev --buffer_size 42 --exp_name csc_transmil_cl_buf42_attn_logit

# CLAM
python main_cl.py --preset configs/csc_clam_cl.yaml --cl_method prev --buffer_size 42 --exp_name csc_clam_cl_buf42_attn_logit
```

### Camelyon-TCGA
```bash
# TransMIL
python main_cl.py --preset configs/c16_lung_rcc_transmil_cl.yaml --cl_method prev --buffer_size 300 --buffer_slide_size 0.1 --distill_method maxrand --exp_name c16_lung_rcc_transmil_cl_pbbuf300_010_attn_logits_maxrand

# CLAM
python main_cl.py --preset configs/c16_lung_rcc_clam_cl.yaml --cl_method prev --buffer_size 300 --buffer_slide_size 0.1 --distill_method maxrand --exp_name c16_lung_rcc_clam_cl_pbbuf300_010_attn_logits_maxrand
```

Results saved in `logs/<exp_name>/`

## Citation

```bibtex
@inproceedings{li2025advancing,
  title={Advancing Multiple Instance Learning with Continual Learning for Whole Slide Imaging},
  author={Li, Xianrui and Cui, Yufei and Li, Jun and Chan, Antoni B},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={20800--20809},
  year={2025}
}
```
