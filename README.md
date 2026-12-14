# VAEFormer: Real-Time Volumetric Mapping via Orthogonal kV Projections for Image-guided Adaptive Treatment

Jiabing Xiang, Yuhang Yang, Nan Li, Jiashu Dong, Yanxin Wang, Fugen Zhou, Baolei Li, Baohua Sun, and Wei Zhao

Jiabing Xiang and Yuhang Yang contributed equally.

## Project Overview

VAEFormer reconstructs a 3D CT volume from two orthogonal kV X-ray projections. **LRIG-Net** uses a projection-conditioned, dual-latent variational autoencoder to generate a coarse CT with separate bone and soft-tissue components. **SR-Net** fuses the coarse reconstruction with projection features and refines it using a transformer and tissue-specific residual heads. The paired-view geometry is used to backproject detector features into the volume.

<p align="center">
  <img src="figs/Fig1.png" alt="Architecture of VAEFormer, including LRIG-Net and SR-Net.">
</p>
<p align="center">
  <em>Figure 1. VAEFormer architecture and its low-resolution and super-resolution stages.</em>
</p>

## Data Preparation

The thoracic experiments use CTs from [LIDC-IDRI at The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/) and simulated digitally reconstructed radiographs (DRRs). The knee experiments use paired **REAL** clinical biplane projections and CBCT volumes, identified as **BONE** in the training code.

### Directory layout

Set `--data-root` to the dataset root containing `CT/` and `proj/`. The loader reads `train.txt` from that root by default. Use `--split-root` to specify a separate directory containing `train.txt`.

```text
LIDC-IDRI/
├── train.txt
├── CT/
│   ├── input/       # 64 x 64 x 64 CT
│   └── target/      # 128 x 128 x 128 CT
└── proj/
    ├── input/       # 2 x 64 x 64 projections
    └── target/      # 2 x 128 x 128 projections

Knee/
├── train.txt
├── CT/
│   ├── input/       # 64 x 64 x 64 CT
│   └── target/      # 128 x 128 x 128 CT
└── proj/
    ├── input/       # 2 x 64 x 64 projections
    └── target/      # 2 x 128 x 128 projections
```

### Array format

- Save the four arrays for each case with the same `.npy` filename. List one exact filename per line in `train.txt`, including the `.npy` extension, and omit blank lines.
- Save CT arrays as float32 in `[z, y, x]` order. Clip to the dataset's HU interval and scale the CT values to [0, 1]. Use [−1024, 2000] HU for LIDC and [−1000, 2000] HU for BONE.
- Save projections as float32 in `[view, height, width]` order. LIDC uses AP then LR and stores the noisy line integrals directly. BONE uses FRT/AP then LAT/LR and stores the preprocessed detector values after applying `projection / 3000` once. Both resolutions should follow the corresponding dataset geometry in `configs/`.

Legacy directory layouts are supported. For legacy BONE data, the default split file is `apast/train.txt`.

## Requirements

Use Python 3.11. Install a PyTorch build compatible with your hardware using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). From the repository root, install the dependencies in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

The local validation environment used PyTorch 2.12.1 with CUDA 12.6 and MONAI 1.6.0.

## Training

Run the commands from the source directory that contains `train.py`.

```bash
python train.py --dataset LIDC --data-root /path/to/LIDC-IDRI
python train.py --dataset BONE --data-root /path/to/Knee
```

| Phase | Trainable modules | Epochs | Batch size | Initial learning rate |
| --- | --- | ---: | ---: | ---: |
| LRIG warm-up | LRIG-Net | 100 | 4 | 5e-4 |
| Joint training | LRIG-Net and SR-Net | 200 | 1 | 1e-4 |

The trainer writes each run's configuration, TensorBoard logs, and checkpoints to `results/<dataset>/<timestamp>/` by default. Set `--output` to choose a different output root.

## Contact

For questions about the method or implementation, contact Jiabing Xiang at [xiangjb@buaa.edu.cn](mailto:xiangjb@buaa.edu.cn), Yuhang Yang at [docyyh2025@buaa.edu.cn](mailto:docyyh2025@buaa.edu.cn) or Wei Zhao at [zhaow20@buaa.edu.cn](mailto:zhaow20@buaa.edu.cn).

