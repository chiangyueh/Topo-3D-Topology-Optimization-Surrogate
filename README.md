# Topo — 3D Topology Optimization Surrogate

Exploring 3D U-Net-based surrogate modeling for topology optimization using low-resolution FEM and SIMP results to predict high-resolution optimized structures, aiming to reduce computational costs while maintaining mechanical performance.

## Installation

```
pip install -r requirements.txt
```

## Dataset

`data/dataset/`

- `X.npy`: inputs (N, 13, 40, 20, 20)
- `Y.npy`: labels (N, 40, 20, 20)
- `meta.json`: sample metadata

## Data Generation

```
python -m topo generate --ids 0-9999 --workers 4
```

## Training

```
python -m topo train --out runs/base
```

## Evaluation

```
python -m topo evaluate --model weights/topo.pt
```

## Active Learning

```
python -m topo select
python -m topo generate --ids data/hard_ids.txt --workers 4
python -m topo train --out runs/hard
```

## Experimental Results

Compliance is evaluated using FEM on 60 test samples, with high-resolution SIMP as the reference.

| Method | Time per Sample | Median Compliance Ratio ↓ | Within 10% ↑ | Over 2× Compliance ↓ |
|---|---:|---:|---:|---:|
| High-resolution SIMP | ~75 s | 1.000 | 100% | 0% |
| Low-resolution SIMP | ~5 s | 1.090 | 52% | 10% |
| Low-resolution SIMP + 3D U-Net | ~5 s | **1.017** | **93%** | **0%** |

Measured on a single CPU core, 3D U-Net inference takes less than one second. Compared with high-resolution SIMP, the surrogate approach achieves approximately 15× speedup with only a 1.7% increase in median compliance.


<p align="center">
  <img src="examples/comparison.png" width="800">
</p>