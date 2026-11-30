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

