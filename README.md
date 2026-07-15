# SpineHybridV5 — 156³ Resolution Training

Hybrid 3DINO ViT-L (partially fine-tuned) + ResNet18 encoder, U-Net-style
decoder with skip connections, at 156³ resolution.

## Setup

```bash
git clone <this-repo-url>
cd SpineHybridV5
pip install -r requirements.txt
```

3DINO isn't pip-installable — clone/copy it separately and point
`--dino_repo` at it. Weights (`3dino_vit_weights.pth`) also aren't in this
repo (too large for git) — transfer separately and point `--dino_weights`
at wherever you put it.

## Data layout expected

```
data_dir/
  images/          # <case_name>.npy volumes
  labels/          # <case_name>.npy label maps
  combined_train.txt
  combined_val.txt
```

## Run training

```bash
python train_v5_156.py \
  --data_dir /path/to/preprocessed_256 \
  --results_dir /path/to/results/spinehybrid_v5_156 \
  --dino_weights /path/to/3dino_vit_weights.pth \
  --dino_repo /path/to/3DINO
```

Everything else has a sensible default — run `python train_v5_156.py --help`
for the full list (image size, epochs, learning rate, batch size, gradient
accumulation, etc.).

### VRAM note

Default `--batch_size 1` with `--accum_steps 8` gives an effective batch
size of 8 with minimal VRAM cost. Raising `--batch_size` directly increases
peak memory per step (multiple full volumes held simultaneously) — check
free VRAM with `nvidia-smi` before raising it, and watch the `GPU: X.XGB
free` line printed after each epoch. Prefer raising `--accum_steps` instead
unless you specifically need real multi-sample batches (e.g. for BatchNorm
statistics — this model uses BatchNorm3d, not GroupNorm, so it's more
sensitive to small batch sizes than architectures using GroupNorm).

### Resuming

Auto-resumes from `<results_dir>/latest_checkpoint.pth` if one exists —
just re-run the same command.

## Known limitations

- Uses `BatchNorm3d` throughout — batch_size=1 gives unstable running
  statistics. Consider GroupNorm if training remains unstable at small
  batch sizes.
- No test-time augmentation or post-processing in this script (compare to
  the SpineHybridV9 repo, which includes 7-fold TTA and largest-component
  cleanup).
