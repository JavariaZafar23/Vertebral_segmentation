"""
train_v5_156.py — SpineHybridV5, 156³ resolution training.

No hardcoded local paths — every path is a CLI flag, so this runs
unmodified on any machine. Run `python train_v5_156.py --help` for options.

Includes fixes from the earlier debugging session:
1. Label interpolation dtype ordering (float before F.interpolate, cast
   back to long after).
2. Image tensor shape bug: __getitem__ previously double-squeezed the
   image tensor, dropping both batch AND channel dims. Fixed to keep the
   channel dimension so DataLoader collates a proper 5D (B,C,D,H,W) batch.
"""

import os
import sys
import gc
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import psutil
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# CLI ARGS
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="SpineHybridV5 — 156-resolution 3D vertebra segmentation")
    p.add_argument('--data_dir', type=str, required=True,
                    help="Path to preprocessed dataset dir (images/, labels/, combined_train.txt, combined_val.txt)")
    p.add_argument('--results_dir', type=str, required=True,
                    help="Where checkpoints get written")
    p.add_argument('--dino_weights', type=str, required=True,
                    help="Path to 3DINO ViT-L checkpoint (.pth)")
    p.add_argument('--dino_repo', type=str, required=True,
                    help="Path to the 3DINO repo root (added to sys.path so dinov2 can be imported)")

    p.add_argument('--image_size', type=int, default=156)
    p.add_argument('--num_epochs', type=int, default=1000)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--num_classes', type=int, default=26)
    p.add_argument('--accum_steps', type=int, default=8)
    p.add_argument('--batch_size', type=int, default=1,
                    help="Real per-step batch size. Raising this increases peak VRAM directly — "
                         "prefer raising --accum_steps instead unless you specifically need real "
                         "multi-sample batches (e.g. for BatchNorm statistics).")
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--target_dice', type=float, default=0.95)
    p.add_argument('--seed', type=int, default=42)

    return p.parse_args()


args = parse_args()
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# ============================================================
# ENVIRONMENT SETUP
# ============================================================
os.environ["XFORMERS_DISABLED"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:64"

sys.path.insert(0, args.dino_repo)
from dinov2.models.vision_transformer import vit_large_3d
from monai.networks.nets import resnet18

# ============================================================
# CONFIG (from CLI args)
# ============================================================
PREPROCESSED_DIR = args.data_dir
RESULTS_DIR      = args.results_dir
DINO_WEIGHTS     = args.dino_weights
IMAGE_SIZE       = args.image_size
NUM_EPOCHS       = args.num_epochs
LR               = args.lr
NUM_CLASSES      = args.num_classes
ACCUM_STEPS      = args.accum_steps
BATCH_SIZE       = args.batch_size
NUM_WORKERS      = args.num_workers
TARGET_DICE      = args.target_dice

os.makedirs(RESULTS_DIR, exist_ok=True)
BEST   = f'{RESULTS_DIR}/best_model.pth'
LATEST = f'{RESULTS_DIR}/latest_checkpoint.pth'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"{'='*60}")
print(f"SpineHybridV5 — {IMAGE_SIZE} Resolution Training")
print(f"{'='*60}")
print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
if torch.cuda.is_available():
    print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"Image Size: {IMAGE_SIZE}³")
print(f"Batch Size: {BATCH_SIZE} | Gradient Accumulation: {ACCUM_STEPS} (effective batch = {BATCH_SIZE * ACCUM_STEPS})")
print(f"{'='*60}\n", flush=True)


# ============================================================
# MEMORY MONITORING
# ============================================================
def print_memory_stats():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        free = torch.cuda.mem_get_info()[0] / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU Memory: {allocated:.2f}GB allocated, {free:.2f}GB free / {total:.1f}GB total")
        return allocated, free, total
    return 0, 0, 0


# ============================================================
# DATASET
# ============================================================
class SpineNpyDataset(Dataset):
    def __init__(self, cases, augment=False):
        self.cases = cases
        self.augment = augment
        self.img_dir = f'{PREPROCESSED_DIR}/images'
        self.lbl_dir = f'{PREPROCESSED_DIR}/labels'

        self.valid_cases = []
        for case in cases:
            img_path = f'{self.img_dir}/{case}.npy'
            lbl_path = f'{self.lbl_dir}/{case}.npy'
            if os.path.exists(img_path) and os.path.exists(lbl_path):
                self.valid_cases.append(case)

        print(f"  Valid cases: {len(self.valid_cases)}/{len(cases)}")

    def __len__(self):
        return len(self.valid_cases)

    def __getitem__(self, idx):
        name = self.valid_cases[idx]

        img = np.load(f'{self.img_dir}/{name}.npy').astype(np.float32)
        lbl = np.load(f'{self.lbl_dir}/{name}.npy').astype(np.int64)

        img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
        lbl_t = torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0).float()

        if img.shape[0] != IMAGE_SIZE:
            img_t = F.interpolate(img_t, size=(IMAGE_SIZE,)*3, mode='trilinear', align_corners=False)
            lbl_t = F.interpolate(lbl_t, size=(IMAGE_SIZE,)*3, mode='nearest')

        lbl_t = lbl_t.squeeze(0).squeeze(0).long().contiguous()
        img_t = img_t.squeeze(0).contiguous()  # (1, D, H, W) — channel kept

        if self.augment:
            img_t, lbl_t = self._augment(img_t, lbl_t)

        return img_t, lbl_t, name

    def _augment(self, img, lbl):
        for axis in [1, 2, 3]:
            if random.random() > 0.5:
                img = torch.flip(img, [axis])
                lbl = torch.flip(lbl, [axis - 1])

        if random.random() > 0.85:
            k = random.randint(1, 3)
            img = torch.rot90(img, k, [1, 2])
            lbl = torch.rot90(lbl, k, [0, 1])

        if random.random() > 0.7:
            noise = torch.randn_like(img) * 0.01
            img = torch.clamp(img + noise, 0.0, 1.0)

        if random.random() > 0.6:
            scale = 1.0 + (random.random() - 0.5) * 0.2
            img = torch.clamp(img * scale, 0.0, 1.0)

        return img, lbl


# ============================================================
# LOAD CASES
# ============================================================
def load_cases(filepath):
    try:
        with open(filepath) as f:
            cases = [l.strip() for l in f if l.strip()]
            print(f"  Loaded {len(cases)} cases from {os.path.basename(filepath)}")
            return cases
    except Exception as e:
        print(f"  Error loading {filepath}: {e}")
        return []


print("Loading cases...")
train_cases = load_cases(f'{PREPROCESSED_DIR}/combined_train.txt')
val_cases = load_cases(f'{PREPROCESSED_DIR}/combined_val.txt')

if not train_cases:
    train_cases = load_cases(f'{PREPROCESSED_DIR}/train.txt')
if not val_cases:
    val_cases = load_cases(f'{PREPROCESSED_DIR}/val.txt')

print(f"Total train: {len(train_cases)} | val: {len(val_cases)}", flush=True)

if len(train_cases) == 0:
    print("ERROR: No training cases found!")
    sys.exit(1)

# ============================================================
# DATALOADERS
# ============================================================
print("\nCreating datasets...")
train_ds = SpineNpyDataset(train_cases, augment=True)
val_ds = SpineNpyDataset(val_cases, augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=False)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=False)

print(f"Train loader: {len(train_loader)} batches | Val loader: {len(val_loader)} batches\n", flush=True)

print("Testing data loader...")
try:
    sample_img, sample_lbl, sample_name = next(iter(train_loader))
    print(f"  Sample shape: {sample_img.shape}")
    print(f"  Label shape: {sample_lbl.shape}")
    print(f"  Unique labels: {sample_lbl.unique().tolist()[:10]}")
    print(f"  Image range: [{sample_img.min():.3f}, {sample_img.max():.3f}]")
    assert sample_img.dim() == 5, f"Expected 5D image tensor, got {sample_img.dim()}D shape={sample_img.shape}"
    print("  ✓ Data loader working!\n")
    del sample_img, sample_lbl
    torch.cuda.empty_cache()
except Exception as e:
    print(f"  ✗ Error testing data loader: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================
# LOSS FUNCTIONS
# ============================================================
def generalized_dice_loss(output, target, eps=1e-5):
    output_soft = F.softmax(output, dim=1)
    B, C = output_soft.shape[:2]
    pred_flat = output_soft.view(B, C, -1)
    target_flat = torch.zeros_like(pred_flat)
    for c in range(C):
        target_flat[:, c, :] = (target.view(B, -1) == c).float()
    w = 1.0 / (target_flat.sum(-1) ** 2 + eps)
    intersect = (pred_flat * target_flat).sum(-1)
    denom = (pred_flat + target_flat).sum(-1)
    gdl = 1 - 2 * ((w * intersect).sum(-1) / ((w * denom).sum(-1) + eps))
    return gdl.mean()


def combined_loss(output, target):
    ce = F.cross_entropy(output, target.long(), reduction='mean')
    gdl = generalized_dice_loss(output, target)
    return 0.4 * ce + 0.6 * gdl


# ============================================================
# MODEL
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch=None):
        super().__init__()
        actual_in_ch = in_ch + skip_ch if skip_ch is not None else in_ch
        self.conv = ConvBlock(actual_in_ch, out_ch)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)
        if skip is not None:
            if skip.shape[2:] != x.shape[2:]:
                skip = F.adaptive_avg_pool3d(skip, x.shape[2:])
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DeepDecoder(nn.Module):
    def __init__(self, target_size=156):
        super().__init__()
        self.up1 = UpBlock(64, 64, skip_ch=128)
        self.up2 = UpBlock(64, 48, skip_ch=64)
        self.up3 = UpBlock(48, 32)
        self.up4 = UpBlock(32, 16)
        self.target_size = target_size

    def forward(self, fused, skip1, skip2):
        x = self.up1(fused, skip2)
        x = self.up2(x, skip1)
        x = self.up3(x)
        x = self.up4(x)
        x = F.interpolate(x, size=(self.target_size,)*3, mode='trilinear', align_corners=False)
        return x


class SpineHybridV5(nn.Module):
    def __init__(self, encoder, num_classes=26, feat_dim=1024, target_size=156):
        super().__init__()
        self.encoder = encoder

        resnet = resnet18(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=2)
        self.resnet_stem = nn.Sequential(
            resnet.conv1, resnet.bn1, nn.ReLU(inplace=True), resnet.maxpool
        )
        self.resnet_layer1 = resnet.layer1
        self.resnet_layer2 = resnet.layer2

        self.dino_proj = nn.Sequential(
            nn.Conv3d(feat_dim, 128, 1, bias=False),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.Conv3d(128, 64, 1, bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(4)
        )

        self.resnet_proj = nn.Sequential(
            nn.Conv3d(128, 64, 1, bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(4)
        )

        self.fusion = nn.Sequential(
            nn.Conv3d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True)
        )

        self.decoder = DeepDecoder(target_size=target_size)
        self.seg_head = nn.Conv3d(16, num_classes, 1)

    def get_3dino_features(self, x):
        assert x.dim() == 5, (
            f"get_3dino_features expected a 5D (N,C,D,H,W) tensor, got "
            f"{x.dim()}D with shape {tuple(x.shape)}."
        )
        with torch.no_grad():
            x_r = F.interpolate(x.float(), size=(112, 112, 112), mode='trilinear', align_corners=False)
            feats = self.encoder.get_intermediate_layers(
                x_r.float(), n=4, reshape=True, return_class_token=False, norm=True)
            return feats[-1].float()

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.float()

        dino = self.dino_proj(self.get_3dino_features(x))

        r = self.resnet_stem(x)
        skip1 = self.resnet_layer1(r)
        skip2 = self.resnet_layer2(skip1)

        r_proj = self.resnet_proj(skip2)
        fused = self.fusion(torch.cat([dino, r_proj], dim=1))
        decoded = self.decoder(fused, skip1, skip2)

        return self.seg_head(decoded)


# ============================================================
# BUILD MODEL
# ============================================================
print("Loading 3DINO encoder...")
ckpt_dino = torch.load(DINO_WEIGHTS, map_location='cpu', weights_only=False)
raw_sd = ckpt_dino.get('teacher', ckpt_dino)
sd = {k.replace('backbone.', ''): v for k, v in raw_sd.items()}
encoder = vit_large_3d(patch_size=16, img_size=112, block_chunks=1)
encoder.load_state_dict(sd, strict=False)
encoder = encoder.float().to(device).eval()

for p in encoder.parameters():
    p.requires_grad = False
for block in encoder.blocks[-2:]:
    for p in block.parameters():
        p.requires_grad = True

print_memory_stats()
print()

print("Building model...")
model = SpineHybridV5(encoder, num_classes=NUM_CLASSES, target_size=IMAGE_SIZE).to(device)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable:,}")

print("\nTesting forward pass...")
try:
    with torch.no_grad():
        dummy = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE, IMAGE_SIZE).to(device)
        out = model(dummy)
        print(f"  OK: {dummy.shape} -> {out.shape}")
        del dummy, out
        torch.cuda.empty_cache()
        print_memory_stats()
except RuntimeError as e:
    print(f"  ✗ Error: {e}")
    print("\nTrying with 128³ input...")
    try:
        with torch.no_grad():
            dummy = torch.randn(1, 1, 128, 128, 128).to(device)
            out = model(dummy)
            print(f"  OK: {dummy.shape} -> {out.shape}")
            del dummy, out
            torch.cuda.empty_cache()
            print_memory_stats()
    except Exception as e2:
        print(f"  ✗ Still failing: {e2}")
        sys.exit(1)

print("\n" + "="*60, flush=True)

# ============================================================
# OPTIMIZER & SCHEDULER
# ============================================================
dino_params = [p for p in encoder.parameters() if p.requires_grad]
other_params = [p for p in model.parameters() if p.requires_grad and
                not any(p is dp for dp in dino_params)]

optimizer = torch.optim.AdamW([
    {'params': dino_params, 'lr': LR * 0.1},
    {'params': other_params, 'lr': LR},
], weight_decay=1e-4, betas=(0.9, 0.999))

scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=1, eta_min=1e-7)
scaler = torch.cuda.amp.GradScaler()
best_val_dice = -1.0
start_epoch = 0

if os.path.exists(LATEST):
    try:
        ckpt_data = torch.load(LATEST, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_data['model'], strict=False)
        optimizer.load_state_dict(ckpt_data['optimizer'])
        scaler.load_state_dict(ckpt_data['scaler'])
        start_epoch = ckpt_data['epoch'] + 1
        best_val_dice = ckpt_data.get('best_val_dice', -1.0)
        print(f"Resumed from epoch {start_epoch} | Best dice: {best_val_dice:.4f}")
    except Exception as e:
        print(f"Starting fresh (could not load checkpoint: {e})")

print(f"\nOptimizer: lr={LR} | WD=1e-4")
print(f"Dataset: {len(train_cases)} train | {len(val_cases)} val")
print(f"Epochs: {start_epoch} -> {NUM_EPOCHS}")
print_memory_stats()
print()


# ============================================================
# TRAINING FUNCTIONS
# ============================================================
def train_one_epoch(epoch):
    model.train()
    epoch_loss = 0.0
    epoch_dice = []
    skipped = 0
    processed = 0
    accum_counter = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:03d} [Train]",
                unit="batch", leave=False)

    optimizer.zero_grad(set_to_none=True)

    for i, (x, y, name) in enumerate(pbar):
        try:
            if i % 5 == 0:
                torch.cuda.empty_cache()

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if torch.isnan(x).any() or torch.isinf(x).any():
                skipped += 1
                continue

            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = combined_loss(logits, y)
                loss = loss / ACCUM_STEPS

            scaler.scale(loss).backward()
            accum_counter += 1

            if accum_counter >= ACCUM_STEPS:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0

            epoch_loss += loss.item() * ACCUM_STEPS
            processed += 1

            if i % 5 == 0 and processed > 0:
                with torch.no_grad():
                    pred = logits.detach().argmax(dim=1).cpu()
                    y_cpu = y.cpu()
                    for c in range(1, NUM_CLASSES):
                        pc = (pred == c).float()
                        tc = (y_cpu == c).float()
                        if tc.sum() > 0:
                            dice = (2 * (pc * tc).sum() + 1e-8) / (pc.sum() + tc.sum() + 1e-8)
                            epoch_dice.append(dice.item())
                    del pred, y_cpu

            avg_dice = np.mean(epoch_dice) if epoch_dice else 0.0
            pbar.set_postfix({
                'loss': f'{epoch_loss/processed:.4f}',
                'dice': f'{avg_dice:.4f}'
            })

            del logits, x, y, loss

        except RuntimeError as e:
            if "out of memory" in str(e):
                pbar.write(f"  ⚠️ OOM at {name[0]}, skipping...")
                torch.cuda.empty_cache()
                skipped += 1
                continue
            else:
                pbar.write(f"  ⚠️ Error at {name[0]}: {str(e)[:60]}")
                skipped += 1
                continue

    if accum_counter > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    pbar.close()
    torch.cuda.empty_cache()
    gc.collect()

    avg_dice = float(np.mean(epoch_dice)) if epoch_dice else 0.0
    return epoch_loss / max(processed, 1), avg_dice


def validate():
    model.eval()
    torch.cuda.empty_cache()
    all_dice = []

    pbar = tqdm(val_loader, desc="Validating", unit="batch", leave=False)

    with torch.no_grad():
        for x, y, name in pbar:
            try:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.cuda.amp.autocast():
                    logits = model(x)

                pred = logits.detach().argmax(dim=1).cpu()
                y_cpu = y.cpu()

                batch_dice = []
                for c in range(1, NUM_CLASSES):
                    pc = (pred == c).float()
                    tc = (y_cpu == c).float()
                    if tc.sum() > 0:
                        dice = (2 * (pc * tc).sum() + 1e-8) / (pc.sum() + tc.sum() + 1e-8)
                        batch_dice.append(dice.item())

                if batch_dice:
                    all_dice.append(float(np.mean(batch_dice)))
                    pbar.set_postfix({'dice': f'{np.mean(all_dice):.4f}'})

                del logits, x, y, pred, y_cpu
                torch.cuda.empty_cache()

            except Exception:
                torch.cuda.empty_cache()
                continue

    pbar.close()
    torch.cuda.empty_cache()
    gc.collect()

    return float(np.mean(all_dice)) if all_dice else 0.0


# ============================================================
# SAVE CHECKPOINT
# ============================================================
def save_checkpoint(epoch, is_best=False):
    ckpt = {
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'best_val_dice': best_val_dice,
    }
    torch.save(ckpt, LATEST)
    if is_best:
        torch.save(model.state_dict(), BEST)
        print(f"  🎯 Best model saved (dice={best_val_dice:.4f})")


# ============================================================
# TRAINING LOOP
# ============================================================
print("=" * 60)
print(f"Starting Training at {IMAGE_SIZE} Resolution")
print("=" * 60, flush=True)

for epoch in range(start_epoch, NUM_EPOCHS):
    t0 = time.time()

    if epoch < 5:
        warmup_factor = (epoch + 1) / 5
        for i, pg in enumerate(optimizer.param_groups):
            pg['lr'] = (LR * 0.1 if i == 0 else LR) * warmup_factor

    avg_loss, train_dice = train_one_epoch(epoch)
    val_dice = validate()
    scheduler.step()

    is_best = val_dice > best_val_dice
    if is_best:
        best_val_dice = val_dice

    cur_lr = optimizer.param_groups[1]['lr']
    allocated, free, total = print_memory_stats()

    print(f"Epoch {epoch+1:03d} | loss: {avg_loss:.4f} | train_dice: {train_dice:.4f} | "
          f"val_dice: {val_dice:.4f} | best: {best_val_dice:.4f} | "
          f"lr: {cur_lr:.2e} | GPU: {free:.1f}GB free | time: {time.time()-t0:.0f}s",
          flush=True)

    save_checkpoint(epoch, is_best)

    if best_val_dice > TARGET_DICE:
        print(f"🎯 Target reached! Best Dice: {best_val_dice:.4f}")
        break

    torch.cuda.empty_cache()
    gc.collect()

print(f"\n{'='*60}")
print(f"Training Complete! Best Val Dice: {best_val_dice:.4f}")
print(f"{'='*60}")
