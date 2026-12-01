"""
Trains a small U-Net to predict an amodal (occlusion-aware) visibility mask
for a partially-camouflaged humanoid, from the paired RGB/mask renders
produced by the Blender pipeline.

Usage:
    python3 train_model.py [model_name]

If <model_name>.ai already exists, training resumes from that checkpoint.
Otherwise a fresh model is created. Defaults to "kobold_v1" if no name given.

A live matplotlib window shows RGB / ground-truth mask / model prediction
for one fixed test sample, updated after every epoch, so you can watch it
learn. Each frame is also saved to viz/ for building a training-progress
clip afterward.
"""

import argparse
import random
import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt

# ---- CONFIG ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# NOTE name format: {index}_viz-{percent}_size-{percent}.png
IMAGE_DIR = Path("renders/rgb")
MASK_DIR = Path("renders/mask")
VIZ_DIR = Path("viz")

INPUT_SIZE = 512
OUTPUT_SIZE = 256          # quarter-area output, per the plan

SIZE_MINIMUM = 2           # skip samples where the subject is basically a speck
VIZ_MINIMUM = 100          # starting easy: only fully-visible samples for now

TRAIN_SPLIT = 0.9
BATCH_SIZE = 16            # bumped from 8 -- plenty of VRAM headroom on the 3060
BASE_SIZE = 32			   # Default size, controls size of neural net
NUM_WORKERS = 4            # parallel data loading, so the GPU isn't waiting on disk/PIL
EPOCHS = 10
LEARNING_RATE = 1e-3

VIZ_SAMPLE_INDEX = 0       # fallback: fixed test-set index, if no name is given
VIZ_SAMPLE_NAME = None     # e.g. "00042" -- picks a specific file by name instead
VIZ_ROWS = 3               # 3 samples: RGB / ground truth / prediction per row
EXTRA_VIZ_SAMPLES = VIZ_ROWS - 1   # primary sample + 2 extras
VIZ_PANEL_IN = 3.0         # inches per panel; 3 columns -> 9" wide
VIZ_TITLE_IN = 0.6         # band reserved for suptitle + column labels
VIZ_DPI_SCREEN = 100       # live window ~900x960, fits a 1080p screen
VIZ_DPI_SAVE = 150         # saved PNG ~1350x1440
SAVE_VIZ_FRAMES = True     # save each epoch's plot to viz/, for a progress clip later
# !SECTION ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if DEVICE == "cuda":
    # Input size is fixed (always 512x512), so let cuDNN autotune the best
    # conv algorithms for that exact shape instead of picking generically.
    torch.backends.cudnn.benchmark = True

# Optional subject-name prefix (e.g. "wehrmacht_00042_viz-76_size-2.png")
# is tolerated but not required, so old un-prefixed renders still match.
FILENAME_PATTERN = re.compile(r"^(?:[A-Za-z0-9]+_)?(\d+)_viz-(\d+)_size-(\d+)\.png$")


def gather_training_set():
    """
    Scans IMAGE_DIR, parses each filename's viz%/size% out of its name via
    regex (not slicing -- filenames aren't fixed-width), and returns the
    list of (rgb_path, mask_path) pairs that pass the configured filters.
    """
    pairs = []
    skipped = 0
    for img_path in IMAGE_DIR.iterdir():
        match = FILENAME_PATTERN.match(img_path.name)
        if not match:
            continue

        _, viz, size = match.groups()
        viz, size = int(viz), int(size)

        if viz < VIZ_MINIMUM or size < SIZE_MINIMUM:
            skipped += 1
            continue

        mask_path = MASK_DIR / img_path.name
        if not mask_path.exists():
            print(f"  warning: no matching mask for {img_path.name}, skipping")
            continue

        pairs.append((img_path, mask_path))

    print(f"Found {len(pairs)} samples passing filters "
          f"(viz>={VIZ_MINIMUM}%, size>={SIZE_MINIMUM}%), "
          f"skipped {skipped} that didn't meet the threshold")
    return pairs


def find_viz_sample(pairs, name_fragment):
    """
    Finds a specific (rgb_path, mask_path) pair whose filename contains
    name_fragment -- so you can point at e.g. "00042" or the full
    "00042_viz-76_size-2" without needing the exact string or extension.
    Returns None if nothing matches.
    """
    matches = [p for p in pairs if name_fragment in p[0].stem]
    if not matches:
        return None
    if len(matches) > 1:
        print(f"  warning: '{name_fragment}' matched {len(matches)} files, "
              f"using the first: {matches[0][0].name}")
    return matches[0]


def select_extra_viz_samples(pairs, exclude_path, count):
    """
    Picks up to `count` samples spread evenly across the range of
    visibility%% present in `pairs` (excluding exclude_path, the primary
    tracked sample) -- so the extra viz rows show a spread from
    easy/high-visibility to hard/low-visibility cases, not just whatever
    happened to come first.
    """
    with_viz = []
    for p in pairs:
        if p[0] == exclude_path:
            continue
        match = FILENAME_PATTERN.match(p[0].name)
        if not match:
            continue
        viz = int(match.group(2))
        with_viz.append((viz, p))

    if not with_viz or count <= 0:
        return []

    with_viz.sort(key=lambda x: x[0])

    if count >= len(with_viz):
        return [p for _, p in with_viz]

    if count == 1:
        indices = [len(with_viz) // 2]
    else:
        indices = [round(i * (len(with_viz) - 1) / (count - 1)) for i in range(count)]

    seen = set()
    selected = []
    for i in indices:
        if i not in seen:
            seen.add(i)
            selected.append(with_viz[i][1])
    return selected


class VisibilityDataset(Dataset):
    """Loads (RGB, mask) pairs, resizing the mask down to OUTPUT_SIZE."""

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        rgb_path, mask_path = self.pairs[idx]

        rgb = Image.open(rgb_path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE))
        mask = Image.open(mask_path).convert("L").resize(
            (OUTPUT_SIZE, OUTPUT_SIZE), Image.NEAREST
        )

        rgb_tensor = TF.to_tensor(rgb)              # [3, 512, 512], 0.0-1.0
        mask_tensor = TF.to_tensor(mask)             # [1, 256, 256], 0.0-1.0
        mask_tensor = (mask_tensor > 0.5).float()    # binarize past any AA edges

        return rgb_tensor, mask_tensor


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    """
    Encoder: 512 -> 256 -> 128 -> 64 -> 32 (bottleneck).
    Decoder: 32 -> 64 -> 128 -> 256, and stops there -- one level shallower
    than a full symmetric U-Net, since OUTPUT_SIZE is 256, not 512.
    """

    def __init__(self, base=32):
        super().__init__()
        self.enc1 = conv_block(3, base)               # 512
        self.enc2 = conv_block(base, base * 2)         # 256
        self.enc3 = conv_block(base * 2, base * 4)     # 128
        self.enc4 = conv_block(base * 4, base * 8)     # 64
        self.bottleneck = conv_block(base * 8, base * 16)  # 32

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = conv_block(base * 16, base * 8)    # -> 64, skip = enc4

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = conv_block(base * 8, base * 4)     # -> 128, skip = enc3

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = conv_block(base * 4, base * 2)     # -> 256, skip = enc2

        self.out_conv = nn.Conv2d(base * 2, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)                # 512
        e2 = self.enc2(self.pool(e1))    # 256
        e3 = self.enc3(self.pool(e2))    # 128
        e4 = self.enc4(self.pool(e3))    # 64
        b = self.bottleneck(self.pool(e4))  # 32

        d4 = self.up4(b)                 # 64
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)                # 128
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)                # 256
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        return self.out_conv(d2)         # logits, [1, 256, 256]


def epoch(model, loader, optimizer, loss_fn, train_mode):
    """One epoch over `loader`. Trains if train_mode, else just evaluates."""
    model.train() if train_mode else model.eval()
    total_loss = 0.0

    with torch.set_grad_enabled(train_mode):
        for rgb, mask in loader:
            rgb, mask = rgb.to(DEVICE), mask.to(DEVICE)

            if train_mode:
                optimizer.zero_grad()

            pred = model(rgb)
            loss = loss_fn(pred, mask)

            if train_mode:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * rgb.size(0)

    return total_loss / len(loader.dataset)


def setup_visualization(num_rows):
    plt.ion()
    fig_w = 3 * VIZ_PANEL_IN
    fig_h = num_rows * VIZ_PANEL_IN + VIZ_TITLE_IN
    fig, axes = plt.subplots(num_rows, 3, figsize=(fig_w, fig_h),
                             dpi=VIZ_DPI_SCREEN)
    if num_rows == 1:
        axes = axes.reshape(1, 3)  # keep 2D indexing consistent regardless of row count
    fig.subplots_adjust(
        left=0.004, right=0.996,
        bottom=0.004, top=1 - VIZ_TITLE_IN / fig_h,
        wspace=0.01, hspace=0.01,
    )
    if SAVE_VIZ_FRAMES:
        VIZ_DIR.mkdir(exist_ok=True)
    return fig, axes


def update_visualization(fig, axes, model, viz_samples, epoch_num, train_loss, test_loss,
                         model_name, caption=None, save_path=None, live=True):
    model.eval()

    for row, (rgb, mask) in enumerate(viz_samples):
        rgb_batch = rgb.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred_logits = model(rgb_batch)
            pred = torch.sigmoid(pred_logits).squeeze().cpu().numpy()

        rgb_img = rgb.permute(1, 2, 0).numpy()
        mask_img = mask.squeeze().numpy()

        for col in range(3):
            axes[row, col].clear()
            axes[row, col].axis("off")

        axes[row, 0].imshow(rgb_img)
        axes[row, 1].imshow(mask_img, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)

        if row == 0:
            axes[row, 0].set_title("RGB input", fontsize=10, pad=2)
            axes[row, 1].set_title("Ground truth", fontsize=10, pad=2)
            axes[row, 2].set_title("Prediction", fontsize=10, pad=2)

    title = caption if caption is not None else (
        f"{model_name}  epoch {epoch_num}  "
        f"train_loss={train_loss:.4f}  test_loss={test_loss:.4f}")
    fig.suptitle(title, y=0.997, va="top", fontsize=11)

    if live:
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

    if save_path is None and SAVE_VIZ_FRAMES:
        save_path = VIZ_DIR / f"{model_name}_epoch_{epoch_num:03d}.png"
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=VIZ_DPI_SAVE, bbox_inches="tight",
                    pad_inches=0.02, facecolor="white")


def train(model, optimizer, train_loader, test_loader, checkpoint_path, best_checkpoint_path,
          viz_samples, model_name, start_epoch, num_epochs, best_test_loss):
    loss_fn = nn.BCEWithLogitsLoss()

    fig, axes = setup_visualization(len(viz_samples))

    end_epoch = start_epoch + num_epochs
    for e in range(start_epoch, end_epoch):
        train_loss = epoch(model, train_loader, optimizer, loss_fn, train_mode=True)
        test_loss = epoch(model, test_loader, optimizer, loss_fn, train_mode=False)

        print(f"epoch {e + 1}/{end_epoch}  train_loss={train_loss:.4f}  test_loss={test_loss:.4f}")

        is_best = test_loss < best_test_loss
        if is_best:
            best_test_loss = test_loss

        checkpoint = {
            "epoch": e + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_test_loss": best_test_loss,
        }
        torch.save(checkpoint, checkpoint_path)
        if is_best:
            torch.save(checkpoint, best_checkpoint_path)
            print(f"  -> new best (test_loss={test_loss:.4f}), saved to {best_checkpoint_path}")

        update_visualization(fig, axes, model, viz_samples, e + 1, train_loss, test_loss, model_name)

    plt.ioff()


def start_training(name_of_model):
    checkpoint_path = Path(f"{name_of_model}.ai")
    best_checkpoint_path = Path(f"{name_of_model}_best.ai")

    model = SmallUNet(base=BASE_SIZE).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    start_epoch = 0
    best_test_loss = float("inf")

    if checkpoint_path.exists():
        print(f"Resuming from existing checkpoint: {checkpoint_path}")
        raw = torch.load(checkpoint_path, map_location=DEVICE)

        if isinstance(raw, dict) and "model_state_dict" in raw:
            model.load_state_dict(raw["model_state_dict"])
            optimizer.load_state_dict(raw["optimizer_state_dict"])
            start_epoch = raw["epoch"]
            best_test_loss = raw.get("best_test_loss", float("inf"))
            print(f"  resuming at epoch {start_epoch + 1}, "
                  f"best test_loss so far: {best_test_loss:.4f}")
        else:
            # Old-format checkpoint: just a raw model state_dict (no epoch
            # count or optimizer state). Weights carry over; epoch numbering
            # and optimizer momentum restart from scratch.
            print("  (old-format checkpoint -- resuming weights only; "
                  "epoch count and optimizer state will restart)")
            model.load_state_dict(raw)
    else:
        print(f"No existing checkpoint found, starting fresh: {checkpoint_path}")

    pairs = gather_training_set()
    if len(pairs) < 10:
        raise RuntimeError(
            f"Only found {len(pairs)} samples passing filters -- "
            "loosen VIZ_MINIMUM/SIZE_MINIMUM at the top of this script, "
            "or check IMAGE_DIR/MASK_DIR are pointing at the right folders."
        )

    random.shuffle(pairs)
    split_idx = int(len(pairs) * TRAIN_SPLIT)
    train_pairs, test_pairs = pairs[:split_idx], pairs[split_idx:]
    print(f"Train: {len(train_pairs)}  Test: {len(test_pairs)}")

    train_dataset = VisibilityDataset(train_pairs)
    test_dataset = VisibilityDataset(test_pairs)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    viz_pair = None
    if VIZ_SAMPLE_NAME:
        viz_pair = find_viz_sample(pairs, VIZ_SAMPLE_NAME)
        if viz_pair is None:
            print(f"  warning: no file matching '{VIZ_SAMPLE_NAME}' found, "
                  f"falling back to --viz-sample-index {VIZ_SAMPLE_INDEX}")

    if viz_pair is None:
        viz_pair = test_pairs[VIZ_SAMPLE_INDEX]

    print(f"Tracking primary viz sample: {viz_pair[0].name}")

    extra_pairs = select_extra_viz_samples(pairs, viz_pair[0], EXTRA_VIZ_SAMPLES)
    if extra_pairs:
        print(f"Tracking {len(extra_pairs)} additional viz sample(s) spread "
              f"across the visibility%% range: " +
              ", ".join(p[0].name for p in extra_pairs))

    viz_samples = [VisibilityDataset([viz_pair])[0]] + \
                  [VisibilityDataset([p])[0] for p in extra_pairs]

    print(f"Training on {DEVICE}")
    train(model, optimizer, train_loader, test_loader, checkpoint_path, best_checkpoint_path,
          viz_samples, name_of_model, start_epoch, EPOCHS, best_test_loss)

    print(f"Latest checkpoint: {checkpoint_path}")
    print(f"Best checkpoint: {best_checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name", nargs="?", default="kobold_v1",
                         help="checkpoint name, saved as <name>.ai (default: %(default)s)")
    parser.add_argument("--viz", type=int, default=VIZ_MINIMUM,
                         help="minimum visibility %% to include (default: %(default)s)")
    parser.add_argument("--size", type=int, default=SIZE_MINIMUM,
                         help="minimum size %% to include (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                         help="number of ADDITIONAL epochs to run this session "
                              "-- resumes from the checkpoint's epoch count "
                              "rather than restarting at 0 (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                         help="training batch size (default: %(default)s)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                         help="learning rate (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS,
                         help="DataLoader worker processes (default: %(default)s)")
    parser.add_argument("--viz-sample-name", type=str, default=None,
                         help="filename (or fragment, e.g. an index like '00042') "
                              "of a specific image to track in the live viz window. "
                              "Overrides --viz-sample-index if both are given.")
    parser.add_argument("--viz-sample-index", type=int, default=VIZ_SAMPLE_INDEX,
                         help="fallback: raw index into the test set, used only "
                              "if --viz-sample-name isn't given or isn't found "
                              "(default: %(default)s)")
    parser.add_argument("--base", type=int, default=BASE_SIZE,
                        help="Base size for model, size scales by square, so reduce batch-size "
                            "to not run out of vram "
                            "(default: %(default)s)")
    args = parser.parse_args()

    # Override the config defaults with whatever was passed on the command line.
    VIZ_MINIMUM = args.viz
    SIZE_MINIMUM = args.size
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    LEARNING_RATE = args.lr
    NUM_WORKERS = args.workers
    VIZ_SAMPLE_INDEX = args.viz_sample_index
    VIZ_SAMPLE_NAME = args.viz_sample_name

    print(f"Config: viz>={VIZ_MINIMUM}%  size>={SIZE_MINIMUM}%  epochs={EPOCHS}  "
          f"batch_size={BATCH_SIZE}  lr={LEARNING_RATE}  workers={NUM_WORKERS}")

    start_training(args.model_name)