"""
Interactive viewer for a trained model.

Two modes:
  1. Browse the dataset with Prev/Next buttons:
       python3 browse_predictions.py kobold_v1

  2. Run on any single external image (a real photo, whatever):
       python3 browse_predictions.py kobold_v1 --image path/to/photo.jpg

Loads <model_name>_best.ai if it exists, otherwise falls back to
<model_name>.ai (latest).
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

import train_model  # reuse the model class, dataset, and config -- not reimplemented here


def load_model(name_of_model):
    best_path = Path(f"{name_of_model}_best.ai")
    latest_path = Path(f"{name_of_model}.ai")
    checkpoint_path = best_path if best_path.exists() else latest_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found -- looked for {best_path} and {latest_path}"
        )

    model = train_model.SmallUNet().to(train_model.DEVICE)
    raw = torch.load(checkpoint_path, map_location=train_model.DEVICE)

    if isinstance(raw, dict) and "model_state_dict" in raw:
        model.load_state_dict(raw["model_state_dict"])
    else:
        model.load_state_dict(raw)  # old-format: raw state_dict

    model.eval()
    print(f"Loaded {checkpoint_path}")
    return model


def predict(model, rgb_tensor):
    with torch.no_grad():
        logits = model(rgb_tensor.unsqueeze(0).to(train_model.DEVICE))
        return torch.sigmoid(logits).squeeze().cpu().numpy()


def browse_dataset(model, viz_min, size_min):
    train_model.VIZ_MINIMUM = viz_min
    train_model.SIZE_MINIMUM = size_min
    pairs = train_model.gather_training_set()
    if not pairs:
        raise RuntimeError("No samples matched the given --viz/--size filters.")

    dataset = train_model.VisibilityDataset(pairs)
    state = {"index": 0}

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    plt.subplots_adjust(bottom=0.2)

    def render():
        rgb, mask = dataset[state["index"]]
        pred = predict(model, rgb)

        for ax in axes:
            ax.clear()
            ax.axis("off")

        axes[0].imshow(rgb.permute(1, 2, 0).numpy())
        axes[0].set_title("RGB input")
        axes[1].imshow(mask.squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Ground truth")
        axes[2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("Prediction")

        rgb_path = pairs[state["index"]][0]
        fig.suptitle(f"[{state['index'] + 1}/{len(pairs)}]  {rgb_path.name}")
        fig.canvas.draw_idle()

    def next_image(event):
        state["index"] = (state["index"] + 1) % len(pairs)
        render()

    def prev_image(event):
        state["index"] = (state["index"] - 1) % len(pairs)
        render()

    ax_prev = plt.axes([0.3, 0.05, 0.15, 0.075])
    ax_next = plt.axes([0.55, 0.05, 0.15, 0.075])
    btn_prev = Button(ax_prev, "< Prev")
    btn_next = Button(ax_next, "Next >")
    btn_prev.on_clicked(prev_image)
    btn_next.on_clicked(next_image)

    render()
    plt.show()


def run_on_image(model, image_path):
    img = Image.open(image_path).convert("RGB").resize(
        (train_model.INPUT_SIZE, train_model.INPUT_SIZE)
    )
    rgb_tensor = TF.to_tensor(img)
    pred = predict(model, rgb_tensor)

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].imshow(img)
    axes[0].set_title("Input")
    axes[0].axis("off")
    axes[1].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Prediction")
    axes[1].axis("off")
    fig.suptitle(Path(image_path).name)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name")
    parser.add_argument("--image", type=str, default=None,
                         help="run on a single external image instead of "
                              "browsing the dataset")
    parser.add_argument("--viz", type=int, default=train_model.VIZ_MINIMUM,
                         help="minimum visibility %% filter when browsing the "
                              "dataset (default: %(default)s)")
    parser.add_argument("--size", type=int, default=train_model.SIZE_MINIMUM,
                         help="minimum size %% filter when browsing the "
                              "dataset (default: %(default)s)")
    args = parser.parse_args()

    model = load_model(args.model_name)

    if args.image:
        run_on_image(model, args.image)
    else:
        browse_dataset(model, args.viz, args.size)