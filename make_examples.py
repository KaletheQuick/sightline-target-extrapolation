"""
Render a repo-ready 3-row prediction grid from a trained checkpoint.

Does not train. Loads <model>_best.ai if it exists, otherwise <model>.ai,
picks samples at roughly 100%, 50%, and 10% visibility, and writes one PNG.

Usage:
    python3 make_examples.py kobold_v2
    python3 make_examples.py kobold_v2 --output examples/kobold_v2_examples.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train_model
import browse_predictions


def parse_visibility(path):
    match = train_model.FILENAME_PATTERN.match(path.name)
    if not match:
        return None
    return int(match.group(2)), int(match.group(3))


def pick_samples(pairs, targets=(100, 50, 10)):
    """Pick the sample nearest each target visibility, without duplicates."""
    records = []
    for pair in pairs:
        parsed = parse_visibility(pair[0])
        if parsed:
            records.append((parsed[0], parsed[1], pair))

    chosen = []
    used = set()
    for target in targets:
        candidates = [r for r in records if r[2][0] not in used]
        if not candidates:
            break
        record = min(candidates, key=lambda r: abs(r[0] - target))
        used.add(record[2][0])
        chosen.append(record)
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name", nargs="?", default="kobold_v2")
    parser.add_argument("--output", default=None,
                        help="output PNG (default: examples/<model>_examples.png)")
    parser.add_argument("--viz", type=int, default=0,
                        help="minimum visibility %% when gathering (default: 0)")
    parser.add_argument("--size", type=int, default=2,
                        help="minimum size %% when gathering (default: 2)")
    parser.add_argument("--caption", default=None,
                        help="override the figure title")
    args = parser.parse_args()

    output = (Path(args.output) if args.output
              else Path("examples") / f"{args.model_name}_examples.png")

    train_model.VIZ_MINIMUM = args.viz
    train_model.SIZE_MINIMUM = args.size
    pairs = train_model.gather_training_set()
    if not pairs:
        raise SystemExit("No samples passed the filters.")

    chosen = pick_samples(pairs)
    if not chosen:
        raise SystemExit("No samples matched the filename pattern.")

    print("Selected:")
    for viz, size, pair in chosen:
        print("  viz=%3d%%  size=%2d%%  %s" % (viz, size, pair[0].name))

    model = browse_predictions.load_model(args.model_name)
    dataset = train_model.VisibilityDataset([pair for _, _, pair in chosen])
    viz_samples = [dataset[i] for i in range(len(dataset))]

    caption = args.caption
    if caption is None:
        visibility = " / ".join("%d%%" % viz for viz, _, _ in chosen)
        caption = f"{args.model_name}: visibility {visibility}"

    fig, axes = train_model.setup_visualization(len(viz_samples))
    train_model.update_visualization(
        fig, axes, model, viz_samples,
        epoch_num=0, train_loss=0.0, test_loss=0.0,
        model_name=args.model_name, caption=caption,
        save_path=output, live=False,
    )
    plt.close(fig)

    print("Wrote %s (%.2f MB)" % (output, output.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
