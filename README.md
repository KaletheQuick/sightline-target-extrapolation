# Synthetic Data Pipeline for Occluded Target Silhouettes

A Blender-based pipeline for generating labeled training data for amodal segmentation: predicting the full silhouette of a person who is partially or completely hidden behind foliage. Each sample pairs a rendered RGB frame with an exact amodal ground-truth mask, produced directly from the scene rather than annotated by hand.

A small U-Net, implemented from scratch in PyTorch, is included to demonstrate that the generated data is learnable. Training starts from random initialization, so no pretrained weights are required or provided.

<p align="center">
  <img src="koboldicus_start.png" width="32%" alt="Early training">
  <img src="koboldicus_middle.png" width="32%" alt="Mid-training">
  <img src="koboldicus_end.png" width="32%" alt="Later training">
  <br>
  <em>Predictions early, midway, and later in training. Each row is a fixed sample tracked across training (partly visible, fully hidden, fully visible); columns show the RGB input, ground-truth amodal mask, and model prediction.</em>
</p>

## Background

This project started as a two-day prototype built for a computer vision engineering interview. It uses no existing dataset or pretrained model: the scene randomization, ground-truth generation, dataset orchestration, U-Net, and inspection tools were all written from scratch. This repository is a cleaned-up and documented version of that prototype.

## Training Progression

- **Partly and fully visible samples:** early predictions capture only part of the subject. Later epochs recover progressively more of the body, and the final silhouette is nearly complete.
- **Fully hidden sample:** early predictions are essentially empty. Mid-training, the model locks onto the one visible cue (a toe), and it later expands that into a broader estimate of where the body must be.

The fully hidden case is the most interesting: with almost no visible pixels, the model has to infer the subject's extent from the surrounding scene.

## Why Generate the Data

- **Amodal labels are impractical to annotate.** A human can outline visible pixels, but the occluded portion of a body is a guess. A renderer knows the full geometry, so the label is exact.
- **Full control over the distribution.** Pose, position, camera angle, occlusion, lighting, and environment are sampled independently, covering cases that are rare in real photographs.
- **Reusable across scenes.** Any scene that follows the same naming conventions works with the existing render and labeling logic, so additional environments and characters extend the dataset without code changes.
- **Extensible through procedural generation.** Blender's geometry nodes can build whole environments procedurally, so scenes don't have to be assembled by hand: cities with unique buildings and color schemes, forests of varied density and species, or stylized fantasy landscapes. Each new procedural family broadens the range of conditions the dataset covers. The scenes don't need to be realistic to be useful, either. The amodal label only depends on a body continuing behind whatever occludes it, whether that is foliage, a wall, or a dragon's tail.

## Pipeline Overview

```
Blender scene + randomized state
        │
        │  render_training_data.py
        ▼
RGB pass  +  amodal mask  +  visible mask
        │
        │  visibility and size encoded in filenames
        ▼
renders/rgb/*.png  +  renders/mask/*.png
        │
        │  train_model.py
        ▼
trained model  +  per-epoch prediction frames
        │
        ▼
browse_predictions.py / make_examples.py
```

### Scene

`data_gen_scene.blend` contains the forest environment, the character rig, and the render setup. The scripts expect the following names:

| Object / datablock | Purpose |
|---|---|
| `Armature` | Character armature; its mesh children are detected automatically |
| `env` | Collection of occluders (foliage, rocks, walls) |
| `cam_target` | Empty the camera is aimed at (chest height) |
| `mesh_stand` | Ground mesh; random placement samples its vertices |
| `Camera` | Scene camera |
| `MASK_WHITE` | Flat white emission material for the character mask |
| `MASK_BLACK` | Black material that preserves foliage alpha |
| `MASK_BLACK_WORLD` | Black world used for mask passes |

Textures are packed as AVIF to keep the file size repository-friendly. The scene was saved with Blender 5.2.5; Blender 5.2 or newer is required (AVIF texture support begins in 5.1).

### Sample Generation

`render_training_data.py` runs inside Blender. For each sample it:

1. Selects a random frame from the character's animation to define the pose.
2. Picks a random vertex on `mesh_stand` and places the character there.
3. Moves `cam_target` to chest height above that point.
4. Places the camera on a hemisphere around the target with a random azimuth, an elevation between -5° and 60°, and a distance between 80 and 500 units.
5. Renders three passes:
   - **RGB:** the full scene.
   - **Amodal mask:** occluders hidden, character rendered flat white on black.
   - **Visible mask:** occluders rendered black, used only to measure how much of the character is visible.
6. Writes the RGB image and amodal mask as `{index}_viz-{vis}_size-{size}.png`.

In the filename, `viz` is the percentage of the character's silhouette that is visible and `size` is the silhouette's percentage of the frame. Both are parsed during training, so no separate metadata file is needed.

### Generating at Scale

`data_gen.py` launches Blender in fresh processes, 100 samples per chunk, so Eevee's GPU memory does not accumulate over a long session. It:

- scans `renders/rgb/` and resumes from the next index,
- stops at `DATASET_TARGET_SIZE` (10,000),
- writes Blender console output to `renders/blender_logs/chunk_XXXX.log`,
- prints per-chunk timing and an ETA to the terminal.

The render script itself appends per-sample progress to `renders/progress.log`.

Rendering uses Eevee. On a single RTX 3060, generating the dataset took roughly 12 hours. Cycles gives more accurate lighting, but a trial run projected about three days for 5,000 samples, so it was not practical for this project. The included scene was assembled quickly as a proof of concept and has not been optimized for render speed, so there is likely room to bring these times down.

### Model

`train_model.py` defines and trains a small U-Net from scratch. The encoder downsamples from 512 to a 32×32 bottleneck, and the decoder upsamples with skip connections to 256×256, one level shallower than a symmetric U-Net.

| | |
|---|---|
| Input | 512×512 RGB |
| Output | 256×256 logits |
| Base channel width | 32 (`--base`) |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | Adam, learning rate `1e-3` (`--lr`) |
| Batch size | 16 (`--batch-size`) |
| Split | 90% train / 10% test |

Checkpoints are saved to `<name>.ai` every epoch and `<name>_best.ai` on the best test loss. If `<name>.ai` already exists, training resumes from it. The model name defaults to `kobold_v1` when none is given.

By default, training uses only fully visible samples (`--viz 100`) and skips samples where the subject covers less than 2% of the frame (`--size 2`). The progression frames above came from a run with `--viz 0`, which includes occluded samples, and `--viz-sample-name 00037` to pin the primary tracked sample.

A live matplotlib window shows RGB, ground truth, and prediction after every epoch. The same three-row figure is saved to `viz/`: the pinned primary sample plus two others spread across the visibility range. `--epochs` specifies additional epochs, so resuming from a checkpoint continues from its stored epoch count.

### Inspection

`browse_predictions.py` loads `<model>_best.ai` if present, otherwise `<model>.ai`. It can browse the rendered dataset with Prev/Next buttons or run on a single image with `--image path/to/photo.jpg`.

`make_examples.py` writes a static 3×3 prediction grid (RGB, ground truth, and prediction for the samples nearest 100%, 50%, and 10% visibility) to `examples/<model>_examples.png` without training. It is useful for documentation or a quick checkpoint check.

## Repository Layout

| Path | Contents |
|---|---|
| `data_gen.py` | Chunked Blender orchestrator and dataset builder |
| `render_training_data.py` | Blender-side renderer and mask logic |
| `train_model.py` | U-Net, training loop, per-epoch visualization |
| `browse_predictions.py` | Interactive dataset and single-image viewer |
| `make_examples.py` | Writes a static prediction grid |
| `data_gen_scene.blend` | Scene with packed textures |
| `koboldicus_start/middle/end.png` | Training progression figures |
| `examples/` | Example grids generated by `make_examples.py` |

Running the pipeline also creates `renders/` (generated dataset), `viz/` (per-epoch frames), and model checkpoints (`*.ai`). These are produced locally and are not part of the repository.

## Getting Started

### Requirements

- Blender 5.2 or newer
- Python 3
- Python packages:

  ```bash
  pip install torch torchvision pillow matplotlib numpy
  ```

### 1. Configure Blender

In `data_gen.py`, set the path to your Blender executable:

```python
BLENDER_EXE = "/path/to/blender"
```

### 2. Generate Data

```bash
python3 data_gen.py
```

Run it from the repository root. It creates `renders/rgb/` and `renders/mask/` alongside the `.blend` file, and an interrupted run resumes from the highest existing index. For a quick test, render a few samples directly:

```bash
blender data_gen_scene.blend --background --python render_training_data.py -- \
  --num-samples 10 --start-index 0
```

### 3. Train

```bash
python3 train_model.py koboldicus \
  --epochs 100 --viz 0 --viz-sample-name 00037 --batch-size 16
```

On a headless machine, prefix the command with `MPLBACKEND=Agg`; per-epoch frames are still written to `viz/`.

### 4. Inspect

```bash
python3 browse_predictions.py koboldicus --viz 0
python3 browse_predictions.py koboldicus --image path/to/photo.jpg
python3 make_examples.py koboldicus
```

Use `--viz 0` when browsing, since the default filter (100% visibility) hides occluded samples.

## Limitations and Future Work

- The included scene has one environment and one character. Additional scenes, biomes, lighting setups, characters, and camera rigs are the most direct way to expand the dataset.
- Fully hidden subjects remain difficult; the model often returns an empty mask or only a rough estimate.
- The U-Net is a proof of concept rather than a tuned architecture.
- Evaluation on real imagery, likely with a small real-world fine-tuning set, is the next step for measuring the synthetic-to-real gap.
- Possible extensions include keypoint or pose supervision, depth or temporal context, curriculum training from high to low visibility, and additional scene templates.