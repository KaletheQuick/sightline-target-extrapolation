"""
Orchestrates the Blender render script in fresh-process chunks, so each
chunk starts with clean GPU memory instead of accumulating Eevee's VRAM
leak across a single long-running session.

Blender's own console spam is redirected to a log file per chunk -- this
script's own prints are the only thing you'll see in the terminal.

Run with: python3 run_batches.py
"""

import subprocess
import re
import sys
import time
from pathlib import Path

# ---- CONFIG -------------------------------------------------------------
BLENDER_EXE = "/home/kalethequick/Documents/shortcuts/blender-current/blender"
BLEND_FILE = "data_gen_scene.blend"
RENDER_SCRIPT = "render_training_data.py"
RGB_DIR = Path("renders/rgb")
LOG_DIR = Path("renders/blender_logs")

BATCH_SIZE = 100
DATASET_TARGET_SIZE = 10000
# ---------------------------------------------------------------------------

# Matches filenames like: 00496_viz-76_size-2.png
INDEX_PATTERN = re.compile(r"^(\d+)_")

LOG_DIR.mkdir(parents=True, exist_ok=True)


def find_last_completed_index():
    """
    Scan RGB_DIR for existing renders and return the highest index that
    actually has a file on disk. Returns -1 if the folder is empty/missing,
    so the caller's +1 naturally starts at 0.
    """
    if not RGB_DIR.exists():
        return -1

    indices = []
    for f in RGB_DIR.iterdir():
        match = INDEX_PATTERN.match(f.name)
        if match:
            indices.append(int(match.group(1)))

    if not indices:
        return -1

    return max(indices)


def count_existing_samples():
    if not RGB_DIR.exists():
        return 0
    return sum(1 for f in RGB_DIR.iterdir() if INDEX_PATTERN.match(f.name))


def format_eta(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60
    return f"{hours:.1f}h"


def run_chunk(start_index, num_samples, chunk_num):
    cmd = [
        BLENDER_EXE,
        BLEND_FILE,
        "--background",
        "--python", RENDER_SCRIPT,
        "--",
        "--num-samples", str(num_samples),
        "--start-index", str(start_index),
    ]

    log_path = LOG_DIR / f"chunk_{chunk_num:04d}.log"

    with open(log_path, "w") as log_file:
        result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    if result.returncode != 0:
        print(f"!!! Chunk {chunk_num} exited with code {result.returncode}. "
              f"See {log_path} for details -- stopping.")
        sys.exit(1)


def main():
    initial_count = count_existing_samples()
    print(f"Detected {initial_count} existing samples in {RGB_DIR}/")
    print(f"Target: {DATASET_TARGET_SIZE} samples, {BATCH_SIZE} per chunk\n")

    chunk_num = 0
    overall_start = time.time()

    while True:
        existing = count_existing_samples()
        if existing >= DATASET_TARGET_SIZE:
            print(f"\nDone: {existing} samples on disk, target was {DATASET_TARGET_SIZE}.")
            break

        last_index = find_last_completed_index()
        start_index = last_index + 1
        remaining = DATASET_TARGET_SIZE - existing
        this_batch = min(BATCH_SIZE, remaining)

        chunk_num += 1
        print(f"[chunk {chunk_num}] start-index={start_index} "
              f"num-samples={this_batch} "
              f"({existing}/{DATASET_TARGET_SIZE} done so far)")

        chunk_start = time.time()
        run_chunk(start_index, this_batch, chunk_num)
        chunk_elapsed = time.time() - chunk_start

        new_total = count_existing_samples()
        produced_this_chunk = new_total - existing
        per_sample = chunk_elapsed / produced_this_chunk if produced_this_chunk else float("inf")

        samples_left = DATASET_TARGET_SIZE - new_total
        eta_seconds = samples_left * per_sample if per_sample != float("inf") else float("inf")

        overall_elapsed = time.time() - overall_start
        overall_produced = new_total - initial_count
        overall_avg = overall_elapsed / overall_produced if overall_produced else float("inf")

        print(f"  chunk time: {format_eta(chunk_elapsed)}  |  "
              f"{per_sample:.1f}s/sample this chunk  |  "
              f"running avg: {overall_avg:.1f}s/sample  |  "
              f"ETA remaining: {format_eta(eta_seconds)}\n")

    print(f"Total run time: {format_eta(time.time() - overall_start)}")


if __name__ == "__main__":
    main()