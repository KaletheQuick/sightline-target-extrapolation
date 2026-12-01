"""
Renders one paired (RGB, ground-truth mask) image from the current Blender scene.

Run this from Blender's Scripting tab (Text > Run Script), or via
`blender yourfile.blend --background --python render_pairs.py`

Scene assumptions (matches current setup):
- All occluders (foliage, rocks, walls) live in a collection named "env".
- The character is an Armature object; its mesh(es) are found automatically
  by walking the armature's children, so you don't need to name each mesh.
"""

import bpy
import os
import time
import random
import math
from mathutils import Vector
import sys
import argparse

# ---- CONFIG -------------------------------------------------------------
ARMATURE_NAME = "Armature"                   # your character's armature object
OCCLUDER_COLLECTION = "env"                  # collection holding foliage/rocks/etc
OUTPUT_DIR = bpy.path.abspath("//renders")   # relative to the .blend file
CHEST_HEIGHT = 70                           # rough offset from feet to chest, tune to your rig's scale
CAM_RADIUS_RANGE = (80, 500)               # min/max distance from subject
CAM_ELEVATION_RANGE = (-5, 60)               # degrees; keeps camera from going underground or too top-down
NUM_SAMPLES = 5
CAMERA_TARGET_NAME = "cam_target"
GROUND_MESH_NAME = "mesh_stand"
MASK_WHITE_MATERIAL = "MASK_WHITE"     # unlit white, for the character silhouette
MASK_BLACK_MATERIAL = "MASK_BLACK"     # opaque black, respects alpha for foliage
BENCHMARK_EVERY = 10
batch_start_time = time.time()
last_checkpoint_time = batch_start_time

# ---------------------------------------------------------------------------

os.makedirs(os.path.join(OUTPUT_DIR, "rgb"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "mask"), exist_ok=True)
TMP_DIR = os.path.join(OUTPUT_DIR, "tmp")
os.makedirs(TMP_DIR, exist_ok=True)

scene = bpy.context.scene
armature = bpy.data.objects[ARMATURE_NAME]
occluder_collection = bpy.data.collections[OCCLUDER_COLLECTION]
occluders = list(occluder_collection.objects)
camera = scene.camera
cam_target = bpy.data.objects[CAMERA_TARGET_NAME]
ground = bpy.data.objects[GROUND_MESH_NAME]

mask_mat = bpy.data.materials[MASK_WHITE_MATERIAL]
black_mat = bpy.data.materials[MASK_BLACK_MATERIAL]

LOG_PATH = os.path.join(OUTPUT_DIR, "progress.log")

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--start-index", type=int, default=0)
    return parser.parse_args(argv)

args = parse_args()
NUM_SAMPLES = args.num_samples
START_INDEX = args.start_index

def log_progress(msg):
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")

def capture_original_transforms(*objects):
    """Snapshot .location for each object, keyed by object name."""
    return {obj.name: obj.location.copy() for obj in objects}

def restore_transforms(snapshot):
    """Restore each object's .location from a snapshot taken by capture_original_transforms."""
    for name, loc in snapshot.items():
        bpy.data.objects[name].location = loc

def get_character_meshes(armature_obj):
    """Walk the armature's children and return every mesh object attached to it."""
    meshes = []
    for obj in armature_obj.children:
        if obj.type == "MESH":
            meshes.append(obj)
    return meshes


character_meshes = get_character_meshes(armature)
if not character_meshes:
    raise RuntimeError(
        f"No mesh children found under '{ARMATURE_NAME}'. "
        "Check that the meshes are parented to the armature in the Outliner."
    )

# Build (or reuse) a flat unlit white material for the mask pass.
mask_mat = bpy.data.materials.get("MASK_WHITE")
if mask_mat is None:
    mask_mat = bpy.data.materials.new("MASK_WHITE")
    mask_mat.use_nodes = True
    mask_mat.use_fake_user = True
    nodes = mask_mat.node_tree.nodes
    links = mask_mat.node_tree.links
    nodes.clear()
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1, 1, 1, 1)
    emission.inputs["Strength"].default_value = 1.0
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(emission.outputs["Emission"], output.inputs["Surface"])

# Black world background, reused for the mask pass.
black_world = bpy.data.worlds.get("MASK_BLACK_WORLD")
if black_world is None:
    black_world = bpy.data.worlds.new("MASK_BLACK_WORLD")
    black_world.use_nodes = True
    black_world.use_fake_user = True
    bg = black_world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0, 0, 0, 1)
    bg.inputs["Strength"].default_value = 1.0
    
def rand_point_on_mesh(obj):
    verts = obj.data.vertices
    vert = verts[random.randint(0, len(verts) - 1)]
    return obj.matrix_world @ vert.co



def count_white_pixels(filepath, threshold=0.5):
    img = bpy.data.images.load(filepath, check_existing=True)
    width, height = img.size
    pixels = img.pixels[:]  # flat RGBA floats, 0.0-1.0
    white_count = sum(1 for i in range(0, len(pixels), 4) if pixels[i] > threshold)
    total_count = width * height
    bpy.data.images.remove(img)
    return white_count, total_count

def render_rgb(filepath):
    for obj in occluders:
        obj.hide_render = False
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)


def render_mask(filepath):
    original_materials = {}
    for mesh in character_meshes:
        original_materials[mesh.name] = [slot.material for slot in mesh.material_slots]
        for slot in mesh.material_slots:
            slot.material = mask_mat

    for obj in occluders:
        obj.hide_render = True

    original_world = scene.world
    scene.world = black_world

    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)

    for mesh in character_meshes:
        for slot, mat in zip(mesh.material_slots, original_materials[mesh.name]):
            slot.material = mat
    for obj in occluders:
        obj.hide_render = False
    scene.world = original_world


def render_visible_mask(filepath):
    original_materials = {}
    for mesh in character_meshes:
        original_materials[mesh.name] = [slot.material for slot in mesh.material_slots]
        for slot in mesh.material_slots:
            slot.material = mask_mat

    occluder_originals = {}
    for obj in occluders:
        obj.hide_render = False
        occluder_originals[obj.name] = [slot.material for slot in obj.material_slots]
        for slot in obj.material_slots:
            slot.material = black_mat

    original_world = scene.world
    scene.world = black_world

    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)

    for mesh in character_meshes:
        for slot, mat in zip(mesh.material_slots, original_materials[mesh.name]):
            slot.material = mat
    for obj in occluders:
        for slot, mat in zip(obj.material_slots, occluder_originals[obj.name]):
            slot.material = mat
    scene.world = original_world

def randomize_placement(armature, ground, camera, cam_target):
    # 1. Move the character to a random point on the ground
    ground_point = rand_point_on_mesh(ground)
    armature.location = ground_point

    # 2. Aim cam_target at roughly chest height above him
    cam_target.location = ground_point + Vector((0, 0, CHEST_HEIGHT))

    # 3. Pick a random point on a hemisphere-ish shell around the target
    azimuth = random.uniform(0, 2 * math.pi)
    elevation = math.radians(random.uniform(*CAM_ELEVATION_RANGE))
    radius = random.uniform(*CAM_RADIUS_RANGE)

    x = radius * math.cos(elevation) * math.cos(azimuth)
    y = radius * math.cos(elevation) * math.sin(azimuth)
    z = radius * math.sin(elevation)

    camera.location = cam_target.location + Vector((x, y, z))
    
def randomize_pose(armature):
    action = armature.animation_data.action
    frame_start, frame_end = action.frame_range  # respects your actual keyframe range
    frame = random.randint(int(frame_start), int(frame_end))
    scene.frame_set(frame)
    return frame


def main():
    original_transforms = capture_original_transforms(armature, camera, cam_target)

    for i in range(NUM_SAMPLES):
        global last_checkpoint_time
        idx = f"{START_INDEX + i:05d}"
        
        frame = randomize_pose(armature)
        randomize_placement(armature, ground, camera, cam_target)

        tmp_rgb = os.path.join(TMP_DIR, f"{idx}_rgb.png")
        tmp_mask = os.path.join(TMP_DIR, f"{idx}_mask.png")
        tmp_visible = os.path.join(TMP_DIR, f"{idx}_visible.png")

        render_rgb(tmp_rgb)
        render_mask(tmp_mask)
        render_visible_mask(tmp_visible)

        amodal_count, total_pixels = count_white_pixels(tmp_mask)
        visible_count, _ = count_white_pixels(tmp_visible)  # same resolution, total not needed again

        visible_pct = round(100 * visible_count / amodal_count) if amodal_count else 0
        size_pct = round(100 * amodal_count / total_pixels)
        #log_progress(f"Pixels amodal:{amodal_count} vis:{visible_count} T:{total_pixels}")

        final_name = f"{idx}_viz-{visible_pct}_size-{size_pct}"
        os.rename(tmp_rgb, os.path.join(OUTPUT_DIR, "rgb", f"{final_name}.png"))
        os.rename(tmp_mask, os.path.join(OUTPUT_DIR, "mask", f"{final_name}.png"))
        #os.rename(tmp_visible, os.path.join(OUTPUT_DIR, "tmp", f"{final_name}.png"))
        os.remove(tmp_visible)  # scratch-only, not needed once we have the %

        log_progress(f"[{i+1}/{NUM_SAMPLES}] {final_name}")

        if (i + 1) % BENCHMARK_EVERY == 0:
            now = time.time()
            elapsed_since_checkpoint = now - last_checkpoint_time
            avg_per_sample = elapsed_since_checkpoint / BENCHMARK_EVERY
            total_elapsed = now - batch_start_time
            remaining = (NUM_SAMPLES - (i + 1)) * avg_per_sample
            log_progress(
                f"  -- checkpoint: {avg_per_sample:.1f}s/sample avg (last {BENCHMARK_EVERY}), "
                f"{total_elapsed/60:.1f}m elapsed, ~{remaining/60:.1f}m remaining"
            )
            last_checkpoint_time = now
        if (i + 1) % BENCHMARK_EVERY == 0:
            bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    restore_transforms(original_transforms)
    scene.frame_set(0)


if __name__ == "__main__":
    main()


# blender data_gen_scene.blend --background --python render_training_data.py -- --num-samples 4450 --start-index 551 > /dev/null
#1593