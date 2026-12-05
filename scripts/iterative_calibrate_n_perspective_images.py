#!/usr/bin/env python3
"""
Run calibrate_n_perspective_images.py over a fixed set of input combinations.

Each run writes to its own folder under --output_dir. The folder name records
which signals were passed (on) and which were ignored (off):

    K=on_D=on_P=off_D_S=on_P_S=off

K, D, and P are the inputs themselves (intrinsics, depth, pose). D_S and P_S
mean the model is told those values are metric (meters). When P is on,
--correct_pose is also passed. --upscale is never passed, so the point cloud
stays at network resolution and is not bicubic-upsampled.

Usage:
    python scripts/iterative_calibrate_n_perspective_images.py ^
        --input_dir C:\\Users\\A-511\\Downloads\\single_face ^
        --output_dir output/single_face_sweep ^
        --voxel_size 0.01 ^
        --max_depth 50
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# k, depth, depth_scale, pose, pose_scale
# 1 = pass that signal, 0 = ignore it
RUNS = [
    (0, 0, 0, 0, 0),
    (1, 0, 0, 0, 0),
    (1, 1, 0, 0, 0),
    (1, 1, 1, 0, 0),
    (1, 0, 0, 1, 1),
    (1, 1, 0, 1, 0),
    (1, 1, 0, 1, 1),
    (1, 1, 1, 1, 1),
]

CALIBRATE_SCRIPT = Path(__file__).resolve().parent / "calibrate_n_perspective_images.py"


def _off(enabled: int, flag: str) -> list[str]:
    return [] if enabled else [flag]


def _state(enabled: int) -> str:
    return "on" if enabled else "off"


def _run_name(k: int, depth: int, depth_scale: int, pose: int, pose_scale: int) -> str:
    return (
        f"K={_state(k)}"
        f"_D={_state(depth)}"
        f"_P={_state(pose)}"
        f"_D_S={_state(depth_scale)}"
        f"_P_S={_state(pose_scale)}"
    )


def _build_command(
    input_dir: Path,
    output_dir: Path,
    voxel_size: float,
    max_depth: float,
    k: int,
    depth: int,
    depth_scale: int,
    pose: int,
    pose_scale: int,
) -> list[str]:
    # --upscale is omitted. The cloud stays at network resolution.
    cmd = [
        sys.executable,
        str(CALIBRATE_SCRIPT),
        "--input",
        str(input_dir),
        "--output",
        str(output_dir / _run_name(k, depth, depth_scale, pose, pose_scale)),
        "--voxel_size",
        str(voxel_size),
        "--max_depth",
        str(max_depth),
        *_off(k, "--ignore_calibration_inputs"),
        *_off(depth, "--ignore_depth_inputs"),
        *_off(depth_scale, "--ignore_depth_scale_inputs"),
        *_off(pose, "--ignore_pose_inputs"),
        *_off(pose_scale, "--ignore_pose_scale_inputs"),
    ]
    if pose:
        cmd.append("--correct_pose")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run calibrate_n_perspective_images.py over eight fixed input "
            "combinations. Each combination writes to its own folder."
        )
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Folder passed to calibrate_n_perspective_images.py --input.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Parent directory. Each run writes to a flag-named subfolder.",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.01,
        help="Voxel downsampling grid size in meters (default: 0.01).",
    )
    parser.add_argument(
        "--max_depth",
        type=float,
        default=50.0,
        help="Maximum depth cutoff in meters (default: 50).",
    )
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    for k, depth, depth_scale, pose, pose_scale in RUNS:
        cmd = _build_command(
            input_dir,
            output_dir,
            args.voxel_size,
            args.max_depth,
            k,
            depth,
            depth_scale,
            pose,
            pose_scale,
        )
        name = _run_name(k, depth, depth_scale, pose, pose_scale)
        print(f"\n=== {name} ===")
        print(subprocess.list2cmdline(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
