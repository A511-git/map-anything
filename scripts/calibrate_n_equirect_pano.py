#!/usr/bin/env python3
"""
Cut every equirectangular panorama in one folder into perspective faces, place
those faces in the shared ARKit world from jobdata.json, and reconstruct them
with calibrate_n_perspective_images.run_calibration.

The input folder holds one jobdata.json and matching pairs. The photo and the
depth share a stem, and that stem is the jobId:

    inp/jobdata.json
    inp/UwrTxNwMDP.jpg
    inp/UwrTxNwMDP.npy

Each face uses the same local cut as calibrate_equirect_pano.py. The station
pose comes from extract_cubemap_faces.front_rotation and the record's origin:

    R_c2w = front_rotation(magneticHeading) @ R_local
    t     = arKitData.origin

Heading falls back to arKitData.originHeading when magneticHeading is missing.
Stations are written in scanChain.index order. Every face of every panorama
lands in one intermediate folder, and the model sees them in one call.

Usage:
    python scripts/calibrate_n_equirect_pano.py ^
        --input C:\\Users\\A-511\\Downloads\\jobdata\\input\\inp ^
        --output C:\\Users\\A-511\\Downloads\\jobdata\\output
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

repo_root = Path(__file__).resolve().parent.parent
scripts_dir = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from calibrate_equirect_pano import (
    assert_reference_geometry,
    find_pairs,
    join_path_args,
    natural_sort_key,
    scene_output_dir,
    write_faces,
)
from calibrate_n_perspective_images import run_calibration
from extract_cubemap_faces import index_records, load_metadata, origin_xyz


def extract_heading(record: dict) -> Optional[float]:
    """magneticHeading, then originHeading, then the other heading fields."""
    heading = record.get("magneticHeading")
    if heading is not None:
        try:
            return float(heading)
        except (TypeError, ValueError):
            pass
    arkit = record.get("arKitData") or {}
    heading = arkit.get("originHeading")
    if heading is not None:
        try:
            return float(heading)
        except (TypeError, ValueError):
            pass
    for key in ("headingAtPlace", "heading"):
        heading = record.get(key)
        if heading is None:
            heading = arkit.get(key)
        if heading is not None:
            try:
                return float(heading)
            except (TypeError, ValueError):
                pass
    return None


def scan_chain_index(record: dict) -> int:
    """scanChain.index, or a large number when the record is not in a chain."""
    chain = record.get("scanChain")
    if isinstance(chain, dict) and "index" in chain:
        try:
            return int(chain["index"])
        except (TypeError, ValueError):
            pass
    return 999999


def load_stations(input_dir: Path, pairs: List[Tuple[Path, Path]]) -> List[Dict[str, Any]]:
    """Match each panorama to its origin and heading. Scan order, then name."""
    metadata_path = input_dir / "jobdata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"jobdata.json not found in {input_dir}")
    records = index_records(load_metadata(metadata_path))
    stations: List[Dict[str, Any]] = []
    for image_path, depth_path in pairs:
        job_id = image_path.stem
        record = records.get(job_id)
        if record is None:
            raise ValueError(f"{image_path.name} has no jobdata.json record for {job_id}.")
        position = origin_xyz(record)
        if position is None:
            raise ValueError(f"{job_id}: arKitData.origin is missing.")
        heading = extract_heading(record)
        if heading is None:
            raise ValueError(f"{job_id}: magneticHeading is missing.")
        stations.append(
            {
                "job_id": job_id,
                "image_path": image_path,
                "depth_path": depth_path,
                "position": position,
                "heading": heading,
                "scan_index": scan_chain_index(record),
            }
        )
    stations.sort(key=lambda station: (station["scan_index"], natural_sort_key(station["job_id"])))
    paired = {image_path.stem for image_path, _ in pairs}
    for job_id in records:
        if job_id not in paired:
            print(f"{job_id}: jobdata.json record has no panorama image; skipped")
    return stations


def split_and_calibrate(
    input_dir: Path,
    output_dir: Path,
    *,
    face_size: int = 1024,
    fov_deg: float = 90.0,
    num_faces: int = 10,
    voxel_size: Optional[float] = 0.01,
    dense: bool = False,
    max_depth: Optional[float] = 50.0,
    minibatch_size: int = 1,
    dino_batch: Optional[int] = None,
    model_name: str = "facebook/map-anything",
    device: Optional[str] = None,
    upscale: Optional[int] = None,
    ignore_calibration_inputs: bool = False,
    ignore_depth_inputs: bool = False,
    ignore_pose_inputs: bool = False,
    ignore_depth_scale_inputs: bool = False,
    ignore_pose_scale_inputs: bool = False,
) -> None:
    if face_size < 2:
        raise ValueError("--face_size must be at least 2.")
    if num_faces < 2:
        raise ValueError("--num_faces must be at least 2.")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError("--fov must be greater than 0 and less than 180.")
    assert_reference_geometry()

    pairs = find_pairs(input_dir)
    stations = load_stations(input_dir, pairs)
    scene_dir = scene_output_dir(output_dir, input_dir)
    intermediate_dir = scene_dir / "intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    view_count = len(stations) * (num_faces + 2)

    print(
        f"Splitting {len(stations)} panorama(s) into {num_faces} horizon faces "
        f"plus ceiling and floor ({view_count} views), "
        f"at {face_size}px, {fov_deg:.1f} deg FOV."
    )
    print(f"Intermediate: {intermediate_dir}")
    for station in stations:
        chain = station["scan_index"]
        chain_label = str(chain) if chain < 999999 else "none"
        print(f"{station['image_path'].name} + {station['depth_path'].name}  scan {chain_label}")
        write_faces(
            station["image_path"],
            station["depth_path"],
            intermediate_dir,
            face_size,
            fov_deg,
            num_faces,
            position=station["position"],
            heading_deg=station["heading"],
        )

    run_calibration(
        input_dir=intermediate_dir,
        output_dir=scene_dir,
        voxel_size=voxel_size,
        dense=dense,
        max_depth=max_depth,
        minibatch_size=minibatch_size,
        dino_batch=dino_batch,
        model_name=model_name,
        device=device,
        ignore_calibration_inputs=ignore_calibration_inputs,
        ignore_depth_inputs=ignore_depth_inputs,
        ignore_pose_inputs=ignore_pose_inputs,
        ignore_depth_scale_inputs=ignore_depth_scale_inputs,
        ignore_pose_scale_inputs=ignore_pose_scale_inputs,
        correct_pose=False,
        upscale=upscale,
    )
    cameras_path = scene_dir / "cameras.json"
    poses_path = scene_dir / "poses.json"
    shutil.copyfile(cameras_path, poses_path)
    print(f"Saved poses -> {poses_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split every equirectangular panorama and its depth into perspective "
            "faces in one ARKit world, then reconstruct them with "
            "calibrate_n_perspective_images."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Folder of jobdata.json, panorama images, and matching .npy depth maps.",
    )
    parser.add_argument(
        "--output",
        "-o",
        nargs="+",
        default=["output"],
        help="Output directory. The input folder name is added inside it.",
    )
    parser.add_argument(
        "--num_faces",
        type=int,
        default=10,
        help="Number of views around the horizon (default: 10). Ceiling and floor are added after these.",
    )
    parser.add_argument(
        "--face_size",
        type=int,
        default=1024,
        help="Width and height of each square face in pixels (default: 1024).",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=90.0,
        help="Horizontal and vertical field of view in degrees (default: 90).",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.01,
        help="Voxel downsampling grid size in meters (default: 0.01).",
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        default=False,
        help="Export the full dense point cloud without voxel downsampling.",
    )
    parser.add_argument(
        "--upscale",
        type=int,
        default=None,
        metavar="PIXELS",
        help="Longest side, in pixels, of the saved cloud.",
    )
    parser.add_argument(
        "--max_depth",
        type=float,
        default=50.0,
        help="Maximum depth cutoff in meters (default: 50).",
    )
    parser.add_argument(
        "--minibatch_size",
        type=int,
        default=1,
        help="Minibatch size for memory-efficient head inference (default: 1).",
    )
    parser.add_argument(
        "--dino_batch",
        type=int,
        default=None,
        help="Number of images per DINOv2 forward. Omit to encode every view at once.",
    )
    parser.add_argument(
        "--ignore_calibration_inputs",
        action="store_true",
        default=False,
        help="Do not pass K from the pose JSON.",
    )
    parser.add_argument(
        "--ignore_depth_inputs",
        action="store_true",
        default=False,
        help="Do not pass the sibling .npy depth.",
    )
    parser.add_argument(
        "--ignore_pose_inputs",
        action="store_true",
        default=False,
        help="Do not pass cameraToWorld from the pose JSON.",
    )
    parser.add_argument(
        "--ignore_depth_scale_inputs",
        action="store_true",
        default=False,
        help="Do not tell the model that the depth is metric.",
    )
    parser.add_argument(
        "--ignore_pose_scale_inputs",
        action="store_true",
        default=False,
        help="Do not tell the model that the poses are metric.",
    )
    parser.add_argument(
        "--apache",
        action="store_true",
        help="Use the Apache 2.0 checkpoint (facebook/map-anything-apache).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device ('cuda', 'cpu', or auto-detect).",
    )
    args = parser.parse_args()
    if args.dino_batch is not None and args.dino_batch < 1:
        parser.error("--dino_batch must be >= 1")
    model_name = "facebook/map-anything-apache" if args.apache else "facebook/map-anything"
    split_and_calibrate(
        input_dir=Path(join_path_args(args.input)),
        output_dir=Path(join_path_args(args.output)),
        face_size=args.face_size,
        fov_deg=args.fov,
        num_faces=args.num_faces,
        voxel_size=None if args.dense and args.upscale is None else args.voxel_size,
        dense=args.dense,
        max_depth=args.max_depth,
        minibatch_size=args.minibatch_size,
        dino_batch=args.dino_batch,
        model_name=model_name,
        device=args.device,
        upscale=args.upscale,
        ignore_calibration_inputs=args.ignore_calibration_inputs,
        ignore_depth_inputs=args.ignore_depth_inputs,
        ignore_pose_inputs=args.ignore_pose_inputs,
        ignore_depth_scale_inputs=args.ignore_depth_scale_inputs,
        ignore_pose_scale_inputs=args.ignore_pose_scale_inputs,
    )


if __name__ == "__main__":
    main()
