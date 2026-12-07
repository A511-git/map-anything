#!/usr/bin/env python3
"""
Cut one equirectangular panorama and its depth into perspective faces, then
reconstruct them with calibrate_n_perspective_images.run_calibration.

The input folder holds matching pairs. The photo and the depth share a stem:

    uw/UwrTxNwMDP.jpg
    uw/UwrTxNwMDP.npy

The depth is metric radial distance on the same equirectangular layout. Row 0
is the top. The photo and the depth are both 2:1, and they may differ in size.

Faces are square views. The first num_faces look around the horizon, face k
at yaw k * 360/num_faces. Two more follow: the ceiling (pitch -90) and the
floor (pitch +90). Geometry follows scripts/extract_cubemap_faces.py:
pixel-center rays, the same yaw and pitch as its cubemap matrices, and a
Y-up camera-to-world pose with the panorama at the origin.

Each face is written for the calibration script:

    {output}/{input_folder}/intermediate/{stem}_{k}.jpg
    {output}/{input_folder}/intermediate/{stem}_{k}.npy          camera Z
    {output}/{input_folder}/intermediate/{stem}_poses_world_opencv_rdf.json

K comes from the face size and the field of view. It is OpenCV: the center of
pixel u is coordinate u, so the principal point is face_size/2 - 0.5. The
calibration script is not modified. It receives the images, K, the depth, and
the poses.

Usage:
    python scripts/calibrate_equirect_pano.py ^
        --input C:\\Users\\A-511\\Downloads\\jobdata\\input\\uw ^
        --output C:\\Users\\A-511\\Downloads\\jobdata\\output
"""

from __future__ import annotations

import argparse
import json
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

import numpy as np
from PIL import Image

from calibrate_n_perspective_images import run_calibration
from extract_cubemap_faces import front_rotation

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POSE_JSON_SUFFIX = "_poses_world_opencv_rdf.json"

# Camera-to-world for the panorama center. Columns are right, down, forward.
# Heading 0 looks along world -Z. World +Y is up.
FRONT_ROTATION = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# extract_cubemap_faces.LOCAL_ROTATIONS for right, back, and left.
RIGHT_90 = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)
BACK_180 = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)
LEFT_270 = np.array(
    [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)
# extract_cubemap_faces.LOCAL_ROTATIONS for up and down.
UP_PITCH = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
DOWN_PITCH = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def natural_sort_key(value: str) -> list:
    import re

    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", value)
    ]


def join_path_args(values: Any) -> str:
    if isinstance(values, list):
        return " ".join(values)
    return str(values)


def yaw_rotation(yaw_deg: float) -> np.ndarray:
    """Right-handed yaw about +Y (down). 90 degrees is the cubemap right face."""
    theta = np.deg2rad(yaw_deg)
    cos_yaw = float(np.cos(theta))
    sin_yaw = float(np.sin(theta))
    return np.array(
        [
            [cos_yaw, 0.0, sin_yaw],
            [0.0, 1.0, 0.0],
            [-sin_yaw, 0.0, cos_yaw],
        ],
        dtype=np.float64,
    )


def pitch_rotation(pitch_deg: float) -> np.ndarray:
    """Right-handed pitch about +X (right). Negative pitch looks at the ceiling."""
    pitch = np.deg2rad(pitch_deg)
    cos_pitch = float(np.cos(pitch))
    sin_pitch = float(np.sin(pitch))
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_pitch, sin_pitch],
            [0.0, -sin_pitch, cos_pitch],
        ],
        dtype=np.float64,
    )


def face_rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Face camera axes in the front frame. Columns are right, down, forward."""
    return yaw_rotation(yaw_deg) @ pitch_rotation(pitch_deg)


def face_directions(num_faces: int) -> List[Tuple[float, float, str]]:
    """Horizon views, then the ceiling, then the floor."""
    faces = [
        (index * 360.0 / num_faces, 0.0, "horizon")
        for index in range(num_faces)
    ]
    faces.append((0.0, -90.0, "ceiling"))
    faces.append((0.0, 90.0, "floor"))
    return faces


def assert_rotation(rotation: np.ndarray, label: str) -> None:
    if abs(float(np.linalg.det(rotation)) - 1.0) > 1e-6:
        raise AssertionError(f"{label}: det(R) = {np.linalg.det(rotation)} not +1")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise AssertionError(f"{label}: R is not orthonormal")


def assert_reference_geometry() -> None:
    """Lock the yaw and the OpenCV principal point to the cubemap sampler."""
    if not np.allclose(yaw_rotation(0.0), np.eye(3), atol=1e-8):
        raise AssertionError("yaw 0 is not the front face")
    if not np.allclose(yaw_rotation(90.0), RIGHT_90, atol=1e-8):
        raise AssertionError("yaw 90 is not the cubemap right face")
    if not np.allclose(yaw_rotation(180.0), BACK_180, atol=1e-8):
        raise AssertionError("yaw 180 is not the cubemap back face")
    if not np.allclose(yaw_rotation(270.0), LEFT_270, atol=1e-8):
        raise AssertionError("yaw 270 is not the cubemap left face")

    if not np.allclose(front_rotation(0.0), FRONT_ROTATION, atol=1e-8):
        raise AssertionError("heading 0 is not the panorama-center rotation")
    facing_heading = front_rotation(90.0)
    assert_rotation(facing_heading, "heading 90")
    if not np.allclose(facing_heading[:, 2], np.array([1.0, 0.0, 0.0]), atol=1e-8):
        raise AssertionError("heading 90 does not look along world +X")

    facing_right = FRONT_ROTATION @ yaw_rotation(90.0)
    assert_rotation(facing_right, "yaw 90 camera-to-world")
    if not np.allclose(facing_right[:, 2], np.array([1.0, 0.0, 0.0]), atol=1e-8):
        raise AssertionError("yaw 90 does not look along world +X")

    if not np.allclose(face_rotation(0.0, -90.0), UP_PITCH, atol=1e-8):
        raise AssertionError("pitch -90 is not the cubemap up face")
    if not np.allclose(face_rotation(0.0, 90.0), DOWN_PITCH, atol=1e-8):
        raise AssertionError("pitch +90 is not the cubemap down face")
    facing_up = FRONT_ROTATION @ face_rotation(0.0, -90.0)
    facing_down = FRONT_ROTATION @ face_rotation(0.0, 90.0)
    assert_rotation(facing_up, "ceiling camera-to-world")
    assert_rotation(facing_down, "floor camera-to-world")
    if not np.allclose(facing_up[:, 2], np.array([0.0, 1.0, 0.0]), atol=1e-8):
        raise AssertionError("the ceiling face does not look along world +Y")
    if not np.allclose(facing_down[:, 2], np.array([0.0, -1.0, 0.0]), atol=1e-8):
        raise AssertionError("the floor face does not look along world -Y")

    ray = np.array([0.0, 0.0, 1.0])
    lon = float(np.arctan2(ray[0], ray[2]))
    lat_up = float(np.arctan2(-ray[1], np.hypot(ray[0], ray[2])))
    if abs(lon) > 1e-8 or abs(lat_up) > 1e-8:
        raise AssertionError("the front optical axis is not the equirect center")

    face_size = 1024
    fov_deg = 90.0
    half = face_size / 2.0
    focal = half / np.tan(np.deg2rad(fov_deg) / 2.0)
    principal = half - 0.5
    for pixel in (0, 511, 512, 1023):
        sampled = (pixel + 0.5 - half) / focal
        opencv = (pixel - principal) / focal
        if abs(sampled - opencv) > 1e-12:
            raise AssertionError(
                f"OpenCV K does not match the sampled ray at pixel {pixel}"
            )


def intrinsics_opencv(face_size: int, fov_deg: float) -> Dict[str, float]:
    """Pinhole K in OpenCV pixel coordinates. Pixel u is centered at u."""
    half = face_size / 2.0
    focal = half / float(np.tan(np.deg2rad(fov_deg) / 2.0))
    principal = half - 0.5
    return {
        "fx": float(focal),
        "fy": float(focal),
        "cx": float(principal),
        "cy": float(principal),
    }


def column_major(rotation: np.ndarray, translation: np.ndarray) -> List[float]:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix.flatten(order="F").tolist()


def face_rays(
    face_size: int, fov_deg: float, yaw_deg: float, pitch_deg: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera rays (x, y, 1), their direction in the front frame, and R_local.

    Pixel centers are (u + 0.5, v + 0.5), matching extract_cubemap_faces.sample_face.
    """
    half = face_size / 2.0
    tan_half = float(np.tan(np.deg2rad(fov_deg) / 2.0))
    columns = ((np.arange(face_size, dtype=np.float64) + 0.5 - half) / half) * tan_half
    rows = ((np.arange(face_size, dtype=np.float64) + 0.5 - half) / half) * tan_half
    grid_x, grid_y = np.meshgrid(columns, rows)
    camera_rays = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1)
    local = face_rotation(yaw_deg, pitch_deg)
    front_rays = camera_rays @ local.T
    return camera_rays, front_rays, local


def lon_lat(front_rays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = front_rays[..., 0]
    y = front_rays[..., 1]
    z = front_rays[..., 2]
    longitude = np.arctan2(x, z)
    latitude_up = np.arctan2(-y, np.hypot(x, z))
    return longitude, latitude_up


def equirect_maps(
    longitude: np.ndarray, latitude_up: np.ndarray, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Map angles onto an equirect. Scale by W and H, then wrap x and clamp y."""
    map_x = np.mod((longitude / (2.0 * np.pi) + 0.5) * width, width)
    map_y = np.clip((0.5 - latitude_up / np.pi) * height, 0.0, height - 1.0)
    return map_x, map_y


def bilinear_rgb(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    wx = (map_x - x0).astype(np.float32)[..., None]
    wy = (map_y - y0).astype(np.float32)[..., None]
    x0 = np.mod(x0, width)
    x1 = np.mod(x0 + 1, width)
    y0 = np.clip(y0, 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    top = image[y0, x0].astype(np.float32) * (1.0 - wx) + image[y0, x1].astype(np.float32) * wx
    bot = image[y1, x0].astype(np.float32) * (1.0 - wx) + image[y1, x1].astype(np.float32) * wx
    sampled = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)


def bilinear_depth(depth: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Same wrap and clamp as the color sampler, kept in float meters."""
    height, width = depth.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    wx = (map_x - x0).astype(np.float64)
    wy = (map_y - y0).astype(np.float64)
    x0 = np.mod(x0, width)
    x1 = np.mod(x0 + 1, width)
    y0 = np.clip(y0, 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    values = depth.astype(np.float64)
    top = values[y0, x0] * (1.0 - wx) + values[y0, x1] * wx
    bot = values[y1, x0] * (1.0 - wx) + values[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def prepare_depth(array: np.ndarray, path: Path) -> np.ndarray:
    depth = np.asarray(array)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(
            f"Depth file {path.name} has shape {depth.shape}. Expected a 2D equirect."
        )
    return depth


def require_equirect(width: int, height: int, label: str) -> None:
    if height <= 0 or width != 2 * height:
        raise ValueError(f"{label} must be a 2:1 equirect, got {width}x{height}.")


def find_pairs(input_dir: Path) -> List[Tuple[Path, Path]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")
    images = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    images.sort(key=lambda path: natural_sort_key(path.name))
    if not images:
        raise FileNotFoundError(f"No panorama images in {input_dir}.")
    pairs: List[Tuple[Path, Path]] = []
    for image_path in images:
        depth_path = image_path.with_suffix(".npy")
        if not depth_path.is_file():
            raise FileNotFoundError(
                f"{image_path.name} needs a depth file named {depth_path.name}."
            )
        pairs.append((image_path, depth_path))
    return pairs


def scene_output_dir(output_dir: Path, input_dir: Path) -> Path:
    folder_name = input_dir.name
    if not folder_name or output_dir.name.lower() == folder_name.lower():
        return output_dir
    return output_dir / folder_name


def write_faces(
    image_path: Path,
    depth_path: Path,
    intermediate_dir: Path,
    face_size: int,
    fov_deg: float,
    num_faces: int,
    position: Optional[np.ndarray] = None,
    heading_deg: float = 0.0,
) -> None:
    """Cut one panorama. position and heading_deg place it in the shared world.

    Heading 0 and a zero position keep the panorama at the origin, looking
    along world -Z. The face image and its depth stay in the local face frame.
    """
    with Image.open(image_path) as image:
        equirect = np.asarray(image.convert("RGB"))
    if equirect.ndim != 3 or equirect.shape[2] != 3:
        raise ValueError(f"{image_path.name} is not an RGB image.")
    image_height, image_width = equirect.shape[:2]
    require_equirect(image_width, image_height, image_path.name)

    depth = prepare_depth(np.load(depth_path), depth_path)
    depth_height, depth_width = depth.shape
    require_equirect(depth_width, depth_height, depth_path.name)

    if position is None:
        position = np.zeros(3, dtype=np.float64)
    else:
        position = np.asarray(position, dtype=np.float64).reshape(3)
    station_rotation = front_rotation(heading_deg)

    intrinsics = intrinsics_opencv(face_size, fov_deg)
    frames: List[Dict[str, Any]] = []
    stem = image_path.stem
    print(
        f"  position [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]  "
        f"heading {heading_deg:.2f}"
    )
    for index, (yaw_deg, pitch_deg, name) in enumerate(face_directions(num_faces)):
        camera_rays, front_rays, local = face_rays(face_size, fov_deg, yaw_deg, pitch_deg)
        rotation = station_rotation @ local
        assert_rotation(rotation, f"{stem} face {index}")
        longitude, latitude_up = lon_lat(front_rays)

        color_x, color_y = equirect_maps(longitude, latitude_up, image_width, image_height)
        face_rgb = bilinear_rgb(equirect, color_x, color_y)
        face_image = intermediate_dir / f"{stem}_{index}.jpg"
        Image.fromarray(face_rgb, mode="RGB").save(face_image, quality=95)

        depth_x, depth_y = equirect_maps(longitude, latitude_up, depth_width, depth_height)
        radial = bilinear_depth(depth, depth_x, depth_y)
        rho = np.sqrt(
            camera_rays[..., 0] * camera_rays[..., 0]
            + camera_rays[..., 1] * camera_rays[..., 1]
            + 1.0
        )
        depth_z = radial / rho
        depth_z = np.nan_to_num(depth_z, nan=0.0, posinf=0.0, neginf=0.0)
        depth_z = np.where(depth_z > 0.0, depth_z, 0.0).astype(np.float32)
        np.save(intermediate_dir / f"{stem}_{index}.npy", depth_z)

        frames.append(
            {
                "index": index,
                "image": f"{index}.jpg",
                "intrinsicsImage": intrinsics,
                "cameraToWorld": column_major(rotation, position),
            }
        )
        print(f"  {face_image.name}  {name}  yaw={yaw_deg:.1f}  pitch={pitch_deg:.1f}")

    pose_path = intermediate_dir / f"{stem}{POSE_JSON_SUFFIX}"
    payload = {"frames": frames}
    with pose_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"  {pose_path.name}")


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
    scene_dir = scene_output_dir(output_dir, input_dir)
    intermediate_dir = scene_dir / "intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Splitting {len(pairs)} panorama(s) into {num_faces} horizon faces "
        f"plus ceiling and floor, at {face_size}px, {fov_deg:.1f} deg FOV."
    )
    print(f"Intermediate: {intermediate_dir}")
    for image_path, depth_path in pairs:
        print(f"{image_path.name} + {depth_path.name}")
        write_faces(
            image_path,
            depth_path,
            intermediate_dir,
            face_size,
            fov_deg,
            num_faces,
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
            "Split an equirectangular panorama and its depth into perspective "
            "faces, then reconstruct them with calibrate_n_perspective_images."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Folder of matching panorama images and .npy depth maps.",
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
