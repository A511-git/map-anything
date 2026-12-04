#!/usr/bin/env python3
"""
N-view MapAnything reconstruction.

The input folder looks like this:

    9oPhlqgwrM_11.jpg
    9oPhlqgwrM_11.npy          camera-frame points, Z is depth
    9oPhlqgwrM_poses_world_opencv_rdf.json
                              intrinsicsImage and cameraToWorld per frame

By default every available signal is passed: the photo, K, the depth, and the
pose, all in metric scale. The same ignore flags as model.infer turn each one
off. Exported cameras stay in the model's view-0 frame.

Images are named {scene_id}_{img_id}.jpg. Images from every scene in the folder
are passed together. At least two images.

Writes pointcloud.ply, cameras.json, run.json, and depths/<stem>_depth.npy (s = Z).
run.json records the flags and the inputs passed to MapAnything for that folder.

Usage:
    python scripts/calibrate_n_perspective_images.py ^
        --input C:\\Users\\A-511\\Downloads\\single_face ^
        --output output/single_face
    python scripts/calibrate_n_perspective_images.py ^
        --input C:\\Users\\A-511\\Downloads\\single_face ^
        --output output/single_face_images ^
        --ignore_calibration_inputs --ignore_depth_inputs --ignore_pose_inputs
    python scripts/calibrate_n_perspective_images.py ^
        --input C:\\Users\\A-511\\Downloads\\single_face ^
        --output output/single_face_corrected_poses ^
        --correct_pose
"""

from __future__ import annotations

import argparse
import json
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

POSE_JSON_SUFFIX = "_poses_world_opencv_rdf.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Stored camera +X/+Y are rolled 90 deg from the portrait image. Columns are
# the stored-frame coordinates of image +X, +Y, +Z. Translation is unchanged.
POSE_AXIS_CORRECTION = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def natural_sort_key(value: str) -> list:
    import re

    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", value)
    ]


def _column_major_list_to_mat4(values: List[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size != 16:
        raise ValueError(f"Expected 16 pose values, got {arr.size}")
    return arr.reshape(4, 4, order="F")


def _mat4_to_column_major_list(mat: np.ndarray) -> List[float]:
    matrix = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    return matrix.reshape(-1, order="F").tolist()


def _intrinsics_dict_to_matrix(intr: Dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            [float(intr["fx"]), 0.0, float(intr["cx"])],
            [0.0, float(intr["fy"]), float(intr["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _matrix_to_intrinsics_dict(k: np.ndarray) -> Dict[str, float]:
    matrix = np.asarray(k, dtype=np.float64).reshape(3, 3)
    return {
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
    }


def _join_path_args(values: Any) -> str:
    if isinstance(values, list):
        return " ".join(values)
    return str(values)


def _list_images(input_dir: Path) -> List[Path]:
    images = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    images.sort(key=lambda path: natural_sort_key(path.name))
    return images


def _views_from_images(images: List[Path], input_dir: Path) -> List[Dict[str, Any]]:
    if len(images) < 2:
        raise ValueError(
            f"Expected at least 2 images in {input_dir}, found {len(images)}."
        )
    return [
        _make_view(image_path, scene_id=None, frame_index=None, intrinsics=None, c2w=None)
        for image_path in images
    ]


def _correct_pose_axes(c2w: np.ndarray) -> np.ndarray:
    """Right-multiply the rotation so camera axes match the portrait image."""
    rolled = np.array(c2w, dtype=np.float64, copy=True)
    rolled[:3, :3] = c2w[:3, :3] @ POSE_AXIS_CORRECTION
    return rolled


def _depth_file(image_path: Path) -> Optional[Path]:
    path = image_path.with_suffix(".npy")
    return path if path.is_file() else None


def _make_view(
    image_path: Path,
    *,
    scene_id: Optional[str],
    frame_index: Optional[int],
    intrinsics: Optional[np.ndarray],
    c2w: Optional[np.ndarray],
) -> Dict[str, Any]:
    return {
        "image_path": image_path,
        "scene_id": scene_id,
        "frame_index": frame_index,
        "intrinsics": intrinsics,
        "c2w": c2w,
        "depth_path": _depth_file(image_path),
    }


def discover_views(input_dir: Path) -> List[Dict[str, Any]]:
    """Pair images with scene JSON intrinsics, or use the images alone when no JSON exists."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    pose_jsons: Dict[str, Path] = {}
    for path in input_dir.glob(f"*{POSE_JSON_SUFFIX}"):
        scene_id = path.name[: -len(POSE_JSON_SUFFIX)]
        if scene_id:
            pose_jsons[scene_id] = path
    if not pose_jsons:
        print(f"No *{POSE_JSON_SUFFIX} files in {input_dir}.")
        return _views_from_images(_list_images(input_dir), input_dir)

    images = _list_images(input_dir)

    scene_ids_longest_first = sorted(pose_jsons, key=len, reverse=True)
    views: List[Dict[str, Any]] = []
    for image_path in images:
        scene_id = None
        frame_index = None
        for candidate in scene_ids_longest_first:
            prefix = candidate + "_"
            if not image_path.stem.startswith(prefix):
                continue
            index_text = image_path.stem[len(prefix) :]
            if index_text.isdigit():
                scene_id = candidate
                frame_index = int(index_text)
                break
        if scene_id is None or frame_index is None:
            print(
                f"Skipping '{image_path.name}': name is not "
                f"{{sceneId}}_{{imgId}} for a pose JSON in {input_dir}."
            )
            continue

        frame = _load_frame(pose_jsons[scene_id], frame_index)
        intrinsics = frame.get("intrinsicsImage")
        intrinsics_matrix = None
        if isinstance(intrinsics, dict) and all(
            key in intrinsics for key in ("fx", "fy", "cx", "cy")
        ):
            intrinsics_matrix = _intrinsics_dict_to_matrix(intrinsics)
        c2w = None
        c2w_values = frame.get("cameraToWorld") or frame.get("worldFromCamera")
        if isinstance(c2w_values, list):
            c2w = _column_major_list_to_mat4(c2w_values)
        views.append(
            _make_view(
                image_path,
                scene_id=scene_id,
                frame_index=frame_index,
                intrinsics=intrinsics_matrix,
                c2w=c2w,
            )
        )

    if len(views) < 2:
        raise ValueError(
            f"Expected at least 2 perspective images named {{sceneId}}_{{imgId}} "
            f"in {input_dir}, found {len(views)}."
        )
    return views


def _load_frame(pose_json: Path, frame_index: int) -> dict:
    with pose_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Pose JSON has no frames: {pose_json}")

    basename = f"{frame_index}.jpg"
    for frame in frames:
        image_field = str(frame.get("image") or frame.get("image_name") or "")
        image_name = Path(image_field).name
        if image_name.lower() == basename.lower():
            return frame
    for frame in frames:
        if frame.get("index") == frame_index:
            return frame
    raise ValueError(
        f"Pose JSON {pose_json.name} has no frame whose image is '{basename}' "
        f"or whose index is {frame_index}."
    )


def shared_network_resolution(image_sizes_wh: List[Tuple[int, int]]) -> Tuple[int, int]:
    """Match preprocess_inputs fixed_mapping (resolution set 518) for these photos."""
    from mapanything.utils.image import find_closest_aspect_ratio

    aspects = [width / height for width, height in image_sizes_wh]
    average_aspect = sum(aspects) / len(aspects)
    width, height = find_closest_aspect_ratio(average_aspect, 518)
    return int(width), int(height)


def preprocess_k_geometry(
    original_wh: Tuple[int, int],
    target_wh: Tuple[int, int],
    k_input: np.ndarray,
) -> Tuple[float, np.ndarray, int, int]:
    """
    Scale and center-crop that preprocess_inputs applies to K.

    Returns scale, the rescale principal-point offset, and the integer crop
    origin (left, top) in the rescaled image.
    """
    from mapanything.utils.cropping import (
        bbox_from_intrinsics_in_out,
        camera_matrix_of_crop,
    )

    original = np.asarray(original_wh, dtype=np.float64)
    target = np.asarray(target_wh, dtype=np.float64)
    scale = float(np.max(target / original) + 1e-8)
    rescaled = np.floor(original * scale).astype(int)
    rescale_offset = 0.5 * (original * scale - rescaled)

    k_rescaled = camera_matrix_of_crop(
        np.asarray(k_input, dtype=np.float64),
        original,
        rescaled,
        scaling=scale,
    )
    k_crop_target = camera_matrix_of_crop(
        k_rescaled,
        rescaled,
        target.astype(int),
        offset_factor=0.5,
    )
    left, top, _, _ = bbox_from_intrinsics_in_out(
        k_rescaled,
        k_crop_target,
        (int(target[0]), int(target[1])),
    )
    return scale, rescale_offset, int(left), int(top)


def preprocess_image_geometry(
    original_wh: Tuple[int, int],
    target_wh: Tuple[int, int],
) -> Tuple[float, np.ndarray, int, int]:
    """Scale and centered crop that preprocess_inputs applies when no K is given."""
    original = np.asarray(original_wh, dtype=np.float64)
    target = np.asarray(target_wh, dtype=np.float64)
    scale = float(np.max(target / original) + 1e-8)
    rescaled = np.floor(original * scale).astype(int)
    rescale_offset = 0.5 * (original * scale - rescaled)
    left = int(rescaled[0] - int(target[0])) // 2
    top = int(rescaled[1] - int(target[1])) // 2
    return scale, rescale_offset, left, top


def network_intrinsics_to_original(
    k_network: np.ndarray,
    scale: float,
    rescale_offset: np.ndarray,
    crop_left: int,
    crop_top: int,
) -> np.ndarray:
    """Map a network-resolution K back onto the original photo pixels."""
    k = np.array(k_network, dtype=np.float64, copy=True)
    k[0, 2] += crop_left
    k[1, 2] += crop_top
    # Inverse of camera_matrix_of_crop's rescale (OpenCV -> Colmap -> scale -> offset).
    k[0, 2] += 0.5
    k[1, 2] += 0.5
    k[0, 2] += float(rescale_offset[0])
    k[1, 2] += float(rescale_offset[1])
    k[:2, :] /= scale
    k[0, 2] -= 0.5
    k[1, 2] -= 0.5
    return k


def _input_k_at_network_resolution(
    k_input: np.ndarray,
    original_wh: Tuple[int, int],
    target_wh: Tuple[int, int],
) -> np.ndarray:
    """K after the same rescale and center crop, used to check the mapping."""
    from mapanything.utils.cropping import camera_matrix_of_crop

    scale, _, crop_left, crop_top = preprocess_k_geometry(
        original_wh, target_wh, k_input
    )
    original = np.asarray(original_wh, dtype=np.float64)
    rescaled = np.floor(original * scale).astype(int)
    k = camera_matrix_of_crop(
        np.asarray(k_input, dtype=np.float64),
        original,
        rescaled,
        scaling=scale,
    )
    k = np.array(k, dtype=np.float64, copy=True)
    k[0, 2] -= crop_left
    k[1, 2] -= crop_top
    return k


def load_depth_z(path: Path, image_hw: Tuple[int, int]) -> np.ndarray:
    """Camera Z for one photo, shaped (H, W) to match that photo.

    The sibling .npy is either an (H, W) depth map, an (H, W, 3) camera-frame
    point map, or the same point map flattened to (H*W, 3). A coarser grid with
    the photo's aspect is bilinearly resized up to the photo.
    """
    import torch
    import torch.nn.functional as F

    arr = np.asarray(np.load(path))
    image_h, image_w = image_hw
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[-1] == 3:
        z = arr[..., 2]
    elif arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] != image_h:
        count = arr.shape[0]
        aspect = image_w / image_h
        grid_h = int(round(np.sqrt(count / aspect)))
        if grid_h <= 0 or count % grid_h != 0:
            raise ValueError(
                f"Depth file {path.name} has {count} points, which do not form a "
                f"grid matching the {image_w}x{image_h} photo."
            )
        grid_w = count // grid_h
        if abs((grid_w / grid_h) - aspect) > 0.02:
            raise ValueError(
                f"Depth file {path.name} grid {grid_w}x{grid_h} does not match "
                f"the {image_w}x{image_h} photo."
            )
        z = arr.reshape(grid_h, grid_w, 3)[..., 2]
    elif arr.ndim == 2:
        z = arr
    else:
        raise ValueError(
            f"Depth file {path.name} has shape {arr.shape}. "
            "Expected (H, W) depth or (H, W, 3) / (H*W, 3) camera points."
        )
    z = z.astype(np.float32)
    if z.shape == (image_h, image_w):
        return np.ascontiguousarray(z)
    resized = F.interpolate(
        torch.from_numpy(z)[None, None],
        size=(image_h, image_w),
        mode="bilinear",
        align_corners=False,
    )
    return np.ascontiguousarray(resized[0, 0].numpy(), dtype=np.float32)


def _missing_names(views: List[Dict[str, Any]], key: str) -> List[str]:
    return [view["image_path"].name for view in views if view[key] is None]


def _metric_scale(pred: dict) -> float:
    value = pred["metric_scaling_factor"]
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    scales = np.asarray(value, dtype=np.float64).reshape(-1)
    return float(scales[0])


def _voxel_keep_mask(points, valid, voxel_size: Optional[float]):
    """Keep one pixel per 3D voxel. points is (H, W, 3) and valid is (H, W)."""
    import torch

    if voxel_size is None or voxel_size <= 0 or not bool(valid.any()):
        return valid
    valid_np = valid.detach().cpu().numpy()
    pts = points.detach().cpu().numpy()[valid_np]
    coords = np.floor(pts / float(voxel_size)).astype(np.int32)
    coords_view = np.ascontiguousarray(coords).view(
        np.dtype((np.void, coords.dtype.itemsize * 3))
    )
    _, unique_indices = np.unique(coords_view, return_index=True)
    flat = np.flatnonzero(valid_np.reshape(-1))
    kept_flat = np.zeros(valid_np.size, dtype=bool)
    kept_flat[flat[unique_indices]] = True
    return torch.from_numpy(kept_flat.reshape(valid_np.shape)).to(device=valid.device)


def _longest_side_wh(original_wh: Tuple[int, int], longest: int) -> Tuple[int, int]:
    """Width and height with the same aspect as the photo and this longest side."""
    original_w, original_h = original_wh
    longest = int(longest)
    if original_w >= original_h:
        out_w = longest
        out_h = max(2, int(round(original_h * longest / original_w)))
    else:
        out_h = longest
        out_w = max(2, int(round(original_w * longest / original_h)))
    return out_w, out_h


def _scale_intrinsics(k: np.ndarray, src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> np.ndarray:
    """Scale a K from one image size to another of the same framing."""
    scaled = np.array(k, dtype=np.float64, copy=True)
    scaled[0, :] *= dst_wh[0] / float(src_wh[0])
    scaled[1, :] *= dst_wh[1] / float(src_wh[1])
    return scaled


def _colors_at_output(rgb: np.ndarray, valid_np: np.ndarray, original_wh, output_wh) -> np.ndarray:
    """Photo colors for valid pixels of a resized full-frame grid."""
    rows, cols = np.nonzero(valid_np)
    original_w, original_h = original_wh
    output_w, output_h = output_wh
    src_x = np.clip(
        np.rint((cols + 0.5) * original_w / output_w - 0.5), 0, original_w - 1
    ).astype(np.int32)
    src_y = np.clip(
        np.rint((rows + 0.5) * original_h / output_h - 0.5), 0, original_h - 1
    ).astype(np.int32)
    return rgb[src_y, src_x]


def _bicubic_from_voxel_points(
    depth_z,
    kept,
    original_wh: Tuple[int, int],
    output_wh: Tuple[int, int],
    scale: float,
    rescale_offset: np.ndarray,
    crop_left: int,
    crop_top: int,
):
    """Bin the voxel survivors, then bicubic-upsample that grid to output_wh."""
    import cv2
    import torch
    import torch.nn.functional as F

    original_w, original_h = original_wh
    output_w, output_h = output_wh
    net_h, net_w = depth_z.shape[-2:]
    device = depth_z.device
    ys, xs = torch.nonzero(kept, as_tuple=True)
    if ys.numel() == 0:
        empty = torch.zeros((output_h, output_w), device=device, dtype=torch.float32)
        return empty, torch.zeros_like(empty, dtype=torch.bool)

    depth_kept = depth_z[ys, xs].detach().float().cpu().numpy()
    u_orig = (
        (xs.detach().float().cpu().numpy() + crop_left + float(rescale_offset[0]) + 0.5)
        / scale
        - 0.5
    )
    v_orig = (
        (ys.detach().float().cpu().numpy() + crop_top + float(rescale_offset[1]) + 0.5)
        / scale
        - 0.5
    )
    count = int(depth_kept.shape[0])
    aspect = original_w / float(original_h)
    coarse_w = max(2, int(round(np.sqrt(count * aspect))))
    coarse_h = max(2, int(round(count / coarse_w)))
    bin_x = np.clip((u_orig / original_w * coarse_w).astype(np.int32), 0, coarse_w - 1)
    bin_y = np.clip((v_orig / original_h * coarse_h).astype(np.int32), 0, coarse_h - 1)
    accum = np.zeros((coarse_h, coarse_w), dtype=np.float64)
    hits = np.zeros((coarse_h, coarse_w), dtype=np.int32)
    np.add.at(accum, (bin_y, bin_x), depth_kept)
    np.add.at(hits, (bin_y, bin_x), 1)
    occupied = hits > 0
    coarse = np.zeros((coarse_h, coarse_w), dtype=np.float32)
    coarse[occupied] = (accum[occupied] / hits[occupied]).astype(np.float32)
    if (~occupied).any() and occupied.any():
        inv = np.where(occupied, 0, 1).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(
            inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        occ_y, occ_x = np.nonzero(occupied)
        lut = np.zeros(int(labels.max()) + 1, dtype=np.float32)
        lut[labels[occ_y, occ_x]] = coarse[occ_y, occ_x]
        coarse = lut[labels]

    up_depth = F.interpolate(
        torch.from_numpy(np.ascontiguousarray(coarse))[None, None],
        size=(output_h, output_w),
        mode="bicubic" if count >= 4 else "nearest",
        align_corners=False,
    )[0, 0].to(device=device)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(output_h, device=device, dtype=torch.float32),
        torch.arange(output_w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    u_orig = (grid_x + 0.5) * (original_w / float(output_w)) - 0.5
    v_orig = (grid_y + 0.5) * (original_h / float(output_h)) - 0.5
    u_net = (u_orig + 0.5) * scale - 0.5 - float(rescale_offset[0]) - crop_left
    v_net = (v_orig + 0.5) * scale - 0.5 - float(rescale_offset[1]) - crop_top
    inside = (u_net >= 0) & (u_net <= net_w - 1) & (v_net >= 0) & (v_net <= net_h - 1)
    up_mask = inside & torch.isfinite(up_depth) & (up_depth > 0)
    up_depth = torch.where(up_mask, up_depth, torch.zeros_like(up_depth))
    return up_depth, up_mask


def _depth_for_export(depth_z, max_depth: Optional[float]) -> np.ndarray:
    depth = depth_z.detach().float().cpu().numpy().astype(np.float32)
    invalid = ~np.isfinite(depth)
    depth[invalid] = 0.0
    if max_depth is not None and max_depth > 0:
        depth[depth > max_depth] = 0.0
    return depth


def run_calibration(
    input_dir: Path,
    output_dir: Path,
    *,
    voxel_size: Optional[float] = 0.01,
    dense: bool = False,
    max_depth: Optional[float] = 50.0,
    minibatch_size: int = 1,
    dino_batch: Optional[int] = None,
    model_name: str = "facebook/map-anything",
    device: Optional[str] = None,
    ignore_calibration_inputs: bool = False,
    ignore_depth_inputs: bool = False,
    ignore_pose_inputs: bool = False,
    ignore_depth_scale_inputs: bool = False,
    ignore_pose_scale_inputs: bool = False,
    correct_pose: bool = False,
    upscale: Optional[int] = None,
) -> None:
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.device import get_device
    from mapanything.utils.geometry import depthmap_to_world_frame
    from mapanything.utils.image import preprocess_inputs

    try:
        from scripts.reconstruct_from_posed_images_v3 import export_point_cloud
    except ModuleNotFoundError:
        from reconstruct_from_posed_images_v3 import export_point_cloud

    views = discover_views(input_dir)
    if correct_pose and not ignore_pose_inputs:
        for view in views:
            if view["c2w"] is not None:
                view["c2w"] = _correct_pose_axes(view["c2w"])
    if upscale is not None and upscale < 2:
        raise ValueError("--upscale is the longest side in pixels and must be at least 2.")
    if not ignore_depth_inputs and ignore_calibration_inputs:
        raise ValueError(
            "Depth input requires intrinsics. "
            "Leave calibration on, or pass --ignore_depth_inputs."
        )
    if not ignore_calibration_inputs:
        missing = _missing_names(views, "intrinsics")
        if missing:
            raise FileNotFoundError(
                "Intrinsics missing for "
                + ", ".join(missing)
                + ". Pass --ignore_calibration_inputs to run without K."
            )
    if not ignore_pose_inputs:
        missing = _missing_names(views, "c2w")
        if missing:
            raise FileNotFoundError(
                "Poses missing for "
                + ", ".join(missing)
                + ". Pass --ignore_pose_inputs to run without poses."
            )
    if not ignore_depth_inputs:
        missing = _missing_names(views, "depth_path")
        if missing:
            raise FileNotFoundError(
                "Depth .npy missing for "
                + ", ".join(missing)
                + ". Pass --ignore_depth_inputs to run without depth."
            )

    print(f"Input: {input_dir}")
    print(
        "Model inputs: "
        f"K={'off' if ignore_calibration_inputs else 'on'}, "
        f"depth={'off' if ignore_depth_inputs else 'on'}, "
        f"poses={'off' if ignore_pose_inputs else ('corrected' if correct_pose else 'on')}, "
        f"depth scale={'off' if ignore_depth_scale_inputs else 'on'}, "
        f"pose scale={'off' if ignore_pose_scale_inputs else 'on'}"
    )
    print(f"Paired {len(views)} perspective images:")
    for view in views:
        if view["intrinsics"] is None:
            k_note = "K=missing"
        else:
            k = view["intrinsics"]
            k_note = f"K=({k[0, 0]:.1f}, {k[1, 1]:.1f}, {k[0, 2]:.1f}, {k[1, 2]:.1f})"
        scene = view["scene_id"] if view["scene_id"] is not None else "-"
        frame = view["frame_index"] if view["frame_index"] is not None else "-"
        pose_note = "pose=yes" if view["c2w"] is not None else "pose=missing"
        depth_note = "depth=yes" if view["depth_path"] is not None else "depth=missing"
        print(
            f"  {view['image_path'].name}  scene={scene}  "
            f"frame={frame}  {k_note}  {pose_note}  {depth_note}"
        )

    device_requested = device
    if device is None:
        device = get_device()
    print(f"Using device: {device}")
    print(f"Loading MapAnything ({model_name})")
    model = MapAnything.from_pretrained(model_name).to(device)
    model.eval()

    loaded_images: List[np.ndarray] = []
    image_sizes: List[Tuple[int, int]] = []
    for view in views:
        with Image.open(view["image_path"]) as img:
            rgb = np.array(img.convert("RGB"), copy=True)
        loaded_images.append(rgb)
        height, width = rgb.shape[:2]
        image_sizes.append((width, height))
        view["original_wh"] = (width, height)
        if not ignore_depth_inputs:
            view["depth_z"] = load_depth_z(view["depth_path"], (height, width))

    target_wh = shared_network_resolution(image_sizes)
    print(f"Preprocessing to {target_wh[0]}x{target_wh[1]} (W x H)")

    raw_views = []
    for view, rgb in zip(views, loaded_images):
        view_dict: Dict[str, Any] = {"img": torch.from_numpy(rgb)}
        if not ignore_calibration_inputs:
            view_dict["intrinsics"] = torch.from_numpy(
                view["intrinsics"].astype(np.float32)
            )
        if not ignore_depth_inputs:
            view_dict["depth_z"] = torch.from_numpy(view["depth_z"])
        if not ignore_pose_inputs:
            view_dict["camera_poses"] = torch.from_numpy(view["c2w"].astype(np.float32))
        if not ignore_depth_inputs or not ignore_pose_inputs:
            view_dict["is_metric_scale"] = torch.tensor([True])
        raw_views.append(view_dict)
    processed_views = preprocess_inputs(raw_views, verbose=False)

    if not ignore_calibration_inputs:
        for view, processed in zip(views, processed_views):
            expected = _input_k_at_network_resolution(
                view["intrinsics"], view["original_wh"], target_wh
            )
            got = processed["intrinsics"][0].detach().cpu().numpy()
            if not np.allclose(expected, got, atol=1e-2):
                raise RuntimeError(
                    f"Intrinsics resize for {view['image_path'].name} does not match "
                    "preprocess_inputs. Refusing to scale fx, fy, cx, cy back to the photo."
                )

    if dino_batch is None:
        dino_note = "all views at once"
    else:
        dino_note = str(dino_batch)
    print(f"Running MapAnything inference... (dino_batch={dino_note})")
    with torch.inference_mode():
        outputs = model.infer(
            processed_views,
            memory_efficient_inference=True,
            minibatch_size=minibatch_size,
            dino_batch=dino_batch,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=True,
            mask_edges=True,
            ignore_calibration_inputs=ignore_calibration_inputs,
            ignore_depth_inputs=ignore_depth_inputs,
            ignore_pose_inputs=ignore_pose_inputs,
            ignore_depth_scale_inputs=ignore_depth_scale_inputs,
            ignore_pose_scale_inputs=ignore_pose_scale_inputs,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    depth_dir = output_dir / "depths"
    depth_dir.mkdir(parents=True, exist_ok=True)

    pred_poses = np.stack(
        [
            pred["camera_poses"][0].detach().float().cpu().numpy()
            for pred in outputs
        ],
        axis=0,
    ).astype(np.float64)
    metric_scales = [_metric_scale(pred) for pred in outputs]
    print(
        f"View 0 '{views[0]['image_path'].name}'. "
        f"Predicted translation {pred_poses[0][:3, 3].round(4).tolist()}. "
        f"Metric scale {metric_scales[0]:.6f}"
    )
    for view, pose in zip(views, pred_poses):
        center = pose[:3, 3]
        print(
            f"  {view['image_path'].name}: "
            f"xyz=({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})"
        )

    all_points: List[np.ndarray] = []
    all_colors: List[np.ndarray] = []
    camera_records: List[Dict[str, Any]] = []

    for view, pred, c2w_np, metric_scale, rgb_original in zip(
        views, outputs, pred_poses, metric_scales, loaded_images
    ):
        depth_z = pred["depth_z"][0].squeeze(-1)
        intrinsics_view = pred["intrinsics"][0]
        mask = pred["mask"][0].squeeze(-1).bool()
        img_no_norm = pred["img_no_norm"][0]
        k_network = intrinsics_view.detach().float().cpu().numpy()
        network_h, network_w = int(depth_z.shape[-2]), int(depth_z.shape[-1])
        if (network_w, network_h) != target_wh:
            raise RuntimeError(
                f"Predicted depth for {view['image_path'].name} is "
                f"{network_w}x{network_h}, expected network size {target_wh[0]}x{target_wh[1]}."
            )
        if not ignore_calibration_inputs:
            scale, rescale_offset, crop_left, crop_top = preprocess_k_geometry(
                view["original_wh"], target_wh, view["intrinsics"]
            )
        else:
            scale, rescale_offset, crop_left, crop_top = preprocess_image_geometry(
                view["original_wh"], target_wh
            )
        k_original = network_intrinsics_to_original(
            k_network, scale, rescale_offset, crop_left, crop_top
        )

        c2w = torch.from_numpy(c2w_np.astype(np.float32)).to(
            device=depth_z.device, dtype=depth_z.dtype
        )
        pts_net, valid_depth = depthmap_to_world_frame(depth_z, intrinsics_view, c2w)
        valid_mask = mask & valid_depth
        if max_depth is not None and max_depth > 0:
            valid_mask = valid_mask & (depth_z <= max_depth)
        output_wh = None
        k_cloud = k_original
        if upscale is not None:
            output_wh = _longest_side_wh(view["original_wh"], upscale)
            kept = _voxel_keep_mask(pts_net, valid_mask, voxel_size)
            print(
                f"  {view['image_path'].name}: voxel kept "
                f"{int(kept.sum().item()):,} of {int(valid_mask.sum().item()):,} points, "
                f"upscale {output_wh[0]}x{output_wh[1]}"
            )
            depth_for_cloud, mask_for_cloud = _bicubic_from_voxel_points(
                depth_z,
                kept,
                view["original_wh"],
                output_wh,
                scale,
                rescale_offset,
                crop_left,
                crop_top,
            )
            k_cloud = _scale_intrinsics(k_original, view["original_wh"], output_wh)
            k_for_cloud = torch.from_numpy(k_cloud.astype(np.float32)).to(
                device=depth_z.device, dtype=depth_z.dtype
            )
            pts3d, valid_depth = depthmap_to_world_frame(
                depth_for_cloud, k_for_cloud, c2w
            )
            valid_mask = mask_for_cloud & valid_depth
            if max_depth is not None and max_depth > 0:
                valid_mask = valid_mask & (depth_for_cloud <= max_depth)
            pts_for_export = pts3d
        else:
            pts_for_export = pts_net

        valid_np = valid_mask.detach().cpu().numpy()
        pts_np = pts_for_export.detach().cpu().numpy()[valid_np]
        if upscale is not None:
            rgb_np = _colors_at_output(
                rgb_original, valid_np, view["original_wh"], output_wh
            )
        else:
            rgb_np = (img_no_norm.detach().cpu().numpy()[valid_np] * 255.0).clip(
                0, 255
            ).astype(np.uint8)
        if len(pts_np) > 0:
            all_points.append(pts_np)
            all_colors.append(rgb_np)

        depth_np = _depth_for_export(depth_z, max_depth)
        depth_name = f"{view['image_path'].stem}_depth.npy"
        depth_rel = f"depths/{depth_name}"
        np.save(depth_dir / depth_name, depth_np)

        original_w, original_h = view["original_wh"]
        center = c2w_np[:3, 3]
        w2c = np.linalg.inv(c2w_np)
        network_intr = _matrix_to_intrinsics_dict(k_network)
        original_intr = _matrix_to_intrinsics_dict(k_original)

        camera_records.append(
            {
                "image": view["image_path"].name,
                "scene": view["scene_id"],
                "frameIndex": view["frame_index"],
                "metricScale": metric_scale,
                "networkImage": {"width": int(network_w), "height": int(network_h)},
                "originalImage": {"width": int(original_w), "height": int(original_h)},
                "intrinsicsNetwork": {
                    **network_intr,
                    "width": int(network_w),
                    "height": int(network_h),
                    "K": np.asarray(k_network, dtype=np.float64).tolist(),
                },
                "intrinsicsImage": {
                    **original_intr,
                    "width": int(original_w),
                    "height": int(original_h),
                    "K": np.asarray(k_original, dtype=np.float64).tolist(),
                },
                "position": {
                    "x": float(center[0]),
                    "y": float(center[1]),
                    "z": float(center[2]),
                },
                "cameraToWorld": _mat4_to_column_major_list(c2w_np),
                "worldToCamera": _mat4_to_column_major_list(w2c),
                "depth": depth_rel,
                "pointCloud": (
                    f"voxelThenBicubic{upscale}" if upscale is not None else "network"
                ),
                "pointCloudImage": (
                    {
                        "width": int(output_wh[0]),
                        "height": int(output_wh[1]),
                        "K": np.asarray(k_cloud, dtype=np.float64).tolist(),
                    }
                    if output_wh is not None
                    else {"width": int(network_w), "height": int(network_h)}
                ),
            }
        )
        print(
            f"  {view['image_path'].name}: "
            f"{len(pts_np):,} points, "
            f"network K fx={network_intr['fx']:.2f} fy={network_intr['fy']:.2f} "
            f"cx={network_intr['cx']:.2f} cy={network_intr['cy']:.2f}, "
            f"image K fx={original_intr['fx']:.2f} fy={original_intr['fy']:.2f} "
            f"cx={original_intr['cx']:.2f} cy={original_intr['cy']:.2f}, "
            f"scale={metric_scale:.6f}"
        )

    if not all_points:
        raise RuntimeError("No valid 3D points produced for the input images.")

    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    print(f"\n[Complete] Total raw 3D points: {len(points):,}")

    ply_path = output_dir / "pointcloud.ply"
    export_point_cloud(
        output_path=str(ply_path),
        points=points,
        colors=colors,
        voxel_size=None if upscale is not None else voxel_size,
        dense=dense or upscale is not None,
        verbose=True,
    )

    used = ["images"]
    if not ignore_calibration_inputs:
        used.append("K")
    if not ignore_depth_inputs:
        used.append("depth")
    if not ignore_pose_inputs:
        used.append("poses")
    if not ignore_depth_scale_inputs:
        used.append("metric depth scale")
    if not ignore_pose_scale_inputs:
        used.append("metric pose scale")
    if upscale is not None:
        cloud_note = (
            "The point cloud keeps one sample per voxel, bicubic-upsamples those "
            f"samples to a {upscale}px longest side, and unprojects them with a K "
            "scaled from intrinsicsImage to that grid. "
        )
    else:
        cloud_note = "The point cloud is unprojected at network resolution. "
    comment = (
        "Passed " + ", ".join(used) + ". "
        "cameraToWorld is the model's predicted view-0 pose. "
        "metricScale is already applied to the cameraToWorld translation; "
        "do not multiply the pose by metricScale again. "
        "intrinsics are the model outputs. "
        "intrinsicsNetwork is the K for the saved depth map (s = Z). "
        "intrinsicsImage is that K mapped back onto the original photo. "
        + cloud_note
    )
    convention = {
        "frame": "view0World",
        "cameraAxes": "opencvRDF",
        "axes": (
            "world: MapAnything view-0 frame (first camera near the origin, meters); "
            "camera: OpenCV RDF (+X right, +Y down, +Z forward)"
        ),
        "units": "meters",
        "metricScale": "already applied to the cameraToWorld translation",
        "matrixOrder": "columnMajor",
        "projection": "s [u, v, 1]^T = K [X, Y, Z]^T with s = Z",
    }
    source = {
        "input": str(input_dir),
        "intrinsics": not ignore_calibration_inputs,
        "depth": not ignore_depth_inputs,
        "poses": not ignore_pose_inputs,
        "poseAxesCorrected": bool(correct_pose and not ignore_pose_inputs),
        "depthScale": not ignore_depth_scale_inputs,
        "poseScale": not ignore_pose_scale_inputs,
        "maxDepthMeters": max_depth,
        "upscale": upscale,
    }
    cameras_payload = {
        "comment": comment,
        "convention": convention,
        "source": source,
        "cameras": camera_records,
    }
    cameras_path = output_dir / "cameras.json"
    with cameras_path.open("w", encoding="utf-8") as handle:
        json.dump(cameras_payload, handle, indent=2)
        handle.write("\n")
    print(f"Saved cameras -> {cameras_path}")

    active_flags = []
    if ignore_calibration_inputs:
        active_flags.append("--ignore_calibration_inputs")
    if ignore_depth_inputs:
        active_flags.append("--ignore_depth_inputs")
    if ignore_pose_inputs:
        active_flags.append("--ignore_pose_inputs")
    if ignore_depth_scale_inputs:
        active_flags.append("--ignore_depth_scale_inputs")
    if ignore_pose_scale_inputs:
        active_flags.append("--ignore_pose_scale_inputs")
    if correct_pose:
        active_flags.append("--correct_pose")
    if dense:
        active_flags.append("--dense")
    elif voxel_size != 0.01:
        active_flags.append("--voxel_size")
    if max_depth != 50.0:
        active_flags.append("--max_depth")
    if minibatch_size != 1:
        active_flags.append("--minibatch_size")
    if dino_batch is not None:
        active_flags.append("--dino_batch")
    if model_name != "facebook/map-anything":
        active_flags.append("--apache")
    if device_requested is not None:
        active_flags.append("--device")
    if upscale is not None:
        active_flags.append("--upscale")
    run_record = {
        "input": str(input_dir),
        "output": str(output_dir),
        "model": "mapanything",
        "checkpoint": model_name,
        "deviceRequested": device_requested,
        "device": str(device),
        "activeFlags": active_flags,
        "flags": {
            "ignore_calibration_inputs": ignore_calibration_inputs,
            "ignore_depth_inputs": ignore_depth_inputs,
            "ignore_pose_inputs": ignore_pose_inputs,
            "ignore_depth_scale_inputs": ignore_depth_scale_inputs,
            "ignore_pose_scale_inputs": ignore_pose_scale_inputs,
            "correct_pose": correct_pose,
            "dense": dense,
            "voxel_size": voxel_size,
            "max_depth": max_depth,
            "minibatch_size": minibatch_size,
            "dino_batch": dino_batch,
            "apache": model_name != "facebook/map-anything",
            "device": device_requested,
            "upscale": upscale,
        },
        "passedToModel": {
            "images": True,
            "K": not ignore_calibration_inputs,
            "depth": not ignore_depth_inputs,
            "poses": not ignore_pose_inputs,
            "depthScale": not ignore_depth_scale_inputs,
            "poseScale": not ignore_pose_scale_inputs,
            "poseAxesCorrected": bool(correct_pose and not ignore_pose_inputs),
        },
    }
    run_path = output_dir / "run.json"
    with run_path.open("w", encoding="utf-8") as handle:
        json.dump(run_record, handle, indent=2)
        handle.write("\n")
    print(f"Saved run -> {run_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct any number of perspective images with MapAnything. "
            "By default passes images, K, depth, and poses from the input folder. "
            "Exports the model's view-0 cameras."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help=(
            "Folder of {scene_id}_{img_id} images, matching .npy depth, and "
            "*_poses_world_opencv_rdf.json. At least two images."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        nargs="+",
        default=["output/single_face_calibrated"],
        help="Output directory (default: output/single_face_calibrated).",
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
        help=(
            "Longest side, in pixels, of the saved cloud. Voxel-downsample first, "
            "then bicubic-upsample the remaining points to this size "
            "(example: --upscale 512). Omit to keep the network resolution."
        ),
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
        help=(
            "Number of images per DINOv2 forward. "
            "Omit to encode every view at once. "
            "Does not chunk the multi-view transformer."
        ),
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
        "--correct_pose",
        action="store_true",
        default=False,
        help=(
            "Roll cameraToWorld so +X is image-right and +Y is image-down. "
            "The camera center stays. Intrinsics and field of view are not changed."
        ),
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
    run_calibration(
        input_dir=Path(_join_path_args(args.input)),
        output_dir=Path(_join_path_args(args.output)),
        voxel_size=None if args.dense and args.upscale is None else args.voxel_size,
        dense=args.dense,
        max_depth=args.max_depth,
        minibatch_size=args.minibatch_size,
        dino_batch=args.dino_batch,
        model_name=model_name,
        device=args.device,
        ignore_calibration_inputs=args.ignore_calibration_inputs,
        ignore_depth_inputs=args.ignore_depth_inputs,
        ignore_pose_inputs=args.ignore_pose_inputs,
        correct_pose=args.correct_pose,
        ignore_depth_scale_inputs=args.ignore_depth_scale_inputs,
        ignore_pose_scale_inputs=args.ignore_pose_scale_inputs,
        upscale=args.upscale,
    )


if __name__ == "__main__":
    main()
