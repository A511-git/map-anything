#!/usr/bin/env python3
"""
N-view Pi3X reconstruction.

The input folder looks like this:

    9oPhlqgwrM_11.jpg
    9oPhlqgwrM_11.npy          camera-frame points, Z is depth
    9oPhlqgwrM_poses_world_opencv_rdf.json
                              intrinsicsImage and cameraToWorld per frame

By default every available signal is passed: the photo, K, the depth, and the
pose. Ignore flags turn each one off. Exported cameras stay in Pi3X's view-0
frame. Pi3X applies its own metric scale to the points and the camera
translations.

Images are named {scene_id}_{img_id}.jpg. Images from every scene in the folder
are passed together. At least two images.

Writes pointcloud.ply, cameras.json, run.json, and depths/<stem>_depth.npy (s = Z).
run.json records the flags and the inputs passed to Pi3X for that folder.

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


def _depth_for_export(depth_z, max_depth: Optional[float]) -> np.ndarray:
    depth = depth_z.detach().float().cpu().numpy().astype(np.float32)
    invalid = ~np.isfinite(depth)
    depth[invalid] = 0.0
    if max_depth is not None and max_depth > 0:
        depth[depth > max_depth] = 0.0
    return depth


PI3X_HF_ID = "yyfz233/Pi3X"


def _resize_for_pi3x(
    rgb: np.ndarray,
    target_wh: Tuple[int, int],
    depth_z: Optional[np.ndarray],
    intrinsics: Optional[np.ndarray],
):
    """Resize one photo onto the 518 grid. The image stays in [0, 1].

    Pi3X applies ImageNet mean and std itself, so this must not.
    Depth and K, when present, follow the same crop as the photo.
    """
    import torchvision.transforms.functional as tvf

    from mapanything.utils.cropping import crop_resize_if_necessary

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    depth = None
    if depth_z is not None:
        depth = np.where(np.isfinite(depth_z), depth_z, 0.0).astype(np.float32)
    k = None if intrinsics is None else np.asarray(intrinsics, dtype=np.float64)
    results = crop_resize_if_necessary(
        image=image,
        resolution=target_wh,
        depthmap=depth,
        intrinsics=k,
    )
    img = tvf.to_tensor(results[0]).float()
    index = 1
    resized_depth = None
    resized_k = None
    if depth is not None:
        resized_depth = np.asarray(results[index], dtype=np.float32)
        resized_depth = np.where(
            np.isfinite(resized_depth) & (resized_depth > 0),
            resized_depth,
            0.0,
        ).astype(np.float32)
        index += 1
    if k is not None:
        resized_k = np.asarray(results[index], dtype=np.float64)
    return img, resized_depth, resized_k


def _require_cuda(device: Optional[str]):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Pi3X inference requires CUDA.")
    if device is None:
        return torch.device("cuda")
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise RuntimeError(f"Pi3X inference requires CUDA, got device '{device}'.")
    return resolved


def _load_pi3x(ckpt: Optional[str], use_multimodal: bool, device):
    import torch
    from pi3.models.pi3x import Pi3X

    if ckpt:
        print(f"Loading Pi3X from {ckpt}")
        model = Pi3X(use_multimodal=use_multimodal).eval()
        if str(ckpt).endswith(".safetensors"):
            from safetensors.torch import load_file

            weight = load_file(str(ckpt))
        else:
            weight = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(weight, strict=False)
    else:
        print(f"Loading Pi3X ({PI3X_HF_ID})")
        model = Pi3X.from_pretrained(PI3X_HF_ID).eval()
        if not use_multimodal:
            print("No K, depth, or poses. Disabling the Pi3X multimodal branch.")
            model.disable_multimodal()
    return model.to(device)


def _point_mask(local_points, conf):
    """Sigmoid confidence above 0.1, with Pi3's depth-and-normal edge rejection."""
    import torch
    from pi3.utils.geometry import depth_normal_edge

    conf_map = conf[..., 0] if conf.shape[-1] == 1 else conf
    keep = torch.sigmoid(conf_map) > 0.1
    non_edge = ~depth_normal_edge(local_points, rtol=0.03, mask=keep)
    return keep & non_edge


def run_calibration(
    input_dir: Path,
    output_dir: Path,
    *,
    voxel_size: Optional[float] = 0.01,
    dense: bool = False,
    max_depth: Optional[float] = 50.0,
    ckpt: Optional[str] = None,
    device: Optional[str] = None,
    ignore_calibration_inputs: bool = False,
    ignore_depth_inputs: bool = False,
    ignore_pose_inputs: bool = False,
    correct_pose: bool = False,
) -> None:
    import torch
    from mapanything.utils.geometry import recover_pinhole_intrinsics_from_ray_directions

    try:
        from scripts.reconstruct_from_posed_images_v3 import export_point_cloud
    except ModuleNotFoundError:
        from reconstruct_from_posed_images_v3 import export_point_cloud

    views = discover_views(input_dir)
    if correct_pose and not ignore_pose_inputs:
        for view in views:
            if view["c2w"] is not None:
                view["c2w"] = _correct_pose_axes(view["c2w"])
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

    if ckpt is not None and not Path(ckpt).is_file():
        raise FileNotFoundError(f"Pi3X checkpoint not found: {ckpt}")

    print(f"Input: {input_dir}")
    print(
        "Model inputs: "
        f"K={'off' if ignore_calibration_inputs else 'on'}, "
        f"depth={'off' if ignore_depth_inputs else 'on'}, "
        f"poses={'off' if ignore_pose_inputs else ('corrected' if correct_pose else 'on')}"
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

    device_t = _require_cuda(device)
    print(f"Using device: {device_t}")
    use_multimodal = not (
        ignore_calibration_inputs and ignore_depth_inputs and ignore_pose_inputs
    )
    model = _load_pi3x(ckpt, use_multimodal, device_t)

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

    rgb_tensors = []
    intrinsics_tensors = []
    depth_tensors = []
    pose_tensors = []
    for view, rgb in zip(views, loaded_images):
        depth_z = None if ignore_depth_inputs else view["depth_z"]
        intrinsics = None if ignore_calibration_inputs else view["intrinsics"]
        img_t, depth_r, k_r = _resize_for_pi3x(rgb, target_wh, depth_z, intrinsics)
        if tuple(img_t.shape[-2:]) != (target_wh[1], target_wh[0]):
            raise RuntimeError(
                f"Resized {view['image_path'].name} is "
                f"{img_t.shape[-1]}x{img_t.shape[-2]}, expected "
                f"{target_wh[0]}x{target_wh[1]}."
            )
        if k_r is not None:
            expected = _input_k_at_network_resolution(
                view["intrinsics"], view["original_wh"], target_wh
            )
            if not np.allclose(expected, k_r, atol=1e-2):
                raise RuntimeError(
                    f"Intrinsics resize for {view['image_path'].name} does not match "
                    "the network crop. Refusing to scale fx, fy, cx, cy back to the photo."
                )
            intrinsics_tensors.append(torch.from_numpy(k_r.astype(np.float32)))
        if depth_r is not None:
            depth_tensors.append(torch.from_numpy(np.ascontiguousarray(depth_r)))
        if not ignore_pose_inputs:
            pose_tensors.append(torch.from_numpy(view["c2w"].astype(np.float32)))
        rgb_tensors.append(img_t)

    imgs = torch.stack(rgb_tensors, dim=0).unsqueeze(0).to(device_t)
    conditions: Dict[str, torch.Tensor] = {}
    active = torch.ones(1, len(views), dtype=torch.bool, device=device_t)
    if intrinsics_tensors:
        conditions["intrinsics"] = (
            torch.stack(intrinsics_tensors, dim=0).unsqueeze(0).to(device_t)
        )
        conditions["mask_add_ray"] = active
    if depth_tensors:
        conditions["depths"] = torch.stack(depth_tensors, dim=0).unsqueeze(0).to(device_t)
        conditions["mask_add_depth"] = active
    if pose_tensors:
        conditions["poses"] = torch.stack(pose_tensors, dim=0).unsqueeze(0).to(device_t)
        conditions["mask_add_pose"] = active

    major, _ = torch.cuda.get_device_capability(device_t)
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    print("Running Pi3X inference...")
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            results = model(imgs=imgs, **conditions)

    points = results["points"][0].float()
    local_points = results["local_points"][0].float()
    rays = results["rays"][0].float()
    pred_poses = (
        results["camera_poses"][0].detach().float().cpu().numpy().astype(np.float64)
    )
    metric_scale = float(results["metric"].float().reshape(-1)[0].detach().cpu())
    keep = _point_mask(results["local_points"].float(), results["conf"].float())[0]
    if points.shape[0] != len(views) or pred_poses.shape[0] != len(views):
        raise RuntimeError(
            f"Pi3X returned {points.shape[0]} views for {len(views)} images."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    depth_dir = output_dir / "depths"
    depth_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"View 0 '{views[0]['image_path'].name}'. "
        f"Predicted translation {pred_poses[0][:3, 3].round(4).tolist()}. "
        f"Metric scale {metric_scale:.6f}"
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

    for index, (view, c2w_np, rgb) in enumerate(zip(views, pred_poses, rgb_tensors)):
        depth_z = local_points[index, ..., 2]
        valid_mask = keep[index] & torch.isfinite(depth_z) & (depth_z > 0)
        if max_depth is not None and max_depth > 0:
            valid_mask = valid_mask & (depth_z <= max_depth)
        valid_mask = valid_mask & torch.isfinite(points[index]).all(dim=-1)

        valid_np = valid_mask.detach().cpu().numpy()
        pts_np = points[index].detach().cpu().numpy()[valid_np]
        rgb_hwc = np.transpose(rgb.numpy(), (1, 2, 0))
        rgb_np = (rgb_hwc[valid_np] * 255.0).clip(0, 255).astype(np.uint8)
        if len(pts_np) > 0:
            all_points.append(pts_np)
            all_colors.append(rgb_np)

        depth_np = _depth_for_export(depth_z, max_depth)
        depth_name = f"{view['image_path'].stem}_depth.npy"
        depth_rel = f"depths/{depth_name}"
        np.save(depth_dir / depth_name, depth_np)

        k_network = (
            recover_pinhole_intrinsics_from_ray_directions(rays[index].float())
            .detach()
            .float()
            .cpu()
            .numpy()
        )
        network_h, network_w = depth_np.shape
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
        voxel_size=voxel_size,
        dense=dense,
        verbose=True,
    )

    used = ["images"]
    if not ignore_calibration_inputs:
        used.append("K")
    if not ignore_depth_inputs:
        used.append("depth")
    if not ignore_pose_inputs:
        used.append("poses")
    comment = (
        "Passed " + ", ".join(used) + ". "
        "cameraToWorld is Pi3X's predicted view-0 pose. "
        "metricScale is already applied to the cameraToWorld translation; "
        "do not multiply the pose by metricScale again. "
        "intrinsics are recovered from the predicted rays. "
        "intrinsicsNetwork is the K used to unproject the depth map (s = Z). "
        "intrinsicsImage is that K mapped back onto the original photo."
    )
    convention = {
        "frame": "view0World",
        "cameraAxes": "opencvRDF",
        "axes": (
            "world: Pi3X view-0 frame (first camera near the origin, meters); "
            "camera: OpenCV RDF (+X right, +Y down, +Z forward)"
        ),
        "units": "meters",
        "metricScale": "already applied to the cameraToWorld translation",
        "matrixOrder": "columnMajor",
        "projection": "s [u, v, 1]^T = K [X, Y, Z]^T with s = Z",
    }
    source = {
        "input": str(input_dir),
        "model": "pi3x",
        "checkpoint": ckpt or PI3X_HF_ID,
        "intrinsics": not ignore_calibration_inputs,
        "depth": not ignore_depth_inputs,
        "poses": not ignore_pose_inputs,
        "poseAxesCorrected": bool(correct_pose and not ignore_pose_inputs),
        "maxDepthMeters": max_depth,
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
    if correct_pose:
        active_flags.append("--correct_pose")
    if dense:
        active_flags.append("--dense")
    elif voxel_size != 0.01:
        active_flags.append("--voxel_size")
    if max_depth != 50.0:
        active_flags.append("--max_depth")
    if ckpt:
        active_flags.append("--ckpt")
    if device is not None:
        active_flags.append("--device")
    run_record = {
        "input": str(input_dir),
        "output": str(output_dir),
        "model": "pi3x",
        "checkpoint": ckpt or PI3X_HF_ID,
        "deviceRequested": device,
        "device": str(device_t),
        "activeFlags": active_flags,
        "flags": {
            "ignore_calibration_inputs": ignore_calibration_inputs,
            "ignore_depth_inputs": ignore_depth_inputs,
            "ignore_pose_inputs": ignore_pose_inputs,
            "correct_pose": correct_pose,
            "dense": dense,
            "voxel_size": voxel_size,
            "max_depth": max_depth,
            "ckpt": ckpt,
            "device": device,
        },
        "passedToModel": {
            "images": True,
            "K": not ignore_calibration_inputs,
            "depth": not ignore_depth_inputs,
            "poses": not ignore_pose_inputs,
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
            "Reconstruct any number of perspective images with Pi3X. "
            "By default passes images, K, depth, and poses from the input folder. "
            "Exports Pi3X's view-0 cameras."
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
        "--max_depth",
        type=float,
        default=50.0,
        help="Maximum depth cutoff in meters (default: 50).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help=(
            "Local Pi3X checkpoint (.safetensors or a state dict). "
            f"Default: download {PI3X_HF_ID}."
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
        "--device",
        type=str,
        default=None,
        help="CUDA device (default: cuda). Pi3X does not run on CPU.",
    )
    args = parser.parse_args()
    run_calibration(
        input_dir=Path(_join_path_args(args.input)),
        output_dir=Path(_join_path_args(args.output)),
        voxel_size=None if args.dense else args.voxel_size,
        dense=args.dense,
        max_depth=args.max_depth,
        ckpt=args.ckpt,
        device=args.device,
        ignore_calibration_inputs=args.ignore_calibration_inputs,
        ignore_depth_inputs=args.ignore_depth_inputs,
        ignore_pose_inputs=args.ignore_pose_inputs,
        correct_pose=args.correct_pose,
    )


if __name__ == "__main__":
    main()
