#!/usr/bin/env python3
"""Roll stored camera axes onto the portrait image frame.

The pose JSON is column-major cameraToWorld. Its translation is the camera
center and is left alone. Its rotation is right-multiplied by C so that
camera +X is image-right, +Y is image-down, and +Z is forward:

    C = [[ 0, 1, 0],
         [-1, 0, 0],
         [ 0, 0, 1]]

    R_image = R_stored @ C

That is the only proper axis permutation whose relative rotations match the
passing MapAnything runs (mean error 0.73 deg). See findings.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

# Columns are the stored-frame coordinates of image +X, +Y, +Z.
IMAGE_FROM_STORED = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

POSE_JSON_SUFFIX = "_poses_world_opencv_rdf.json"


def _mat4(values: List[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(4, 4, order="F")


def _mat4_list(matrix: np.ndarray) -> List[float]:
    return np.asarray(matrix, dtype=np.float64).reshape(4, 4).reshape(-1, order="F").tolist()


def roll_pose(camera_to_world: np.ndarray) -> np.ndarray:
    """Map a stored cameraToWorld onto the image's OpenCV camera axes."""
    rolled = np.array(camera_to_world, dtype=np.float64, copy=True)
    rolled[:3, :3] = camera_to_world[:3, :3] @ IMAGE_FROM_STORED
    return rolled


def convert_pose_payload(payload: dict) -> dict:
    converted = json.loads(json.dumps(payload))
    for frame in converted["frames"]:
        camera_to_world = roll_pose(_mat4(frame["cameraToWorld"]))
        world_to_camera = np.linalg.inv(camera_to_world)
        c2w_list = _mat4_list(camera_to_world)
        w2c_list = _mat4_list(world_to_camera)
        frame["cameraToWorld"] = c2w_list
        frame["worldFromCamera"] = c2w_list
        frame["worldToCamera"] = w2c_list
        frame["cameraFromWorld"] = w2c_list
    convention = converted.setdefault("convention", {})
    convention["cameraAxes"] = "opencvRDF"
    note = convention.get("conversion", "")
    extra = (
        "cameraToWorld rotation right-multiplied by "
        "[[0,1,0],[-1,0,0],[0,0,1]] so camera axes match the portrait image"
    )
    convention["conversion"] = (note + "; " + extra).strip("; ")
    return converted


def convert_file(src: Path, dst: Path) -> None:
    payload = json.loads(src.read_text(encoding="utf-8"))
    converted = convert_pose_payload(payload)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(converted, indent=2) + "\n", encoding="utf-8")


def _geodesic_deg(a: np.ndarray, b: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def score_against_cameras(pose_jsons: List[Path], cameras_json: Path) -> dict:
    """Relative-pose error of these JSONs against an exported cameras.json."""
    reference = {
        camera["image"]: _mat4(camera["cameraToWorld"])
        for camera in json.loads(cameras_json.read_text(encoding="utf-8"))["cameras"]
    }
    poses: Dict[str, np.ndarray] = {}
    for path in pose_jsons:
        for frame in json.loads(path.read_text(encoding="utf-8"))["frames"]:
            name = Path(str(frame["image"])).name
            if name in reference:
                poses[name] = _mat4(frame["cameraToWorld"])
    names = [name for name in reference if name in poses]
    names.sort(key=lambda name: (name.split("_")[0], int(Path(name).stem.split("_")[-1])))
    ref_name = names[0]
    rot_errors = []
    dir_errors = []
    for name in names[1:]:
        rel_in = np.linalg.inv(poses[ref_name]) @ poses[name]
        rel_ref = np.linalg.inv(reference[ref_name]) @ reference[name]
        rot_errors.append(_geodesic_deg(rel_in[:3, :3], rel_ref[:3, :3]))
        t_in = rel_in[:3, 3]
        t_ref = rel_ref[:3, 3]
        if np.linalg.norm(t_in) > 1.0 and np.linalg.norm(t_ref) > 1.0:
            cosine = float(
                np.clip(
                    np.dot(t_in, t_ref) / (np.linalg.norm(t_in) * np.linalg.norm(t_ref)),
                    -1.0,
                    1.0,
                )
            )
            dir_errors.append(float(np.degrees(np.arccos(cosine))))
    return {
        "views": len(names),
        "rot_mean_deg": float(np.mean(rot_errors)),
        "rot_max_deg": float(np.max(rot_errors)),
        "long_baseline_dir_mean_deg": float(np.mean(dir_errors)) if dir_errors else None,
        "long_baseline_pairs": len(dir_errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Pose JSON or a folder of them.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON or folder.")
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="cameras.json from a passing run. Scores the converted poses against it.",
    )
    args = parser.parse_args()

    if args.input.is_dir():
        sources = sorted(args.input.glob(f"*{POSE_JSON_SUFFIX}"))
        if not sources:
            raise FileNotFoundError(f"No *{POSE_JSON_SUFFIX} in {args.input}")
        written = []
        for src in sources:
            dst = args.output / src.name
            convert_file(src, dst)
            written.append(dst)
            print(f"Wrote {dst}")
    else:
        convert_file(args.input, args.output)
        written = [args.output]
        print(f"Wrote {args.output}")

    if args.reference is not None:
        # Score the original files and the converted files.
        originals = [args.input / path.name for path in written] if args.input.is_dir() else [args.input]
        before = score_against_cameras(originals, args.reference)
        after = score_against_cameras(written, args.reference)
        print("before", json.dumps(before))
        print("after", json.dumps(after))


if __name__ == "__main__":
    main()
