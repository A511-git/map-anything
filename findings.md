# Pose convention, `test_results`

Input: `C:\Users\A-511\Downloads\test_results\input` (scenes `9oPhlqgwrM` and `sAHiABwkaK`, 6 photos each).

Reference that passed: `pass depth_is_not_metric no_poses\cameras.json`. The other pass (`pass no_depth no_poses`) agrees with it on relative rotation to 0.16° and 0.34°. Their camera-center layout does not agree (the baselines inside one scene are only a few centimeters, so translation direction between those cameras is noise). Cross-scene baselines are about 5–7 m and are stable.

The script reads `cameraToWorld` as column-major and passes that matrix through. Storage order is correct. The rotation is not in the same camera frame as the photo.

## What matches the passing poses

Right-multiply the stored rotation by

```
C = [[ 0, 1, 0],
     [-1, 0, 0],
     [ 0, 0, 1]]
```

`R_image = R_stored @ C`. Leave the translation (the camera center) as it is.

`C` sends image axes to the stored camera axes:

- image +X (right) was stored −Y
- image +Y (down) was stored +X
- image +Z (forward) was already stored +Z

So the stored pose is the portrait camera rolled by 90° about the optical axis. Depth does not have this problem. `9oPhlqgwrM_2.npy` reshaped to 1024×768 has X increasing left to right (−3.8 to +7.1) and Y increasing top to bottom (−9.7 to +1.1). The `.npy` is already the portrait OpenCV frame. K matches the 1440×1920 photo (principal point near (715, 963)). No EXIF orientation tag.

## Scores against the passing run

Relative pose of all 12 cameras, expressed in the first camera (`9oPhlqgwrM_2`).

| | rotation mean | rotation max | direction of the 6 cross-scene baselines |
|---|---:|---:|---:|
| stored `cameraToWorld`, as passed today | 59.9° | 97.3° | 31.6° |
| after `R @ C` | 0.96° | 2.35° | 1.80° |

Per scene, the same `C` is 0.65° and 0.82° mean rotation error. The next-best proper permutation is 34°.

Cross-scene translation length is a uniform scale, not a direction error: the passing reconstruction puts the second scene at 0.70× the stored distance (7.2 m stored, 5.0 m predicted). Within a scene the baselines are 3–20 cm and the passing runs do not reproduce them. Do not fit a scale on those.

`scripts/convert_pose_camera_axes.py` applies `C` and rewrites `cameraToWorld`, `worldFromCamera`, `worldToCamera`, and `cameraFromWorld`. Re-score:

```
python scripts/convert_pose_camera_axes.py --input <folder> --output <folder> --reference <passing cameras.json>
```

Measured on this input: before 59.9° / 31.6°, after 0.96° / 1.80°.

## Hypotheses

1. **Row-major read.** Rejected. Transposing `cameraToWorld` moves the translation onto the bottom row, so the matrix is no longer a pose. The rotation that remains is the same one fixed by `C`.
2. **Passing `worldToCamera` or the inverse.** Rejected. Mean rotation error 13–15°, and the baseline scale collapses (0.22 and 0.06).
3. **ARKit `diag(1, -1, -1)` still needed.** Rejected. The JSON already claims that conversion. Applying it again (`+X−Y−Z`) scores 41.8°.
4. **90° roll, `C` above.** Confirmed. Both scenes, and the transform between the scenes.
5. **The two scenes are unrelated worlds, so they must not be passed together.** Rejected after the roll. Cross-scene direction matches the passing run to 0.6–2.6°. They already share a frame.
6. **The pose-conditioned outputs followed the bad prior.** Confirmed. Both failing pose runs stay within 1.1° of the stored (uncorrected) rotations and 56° away from the passing run.

`fail depth_is_metric no_poses` is a different failure. Its rotations already match the passing run (1.0° and 1.8°). The roll does not explain that one.

## Every proper axis permutation

`cameraToWorld`, column-major, both scenes pooled. Only the first row is a match. `trans` is the mean direction error of every pair, including the centimeter baselines, so it is noisy. The decisive columns are `rot_mean` and `rot_max`.

| rot mean | rot max | trans dir | axes (image +X, +Y, +Z in the stored frame) |
|---:|---:|---:|---|
| 0.73 | 2.01 | 37.6 | −Y +X +Z |
| 33.93 | 70.05 | 104.5 | −Y +Z −X |
| 33.98 | 69.79 | 62.7 | −Y −Z +X |
| 35.99 | 86.00 | 85.1 | +Z +X +Y |
| 36.08 | 85.93 | 74.1 | −Z +X −Y |
| 41.84 | 73.40 | 123.8 | +X −Y −Z |
| 48.42 | 100.55 | 126.3 | −Y −X −Z |
| 50.53 | 76.42 | 98.3 | −Z −Y −X |
| 50.79 | 76.54 | 82.2 | +X −Z +Y |
| 50.90 | 80.21 | 83.7 | +Z −Y +X |
| 51.19 | 80.82 | 101.3 | +X +Z −Y |
| 51.65 | 124.80 | 116.2 | +Y +X −Z |
| 56.18 | 88.73 | 60.0 | −X −Y +Z |
| 56.64 | 90.07 | 60.6 | +X +Y +Z (what the script passes now) |
| 59.34 | 100.22 | 104.4 | −X +Z +Y |
| 59.60 | 100.78 | 76.8 | −Z +Y +X |
| 63.59 | 105.18 | 71.5 | −X −Z −Y |
| 63.73 | 105.60 | 101.8 | +Z +Y −X |
| 66.26 | 116.36 | 117.2 | −X +Y −Z |
| 66.62 | 99.58 | 100.7 | −Z −X +Y |
| 67.36 | 127.83 | 97.9 | +Y +Z +X |
| 70.32 | 105.54 | 100.5 | +Z −X −Y |
| 72.41 | 127.11 | 94.3 | +Y −Z −X |
| 81.00 | 130.12 | 78.6 | +Y −X +Z |

Reflections were searched too (48 signed permutations). The reflection twin of `C` matches the rotation angle and reverses the translation, so it is not a pose.

## What to change

Apply `C` when loading `cameraToWorld` in `scripts/calibrate_n_perspective_images.py`, before the pose is handed to the model. Do not change the depth files. The 0.70 scale gap is real but much smaller than the roll. Passing the corrected poses as metric is the next run to check. `calibrate_n_perspective_images.py` does not apply `C` yet.

## FOV, separate from the roll

The 90° roll does not change focal length. Stored `fx` already equals `fy` (about 1337–1342), and the principal point already sits on the 1440×1920 photo. Mapping that K down to the network size and back is an exact round trip (dfx = 0, dcy = 0). The FOV change in the passing `intrinsicsImage` is the model revising K, then the script scaling that revised K back onto the photo.

On all 12 views the two passing runs agree with each other to about 0.5% in focal length and under 0.6 px in the principal point. Against the stored K they share one shift:

```
fx' = 1.0448 * fx
fy' = 1.0466 * fy
cx' = cx + 6.53
cy' = cy - 1.05
```

For a 1440-wide photo that takes horizontal FOV from about 56.5° to about 54.4° (about 2.1° narrower). Vertical FOV drops about 2.5°.

One copy of that formula, the same numbers for every view and both scenes, lands within 9 px of focal length and 0.3° of horizontal FOV on both passing runs. The cx residual is at most 1.4 px.

The depth clouds do not give this K. A pinhole fit of the `.npy` points wanders from 0.80× to 1.09× the stored focal (median 0.90). Use the passing-run relation, not the depth fit.

When depth was passed as metric, the same ratio scatters from about 1.00 to 1.14. The clean 1.045 relation is what the healthy runs settle on. The pose roll and this focal scale are two corrections. Applying one does not do the other.
