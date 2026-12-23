# KITTI Odometry with simulated AprilTags

[简体中文](README.zh-CN.md) · [ORB-Tag-SLAM](../README.md)

[The archive](KITTI-Tag-Overlays.zip) contains `restore.py`, tag overlays and a survey table for each sequence. Supply the original left color images from [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). The script verifies the original PNG bytes and the reconstructed pixels. Re-encoding the input images can break verification.

## Restore the sequences

Set `KITTI` to the parent of the two-digit sequence directories. Each needs `image_2/000000.png` onwards, `times.txt` and the matching `calib.txt` with the left color projection matrix `P2`.

Run from the repository root with Python 3, NumPy and OpenCV. If you already restored the sequences in the [quick start](../README.md#run-kitti-odometry), skip to [the sequence list](#sequences).

```bash
python3 -m zipfile -e KITTI-Tag-Overlays/KITTI-Tag-Overlays.zip overlays
KITTI=/path/to/dataset/sequences
python3 overlays/restore.py "$KITTI" --check
python3 overlays/restore.py "$KITTI" --full --out tagged
```

- `--check` verifies the selected sequences without writing files.
- `--full` keeps every frame for SLAM. Omitting it saves only frames with modified pixels.
- Both commands cover all ten sequences by default. To select a subset, add `--seq` followed by one or more two-digit IDs. Use a new output directory outside the input tree.

## Sequences

| Sequence | All frames | Modified frames | Tag placements |
| --- | ---: | ---: | ---: |
| 00 | 4,541 | 1,277 | 10 |
| 02 | 4,661 | 1,693 | 17 |
| 03 | 801 | 287 | 3 |
| 04 | 271 | 147 | 2 |
| 05 | 2,761 | 1,026 | 9 |
| 06 | 1,101 | 442 | 4 |
| 07 | 1,101 | 379 | 3 |
| 08 | 4,071 | 1,266 | 12 |
| 09 | 1,591 | 585 | 7 |
| 10 | 1,201 | 432 | 4 |
| **Total** | **22,100** | **7,534** | **71** |

Each `tags_local.csv` lists the corners of the 0.33 m black tag border in metres, clockwise from the top left. Modified frames include distant tags that may be too small to decode.

## Run and inspect

After building the project, run each restored sequence. The last argument sets a separate output directory for each sequence.

```bash
for dir in tagged/[0-9][0-9]; do
    ./Examples/Monocular/mono_tag --kitti "$dir" "OUT/$(basename "$dir")"
done
```

The [KITTI preset](../Examples/Monocular/mono_tag_kitti.yaml.in) uses AprilTag 36h11, 3,000 ORB features and the original timestamps. Loop closure, the height constraint and the viewer are off. The runner needs no ground truth or right camera images.

In `frame_status.csv`, select `pose_valid=1` and `surveyed_world=1` for valid online poses in the survey frame. After tag initialization, `FullTrajectory.txt` and `KeyFrameTrajectory.txt` give the final camera and keyframe poses in survey coordinates. Both use TUM format, with columns `timestamp x y z qx qy qz qw`.
