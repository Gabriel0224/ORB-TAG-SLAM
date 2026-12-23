# ORB-Tag-SLAM

[简体中文](README.zh-CN.md) · [KITTI data guide](KITTI-Tag-Overlays/README.md)

*Monocular Visual SLAM Aided by Sparsely Deployed Surveyed Planar Tags*

ORB-Tag-SLAM extends monocular [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) with surveyed AprilTags. Given the 3D coordinates of each tag’s four corners, it uses multiple views of the first tag to recover metric scale and align the map with the survey frame. It tracks natural features between tags.

**Dual-anchor correction** uses two groups of keyframes, one for each of two successive tags. The system fits camera positions to the tag corners while keeping the SLAM orientations fixed. A pose graph corrects the trajectory between the anchors. Joint bundle adjustment then refines camera poses and map points. Both corrections update the active map and tracking state online.

## Results

The paper reports the RMSE of the final absolute trajectory error (ATE) over five complete runs per sequence. ORB-Tag-SLAM is evaluated in the survey frame without alignment. The ORB-SLAM3 baseline uses loop closure and Sim(3) alignment.

| Final trajectory error | ORB-Tag-SLAM | ORB-SLAM3 |
| --- | ---: | ---: |
| KITTI with simulated tags (10 sequences) · mean ± SD | **1.68 ± 0.07 m** | 12.23 ± 1.60 m |
| Vehicle route (2.43 km, six tags) · mean ± SD | **2.13 ± 0.03 m** | 6.12 ± 0.57 m |

## Run KITTI Odometry

The [overlay package](KITTI-Tag-Overlays/KITTI-Tag-Overlays.zip) covers ten sequences (00 and 02–10), with 71 tag placements across 22,100 frames.

On Linux, install a C++17 compiler, CMake ≥ 3.13, OpenCV ≥ 4.7 with ArUco, Eigen3, Pangolin, Boost.Serialization and OpenSSL. Use a Python 3 environment for data preparation.

Download the [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) color sequences and calibration files. Set `KITTI` to the parent of the two-digit sequence directories. Each must contain `image_2/`, `times.txt` and `calib.txt`. Run from the repository root.

```bash
./build.sh
python3 -m pip install numpy opencv-python-headless
python3 -m zipfile -e KITTI-Tag-Overlays/KITTI-Tag-Overlays.zip overlays
KITTI=/path/to/dataset/sequences
python3 overlays/restore.py "$KITTI" --full --out tagged

for seq in 00 02 03 04 05 06 07 08 09 10; do
    ./Examples/Monocular/mono_tag --kitti "tagged/$seq" "OUT/$seq"
done
```

Keep `--full` for continuous tracking. The restoration script creates `tagged/`, so choose a path that does not already exist.

Each run saves the final trajectory in `OUT/<sequence>/<run>/FullTrajectory.txt` and the first estimate for each frame in `frame_status.csv` alongside it. After tag initialization, the final trajectory uses the coordinate frame of `tags_local.csv`.

The vehicle sequence is private. For your own data, adapt [mono_tag.yaml](Examples/Monocular/mono_tag.yaml) and run `./Examples/Monocular/mono_tag path/to/settings.yaml`.

## License

[GPLv3](LICENSE) · [Third-party dependencies](Dependencies.md)
