# ORB-Tag-SLAM

[English](README.md) · [KITTI 数据说明](KITTI-Tag-Overlays/README.zh-CN.md)

*稀疏布设的实测平面标靶辅助单目视觉 SLAM*

ORB-Tag-SLAM 基于 [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)，输入为单目图像和各 AprilTag 四角的实测三维坐标。系统利用首个标靶的多帧观测恢复米制尺度，将地图对齐到测量坐标系。在标靶之间，系统依靠自然特征持续跟踪。

**双锚点修正**以相邻两个标靶各自对应的观测关键帧组为锚点。系统沿用 SLAM 估计的朝向，根据标靶四角求解相机位置，再用位姿图修正两个锚点之间的轨迹。随后，联合束调整（BA）进一步优化相机位姿和地图点。两步修正都在线更新活动地图和跟踪状态。

## 实验结果

论文统计每条序列五次完整运行的最终绝对轨迹误差（ATE RMSE）。ORB-Tag-SLAM 直接在测量坐标系下评价，不做轨迹对齐。原生 ORB-SLAM3 开启回环，轨迹经 Sim(3) 对齐后评价。

| 最终轨迹误差 | ORB-Tag-SLAM | ORB-SLAM3 |
| --- | ---: | ---: |
| KITTI 仿真标靶（10 条序列），误差均值 ± 标准差 | **1.68 ± 0.07 m** | 12.23 ± 1.60 m |
| 车载路线（2.43 km，6 个实测标靶），误差均值 ± 标准差 | **2.13 ± 0.03 m** | 6.12 ± 0.57 m |

## 运行 KITTI 里程计序列

[仿真标靶包](KITTI-Tag-Overlays/KITTI-Tag-Overlays.zip) 覆盖 00、02–10 共 10 条序列，包含 22,100 帧和 71 个标靶。

在 Linux 上安装 C++17 编译器、CMake ≥ 3.13、包含 ArUco 的 OpenCV ≥ 4.7、Eigen3、Pangolin、Boost.Serialization 和 OpenSSL。数据准备用 Python 3。

从 [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 下载彩色序列和标定文件。将 `KITTI` 设为各序列编号目录的上级目录。每条序列都应包含 `image_2/`、`times.txt` 和 `calib.txt`。在仓库根目录执行以下命令。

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

连续跟踪需要保留 `--full`。脚本会新建 `tagged/`，请确保该目录事先不存在。

结果按序列保存到 `OUT/<序列编号>/<运行时间>/`。`FullTrajectory.txt` 保存最终轨迹，`frame_status.csv` 记录每帧首次输出的位姿。标靶初始化成功后，最终轨迹采用 `tags_local.csv` 所在的测量坐标系。

自采车载序列未公开。使用自己的数据时，请参照 [mono_tag.yaml](Examples/Monocular/mono_tag.yaml) 配置参数，再运行 `./Examples/Monocular/mono_tag path/to/settings.yaml`。

## 许可证

[GPLv3](LICENSE) · [第三方依赖](Dependencies.md)
