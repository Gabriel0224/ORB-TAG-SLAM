# KITTI 里程计序列与仿真 AprilTag

[English](README.md) · [ORB-Tag-SLAM](../README.zh-CN.md)

[压缩包](KITTI-Tag-Overlays.zip)包含还原脚本 `restore.py`、仿真标靶图层和各序列的标靶坐标表。请自行准备 [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 的左目彩色原图。脚本会核验原始 PNG 文件和还原后的像素，重新编码原图可能导致核验失败。

## 还原序列

将 `KITTI` 设为两位序列编号目录的上级目录。每条序列都需要从 `image_2/000000.png` 开始的完整原图、`times.txt` 和同序列的 `calib.txt`。标定文件应包含左目彩色相机的投影矩阵 `P2`。

在配有 NumPy 和 OpenCV 的 Python 3 环境中，从仓库根目录执行以下命令。如果已按[快速入门](../README.zh-CN.md#运行-kitti-里程计序列)还原序列，可直接查看[序列清单](#序列清单)。

```bash
python3 -m zipfile -e KITTI-Tag-Overlays/KITTI-Tag-Overlays.zip overlays
KITTI=/path/to/dataset/sequences
python3 overlays/restore.py "$KITTI" --check
python3 overlays/restore.py "$KITTI" --full --out tagged
```

- `--check` 只核验选定序列，不写入文件。
- `--full` 保留 SLAM 连续跟踪需要的全部帧。省略时只保存像素有变化的帧。
- 核验和还原默认覆盖全部十条序列。如需选择部分序列，在 `--seq` 后列出一个或多个两位序列编号。输出目录须位于输入目录之外，且事先不存在。

## 序列清单

| 序列 | 完整帧数 | 像素变化帧数 | 靶位数 |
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
| **合计** | **22,100** | **7,534** | **71** |

每条序列的 `tags_local.csv` 记录边长 0.33 m 的标靶黑框四角坐标，单位为米，从左上角开始顺时针排列。远处的标靶即使小到无法解码，也可能计入像素变化帧数。

## 运行与输出

编译后依次运行还原好的序列。最后一个参数为每条序列指定独立的输出目录。

```bash
for dir in tagged/[0-9][0-9]; do
    ./Examples/Monocular/mono_tag --kitti "$dir" "OUT/$(basename "$dir")"
done
```

[KITTI 预设](../Examples/Monocular/mono_tag_kitti.yaml.in)使用 AprilTag 36h11、3,000 个 ORB 特征和原始时间戳，关闭回环、高度约束和可视化窗口。运行时只需左目图像、相机标定、时间戳和标靶坐标表。

在 `frame_status.csv` 中选取 `pose_valid=1` 且 `surveyed_world=1` 的记录，即可得到测量坐标系下的有效在线位姿。标靶初始化成功后，`FullTrajectory.txt` 和 `KeyFrameTrajectory.txt` 分别保存该坐标系下的最终逐帧位姿与关键帧位姿。两者均采用 TUM 格式，列顺序为 `timestamp x y z qx qy qz qw`。
