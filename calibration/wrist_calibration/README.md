# FR3C 单腕无运动标定工具

## 项目简介

在 Spark 单机上为 Fast-RUA 与 π0.5 保存同一份 D435i 观测，离线检查手眼几何。工具不连接 FR3C 或 DexHand021 S 控制端，不发送动作，不签发真机放行。相机配置以 `Fast-RUA/harness/config/fr3c_real.local.json` 为准。此文件是共享测量记录，不能直接交给 Franka + Robotiq + ZED 的示例适配器执行。

## 快速开始

1. 在 Spark 项目根目录读取台账并启用独立环境。以下示例仅做离线计算。

   ```bash
   cd "${FAST_RUA_ROOT:-.}"
   cat EXPERIMENTS.csv
   export ALLOW_MOTION=0 PYTHONDONTWRITEBYTECODE=1
   export PYTHONPATH="$PWD/Fast-RUA/harness/src"
   export LD_LIBRARY_PATH="$PWD/envs/real-d435i/lib"
   py="$PWD/envs/real-d435i/bin/python"
   w=scripts/wrist_calibration
   c=runs/route_b_20261215/calibration
   cfg=Fast-RUA/harness/config/fr3c_real.local.json
   ```

2. 读取已采集证据。无需打开相机。

   ```bash
   cat "$cfg" "$c/optical.json" "$c/sam/masks.json"
   sha256sum --check --quiet "$c/evidence.sha256"
   ```

3. 运行合成单元测试，覆盖非单位旋转、留出验证、严格阈值和无运动拒绝路径。

   ```bash
   "$py" -m pytest -p no:cacheprovider -q "$w/test_offline.py"
   ```

4. 有独立现场测量后，以 `field_template.json` 的副本填入实测值，保留原始档案。每次使用新的输出名。

   ```bash
   "$py" "$w/solve_offline.py" "$c/field_observations.json" "$cfg" "$c/field_check.json"
   ```

## 详细用法

### 观测与相机内参

- 设备必须为 D435i，SDK 串号由环境变量 `D435I_SERIAL` 指定（示例 `<D435I_SERIAL>`），640×480，30 fps，BGR8 和 Z16。采集端丢弃 30 帧，保存 3 组 RGB、原始 Z16、彩色对齐 Z16、时间戳、单位和摘要。未设置任何相机持久选项。原始深度仅用于留档，不能按彩色像素直接索引。
- `camera_name=wrist_rgb`。使用彩色流 K、原始分辨率的像素与深度比例，光学坐标为右、下、前。若策略输入有缩放或裁剪，须先按实际变换映射回 640×480，不能将原 K 直接应用到网络张量。左上角是 (0,0)。[RealSense 对齐示例](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/examples/align-depth2color.py) 与 [SDK 投影约定](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)。
- `prepare.py` 比较 SDK 与 `DepthScene.to_world` 调用的 `spot`。二者共用同一局部深度，单位矩阵只代表相机自身坐标系。这项检查覆盖公式、分辨率、单位与取整，不衡量传感器绝对误差，也不能替代基座系验证。
- `check_sam.py` 对相同静态帧分别用文本和人工正点请求本机 18300，输出原始掩码、分数、面积、有效深度及相对首帧 IoU。IoU 衡量静态重复性，不能用作标注精度。点选还调用原有 `DepthScene.to_world` 以相机系输出。
- 需要新静态观测时，仅在相机空闲、现场允许采集时使用下列入口。每个输出目录必须全新，配置保留为候选。示例 (365,235) 仅对应 12 月 15 日首帧，场景变动后应按新图指定目标像素。以下命令不在快速检查中运行。

  ```bash
  f=$(mktemp -d "$c/observation.XXXXXXXX")
  "$py" "$w/capture.py" "$f/capture"
  "$py" "$w/prepare.py" "$f/capture" "$f/optical.json" "$f/candidate.json"
  "$py" "$w/check_sam.py" "$f/capture" "$f/sam" --text drone --point 365 235
  ```

### 手眼与基座核验

矩阵均为 4×4 齐次矩阵，采用列向量与米制平移。记 `T_A_B` 为 B 到 A 的变换。按 [OpenCV 手眼标定约定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) 使用 PARK 方法拟合 `T_flange_cam`。

| 输入 | 证据与用途 |
|---|---|
| `independent_reference_source`、`independent_T_base_board` | 固定标定板在机器人基座系中的独立测量来源与变换。不要用拟合组反推的板位姿自证。 |
| `observations[].T_base_flange` | 每个静止时刻对应的法兰到基座变换。必须确认是法兰，不可把 TCP 或工具位姿直接代入。 |
| `observations[].T_cam_board` | 同时刻板到彩色光学系的变换，使用真实板尺寸、角点和对应的彩色 K 求得。板应保持固定。 |
| `split`、`id` | 事先分开 fit 与 check。至少三组不同拟合姿态且有不平行旋转轴，另外保留独立核验姿态。模板是最少输入格式，样本数本身不能证明精度。 |
| `session`、`session_sha256`、`frame_id` | 核验帧来自采集目录，可写相对于输入 JSON 的路径。SHA-256 指该目录的 session.json，帧号例如 frame_00。 |
| `points` | 每个留出点提供彩色原图的整数 `pixel_uv` 与独立实测的 `independent_base_xyz_m`。不得用图像反投影值互相核验。空深度点拒绝计算，缺少参照点则该项为 null。 |
| `site_records_to_review_manually` | 桌面在同一基座下的实测高度、来源、现场签认的软限位文件与摘要、法兰定义。单独核验，脚本不推算或安装软限位。 |

留出姿态的参照由 `inv(T_base_flange) @ independent_T_base_board @ inv(T_cam_board)` 得到。报告给出拟合值相对它的最大平移差和旋转差，以及板原点闭合误差。参考本身的测量误差也会进入结果。基座反投影使用 `T_base_flange @ T_flange_cam` 和已对齐深度，对每个独立参照点计算欧氏距离。分别检查最大误差严格小于 3 mm、2°、5 mm。仅输出候选报告，不自动更新配置，不启动运动。

## 常见问题

- **只有当前一组静态画面。** 三帧共享相同物理位姿，无法解出手眼外参。不将旧 `T_tool_optical_m`、MuJoCo 安装位姿或合成测试矩阵填入真机配置。
- **系统没有相机 Python wheel。** Spark 上的 `envs/real-d435i` 已使用 librealsense v2.56.5 的 RSUSB 绑定。构建记录在 `calibration/build_sdk.sh`，动态库和源码摘要在 `calibration/sdk.sha256`。
- **缺少现场参考或配置。** 保留 null，停在无运动阶段。数值计算通过不会解除盲测封存或机械臂运动限制。

### 9B 纯视觉诊断

同一组三张静态 PNG 还用于 `point_vlm.py` 的独立单次诊断。三次调用均在本机 18090 完成。仅允许原图范围内的两个 JSON 整数，不使用工具调用。三个回复都不能解析，保存在 `calibration/vlm/invalid_outputs.json`。这组未生成任何自动点选掩码。现有人工点选结果不能计作自动感知成功。不要将这组无工具诊断用于执行控制。
