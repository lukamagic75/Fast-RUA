# Route B 仿真评测、手眼标定与静态 V2 核验总结

本文整理 2026-12-11 至 2026-12-15 在单腕视角（仅 `wrist_rgb`，零第三视角）下的仿真开发集、静态视觉与标定准备工作，完整台账见 [EXPERIMENTS.csv](EXPERIMENTS.csv)。

## 1. MuJoCo 单腕仿真适配器（`sim_muq/`）

- 适配器基于上游 `roboterax/Fast-RUA` 的 `rua_harness` 构建，面向 FR3C 六轴机械臂 + DexHand021 S 灵巧手 4 阶段抓放任务（`pair_1` 至 `pair_4`）。
- 严格区分仿真相机与真实 D435i 参数（见 `sim_muq/rua_harness/benches/muq/protocol.py` 中的 `CAMERA_CONFIGS`），禁止混用。
- 开发集关键结果（NVIDIA EGL 渲染，单腕输入，dev seed 1–5）：
  - `B-00`（脚本基线自检）：EGL 反投影误差 0.069 mm，IK 6/6，P1–P4 脚本基线 4/4 通过。
  - `B-01`（`Fast-RUA-9B-SFT` 单腕零微调）：开发集 11/20（P1 4/5，P2 3/5，P3 1/5，P4 3/5），主要失败为起提滑脱与抓点偏移；后续按「仿真止盈、优先冲刺真机」策略停止在固定 dev 上继续内卷，盲测集（seed 101–103）保持封存。

## 2. 真实 D435i 静态视觉与手眼标定（`calibration/`）

- `B-03-C`（真实 D435i 采集核验）：640×480 @ 30 fps，BGR8 + 彩色对齐 Z16，635 个网格点反投影与 SDK 最大差值 0.06655 mm。
- `B-03-P`（SAM3 分割对比）：同一批 3 张实测腕图上，文本提示 `drone` 首选掩码 0/3 命中目标，单正点提示 3/3 覆盖 UAV 主体。
- `B-03-V` vs `B-03-V2`（VLM 选点接口）：无工具纯 JSON 选点 0/3 可解析；改用原生网格图 + Python 工具接口（`calibration/static_v2/static_wrist.py`）后，静态 2D 选点 3/3 命中，相对人工参照掩码平均 IoU 为 `0.990529`。
- `calibration/wrist_calibration/` 提供独立的离线手眼求解与验证脚本（`solve_offline.py`、`test_offline.py`），要求显式设置 `ALLOW_MOTION=0`，放行门槛为手眼平移 `< 3.0 mm`、旋转 `< 2.0°`、基座反投影 `< 5.0 mm`。
