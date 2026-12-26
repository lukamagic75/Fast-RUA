# Fast-RUA

## 项目简介

本仓库汇总了 **Fast-RUA（FR3C 六轴机械臂 + DexHand021 S 灵巧手 + Intel RealSense D435i 单腕相机）** 从仿真适配、手眼标定、RUA1 跨端推理服务到真机 P1–P4 全流程抓放与轨迹精简（RUA-Lite）的完整工程代码与离线测试。

系统按职责拆分为四个执行层，使用单腕部 RGB-D 视觉驱动 4 段连续搬运任务：

| 阶段 | 搬运对象 | 起点 | 终点 |
| --- | --- | --- | --- |
| P1 | 无人机 | AGV | 雕刻机（封箱版含托盘归中） |
| P2 | 空托盘 | AGV | 传送带 |
| P3 | 无人机 | 雕刻机 | 装配位 |
| P4 | 无人机 | 装配位 | 传送带上的托盘 |

```mermaid
flowchart LR
    Cam["D435i 单腕 RGB-D"] --> Win["Windows 真机控制端\nfast_rua/ (P1-P4 / RUA-Lite)"]
    Win -- "SSH + Unix Socket (RUA1 协议)" --> Spark["Spark 推理服务端\nspark_server/ (t005_once / worker)"]
    Spark --> VLM["Fast-RUA-9B-SFT\n(vLLM + Gateway)"]
    Spark --> SAM["SAM3 分割服务"]
    Win --> Arm["FR3C 机械臂 + DexHand021 S"]
    Sim["MuJoCo 单腕仿真适配\nsim_muq/ + calibration/"] -. "上游 rua_harness" .-> VLM
```

> 本仓库为开源整理版，仅包含自研代码与脱敏配置，不含模型权重、现场实采图像、设备私有驱动或敏感凭据。上游核心框架依赖 [roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA)（Apache-2.0），详见 [docs/DEPLOYMENT_AND_SECURITY.md](docs/DEPLOYMENT_AND_SECURITY.md)。

## 目录结构

| 目录 | 说明 |
| --- | --- |
| [fast_rua/verified_20261226_2035/](fast_rua/verified_20261226_2035/) | **真机终验通过版（2026-12-26 20:35）**：P2 完整双翼掩码过滤（`_select_p2_mask`）、`--tray-hall 275` 稳定持流、独立重示教 P3 居中落点（`run_p1_p4_202623.py` / 录屏版 `run_p1_p4_202623_demo.py` / `run_p3_202623.py`）与现场验收记录 |
| [fast_rua/verified_20261222_1950/](fast_rua/verified_20261222_1950/) | **真机验收基线（2026-12-22 19:50）**：P1–P4 完整真机控制脚本、`lib/vision/` 协议模块、50 项离线测试源码与验收记录 |
| [fast_rua/rua_lite_20261223/](fast_rua/rua_lite_20261223/) | **精简轨迹版（2026-12-23 RUA-Lite）**：整段减少 6 次 MoveJ 与 10.6 s 固定等待，保留 `--legacy-path` 回退、累计补丁 `CHANGES.patch`、运动学核验与离线回归测试 |
| [spark_server/](spark_server/) | **Spark 推理服务端**：RUA1 协议层（`protocol/`）、Unix Socket 单批次接收端（`t005_once.py`、`spark_once.py`）、9B+SAM3 推理调度（`worker.py`、`rua_site.py`）及协议单测 |
| [sim_muq/](sim_muq/) | **MuJoCo 单腕仿真适配**：挂载至上游 `rua_harness` 的 `benches/muq/` 适配器、`prompts/muq/` 提示词及 EGL 评测/服务管理脚本 |
| [calibration/](calibration/) | **标定与静态视觉核验**：D435i 手眼标定离线求解工具（`wrist_calibration/`）与 B-03-V2 单腕静态选点核验套件（`static_v2/`） |
| [legacy/t005_early/](legacy/t005_early/) | **早期单点抓取探索归档（2026-12-20–21）**：早期 T005 单点定位、手部控制与 SSH 桥接脚本及协议单测 |
| [config/](config/) & [docs/](docs/) | 脱敏设备配置模板（`fr3c_real.example.json`）、实验台账（`EXPERIMENTS.csv`）、Route B 总结与安全部署说明 |

## 快速开始

以下命令均在本地离线执行，**不连接任何硬件或远端主机**：

1. 克隆仓库并准备环境变量模板：

   ```sh
   git clone https://github.com/lukamagic75/Fast-RUA.git
   cd Fast-RUA
   cp .env.example .env
   ```

2. 全仓 Python / Shell 静态语法校验：

   ```sh
   python3 -m compileall -q fast_rua spark_server sim_muq calibration legacy
   bash -n sim_muq/scripts/*.sh
   ```

3. 离线校验 12-22 封箱版与 12-26 终验版脱敏归档摘要：

   ```sh
   (cd fast_rua/verified_20261222_1950 && shasum -a 256 -c SHA256SUMS.txt)
   (cd fast_rua/verified_20261226_2035 && shasum -a 256 -c SHA256SUMS.txt)
   ```

4. 验证 RUA-Lite 精简补丁可逐字节复原：

   ```sh
   tmp=$(mktemp -d)
   cp fast_rua/verified_20261222_1950/{run_rua_p1_p4.py,review_p2.py} "$tmp/"
   patch -d "$tmp" -p1 < fast_rua/rua_lite_20261223/CHANGES.patch
   diff -q "$tmp/run_rua_p1_p4.py" fast_rua/rua_lite_20261223/run_rua_p1_p4.py
   rm -rf "$tmp"
   ```

5. 运行不依赖外设与外部资产的离线单元测试：

   ```sh
   ALLOW_MOTION=0 PYTHONPATH=spark_server pytest -q spark_server/tests/test_once_t005.py
   python3 -B legacy/t005_early/tests/test_spark_once.py -v
   ```

## 详细用法

### 1. 真机 P1–P4 基线与 RUA-Lite 轨迹精简

- 核心流程位于 [run_rua_p1_p4.py](fast_rua/rua_lite_20261223/run_rua_p1_p4.py) 的 `_execute` 与 `_pair`：
  1. **定位**：每段采新图与实时深度；P1/P3/P4 按基座竖直高度筛选无人机顶面（P20 ±15 mm），降低斜视深度截断误差。
  2. **抓取**：结合视觉表面点与工具偏置求解抓取关节角，在接近和下探前复核图像时效与静置状态。
  3. **放置与精简路线**：RUA-Lite 默认删除冗余中转停靠（P1/P2 抓后二次回 `pos1`、P1 归中、P3 连跑 `pos1/pos3`），并将过渡点等待由 0.5 s 降至 0.1 s，完整 P1–P4 固定等待减少 **10.6 s**（35→29 次 MoveJ，保留 2 次 MoveL）。单跑 `--only p3` 保留 `AssmPlace.pos3` 撤离，`--legacy-path` 可一键回退到 12-22 封箱路线。
- 详细对照数据与验收记录见 [verified_20261226_2035/ACCEPTANCE.md](fast_rua/verified_20261226_2035/ACCEPTANCE.md)、[verified_20261222_1950/ACCEPTANCE.md](fast_rua/verified_20261222_1950/ACCEPTANCE.md) 与 [DIFF.md](fast_rua/rua_lite_20261223/DIFF.md)。
  - **2026-12-26 20:35 终验更新**：在保持冻结 `lib/recipe.json` 不变的前提下，通过独立 P3 居中示教位（`poses/20261226_202623_2f47c3a1.json`）、P2 双翼完整掩码过滤（`_select_p2_mask`，现场自动拒掉 `36,129 px` 缺翼候选并选中 `58,961 px` 完整双翼）与 `--tray-hall 275`，实现四段全部准确落位（309.056 s，四段 F1/F3 持流中位数均为 `198/198 mA`；验收轮含 P3 下放前一次人工确认，另归档无停顿录屏版 `run_p1_p4_202623_demo.py`）。
  - **历史基线限制（如实记录）**：12-22 封箱实测中 P1–P4 全程无人干预通过，但 P3 下降末段第三指 Hall 在松手前由 205 升至 227，未通过“无提前上升”附加判据。

### 2. Spark 服务端与 RUA1 协议

- `spark_server/t005_once.py` 与 `spark_server/spark_once.py` 通过仅本地可见的抽象 Unix Domain Socket（`@t004.rua.final.1217`）接收客户端经 SSH 转发的打包帧，不开放 TCP 端口，内置 `SO_PEERCRED` UID 校验、防重放账本与 `ALLOW_MOTION=0` 强校验。
- `spark_server/worker.py` 调用本地 `Fast-RUA-9B-SFT` 网关（`127.0.0.1:18090/v1`）与 `SAM3`（`127.0.0.1:18300`），并经 `protocol/vision.py` 与 `protocol/depth.py` 执行深度有效性门控。

### 3. MuJoCo 单腕仿真与标定工具

- 挂载 `sim_muq/` 到上游 `roboterax/Fast-RUA` 后，使用 `sim_muq/scripts/spark_serve.sh` 管理 `SAM3` / `vLLM` / `local_gateway` 服务，使用 `05_cpu_selftest_muq.py` 与 `05_run_muq_eval.py` 执行单腕评测。
- 标定与阶段实验记录见 [docs/ROUTE_B_SUMMARY.md](docs/ROUTE_B_SUMMARY.md) 与 [docs/EXPERIMENTS.csv](docs/EXPERIMENTS.csv)。

### 4. 运行完整 RUA-Lite 离线回归（需自有场景与配方文件）

若已按 [.env.example](.env.example) 配置本地冻结场景 XML、配方 JSON 与历史观测包环境变量，可运行全部 39 项离线回归与运动学测试：

```sh
pytest -q fast_rua/rua_lite_20261223/tests/test_lite.py \
          fast_rua/rua_lite_20261223/tests/test_camera.py \
          fast_rua/rua_lite_20261223/tests/test_equivalents.py
```

## 常见问题

**为什么脱敏后的真机主脚本不能直接下发到实体机械臂？**

`dump_pose.py`、`lib/live_io.py`、`vision_link.py` 已将硬编码内网 IP 与 SSH 账号改为环境变量读取，而主脚本 `run_rua_p1_p4.py` 保留了对现场未脱敏版 `vision_link.py` 的 SHA256 锁定。详见 [docs/DEPLOYMENT_AND_SECURITY.md](docs/DEPLOYMENT_AND_SECURITY.md)。

**为什么本仓库不包含 `rua_harness` 源码和模型权重？**

`rua_harness` 来自公开上游 [roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA)（commit `172d879`），本仓库只保留我们在其之上开发的适配器、服务端桥接、标定工具与真机控制代码，避免冗余拷贝第三方代码和大体积权重文件。
