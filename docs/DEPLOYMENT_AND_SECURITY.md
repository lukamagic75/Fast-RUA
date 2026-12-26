# 部署依赖、脱敏说明与哈希边界

## 1. 上游依赖（`roboterax/Fast-RUA`）

本仓库仅包含针对 FR3C 六轴机械臂 + DexHand021 S 灵巧手 + Intel RealSense D435i 单腕相机系统的自研代码与部署工程，**不包含上游开源框架副本、第三方子模块（`verl`、`LMCache`）及模型权重**。

- 上游核心引擎：[roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA)（实测基线 commit：`172d879`，Apache-2.0）
- 视觉分割后端：[facebook/sam3](https://github.com/facebookresearch/sam3)（本地 HTTP 服务，默认端口 `18300`）
- VLM 权重：`Fast-RUA-9B-SFT` / `Fast-RUA-4B-SFT`（通过 vLLM + `serving/local_gateway.py` 提供本地 OpenAI 兼容接口，默认 `127.0.0.1:18090/v1`）

将本仓库挂载到上游 `roboterax/Fast-RUA` 工作区的典型方式：

```sh
# 1. 克隆上游 Fast-RUA（建议锁定 commit 172d879）
git clone https://github.com/roboterax/Fast-RUA.git upstream-fast-rua

# 2. 拷贝或软链接本仓库的 MuJoCo 适配器与提示词
ln -s "$PWD/sim_muq/rua_harness/benches/muq" upstream-fast-rua/harness/src/rua_harness/benches/muq
ln -s "$PWD/sim_muq/prompts/muq" upstream-fast-rua/harness/prompts/muq
```

## 2. 脱敏清单与环境变量注入

为满足公开仓库安全要求，所有内网地址、SSH 账号、主机指纹、相机序列号与本机绝对路径均已替换为环境变量占位（见根目录 [.env.example](../.env.example) 与 [config/fr3c_real.example.json](../config/fr3c_real.example.json)）：

| 原始项 | 替代环境变量 / 占位 | 涉及模块 |
| --- | --- | --- |
| 机械臂控制器内网 IP | `FR3C_HOST`（默认 `<FR3C_ROBOT_IP>`） | `fast_rua/*/dump_pose.py`、`fast_rua/*/lib/live_io.py`、`fast_rua/verified_20261226_2035/poses/20261226_202623_2f47c3a1.json`、`legacy/t005_early/quick_rua_grasp.py` |
| 推理服务器内网 IP | `SPARK_SSH_HOST`（默认 `<SPARK_SSH_HOST>`） | `fast_rua/*/vision_link.py`、`legacy/t005_early/spark_login.py` |
| SSH 访客与服务端用户名 | `SPARK_SSH_USER` / `SPARK_SERVER_USER` | `fast_rua/*/vision_link.py`、`spark_server/{spark_once,t005_once}.py`、`legacy/t005_early/spark_login.py` |
| SSH ED25519 主机指纹 | `SPARK_SSH_FINGERPRINT` | `legacy/t005_early/spark_login.py` |
| D435i 相机硬件串号 | `D435I_SERIAL`（默认 `<D435I_SERIAL>`） | `config/fr3c_real.example.json`、`calibration/`、`sim_muq/rua_harness/benches/muq/protocol.py`、`docs/EXPERIMENTS.csv` |
| 服务器及本机绝对路径 | `FAST_RUA_ROOT`、`WORK_DIR`、`MUQ_SCENE_XML`、`RUA_LAB_ROOT` 等 | `spark_server/`、`sim_muq/`、`fast_rua/rua_lite_20261223/tests/offline_support.py` |

## 3. 原始 SHA256 锁定边界

真机主脚本在运行时对关键依赖实施严格的 SHA256 校验，防止未审阅的改动直接下发到实体机械臂：

- `fast_rua/verified_20261222_1950/run_rua_p1_p4.py`（SHA256 `b3db9708e47675cb7d4397d76ef88c88a6be6c5f0458452b3fb873dce5f6a721`）仍保留对现场未脱敏版 `vision_link.py` 的摘要锁定。
- `fast_rua/rua_lite_20261223/run_rua_p1_p4.py`（SHA256 `3befa12943d03e1203cb54b5111f8e22b9cafb1d901d539dab4fd6c8d6d6761e`）同样保留了安全锁定机制。
- `fast_rua/verified_20261226_2035/` 中 `run_rua_p1_p4.py`（`9394b38ef2d460066a3ceb8ee9191311655af636d9f31a759f61fd5ee3553f94`）、`run_p3_202623.py`（`5501fa80bb4949ef6c2cfcc57efef5378a0154f057128b12474c46ff55e8ed29`）、`run_p1_p4_202623.py`（`b58d134cdbd31912853aac1dd344131a66b3a9bb35c1ef3af62a982dc7ccdf14`）与 `run_p1_p4_202623_demo.py`（`6b29c81061adb2defe0c255d5ba09a79020d97962467c87f5ac1fa8aac058731`）保留了原始字节与对现场未脱敏依赖（含 `poses/20261226_202623_2f47c3a1.json`）的摘要锁定。
- `spark_server/{t005_once.py, spark_once.py, worker.py, rua_site.py}` 同样包含对现场冻结文件（如 `DEPLOY_SHA256.txt`、`worker.py`、`fr3c_real.local.json`）的摘要校验。

因此，**公开仓库中的脱敏副本不能直接跳过校验用于实机部署**。如需在自有硬件环境部署，请按现场安全流程配置独立配方、硬件驱动、主机公钥及环境清单，并在完成离线回归与空载试运行后再重新生成本地锁定清单。
