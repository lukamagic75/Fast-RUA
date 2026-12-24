# Fast-RUA P1–P4 现场验收记录

2026-12-22 19:50:13 至 19:55:31（北京时间），现场负责人确认 P1 至 P4 全程无人干预，P3 两根立柱均在机身外，P4 无人机在托盘内落稳。程序正常结束。记录仅覆盖本次运行，不用于估计成功率。

**P3 的附加判据未通过。** 下降段 47 帧内，F3 Hall 从 205 升至 227（+22）。松手流程首帧发送前 0.848 s 已达到 212。仅凭 Hall 无法判断碰柱、滑移方向或夹力。封箱记录中 `additional_requirement_f3_no_early_rise` 为 `false`。

## 验收范围

| 项目 | Windows 封箱记录 |
| --- | --- |
| 运动与手部发送 | 速度设定 15.0%，35 次 MoveJ、2 次 MoveL、48 次手部发送均收到成功返回 |
| 状态记录 | 无 ERROR，13 帧 0x601 仅见 MOT_BLOCK |
| P3 放置停稳 | Tool0 位置误差 0.0535 mm，未测得工件落位误差或立柱间隙 |
| 离线测试 | 50/50 通过，其中 offline_rua_1222.py 为 40 项，offline_review_p2.py 为 10 项 |
| 轨迹复核 | 从放置点至上方 35 mm，39/39 个抽样点通过逆解和正解复核 |

## 版本与复核边界

- 原始 ZIP 的 SHA256 为 `932953fc9128e937ca6a93ae11eb3e31b3e84d879d7e2cf93f000a9e09d7f193`。
- 入口 `run_rua_p1_p4.py` 的 SHA256 为 `b3db9708e47675cb7d4397d76ef88c88a6be6c5f0458452b3fb873dce5f6a721`。两份测试源码也保留原始字节。
- Mac 已核对 ZIP、现场报告、包内 14 项摘要及指定入口哈希。对 13 个 Python 文件逐个编译检查，未执行现场入口、设备代码或回放测试。
- 本目录仅供公开归档与代码审阅。为去除内网地址和 SSH 用户名，`dump_pose.py`、`lib/live_io.py`、`vision_link.py` 已改为通过环境变量读取（`FR3C_HOST`、`SPARK_SSH_HOST`、`SPARK_SSH_USER`），并补齐了 `lib/vision/` 下的 4 个 RUA1 协议/采集模块（`packet.py`、`contract.py`、`check_rua.py`、`capture_win.py`）。入口保留对原始未脱敏 `vision_link.py` 的哈希校验，脱敏副本无法直接通过该项校验。请勿放宽校验或未经核验直接部署。
- 此处的 `SHA256SUMS.txt` 覆盖本目录的脱敏源码与本说明。在本目录执行 `shasum -a 256 -c SHA256SUMS.txt` 可离线复核文件完整性。
- 原始封箱清单和报告单独留存。提交范围不含原图、现场日志、配方、外部驱动和现场回放依赖。完整回放依赖 Windows 环境与包外文件。
