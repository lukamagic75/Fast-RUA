"""离线还原 V2 的实测图片、工具记录、掩码对照与正点处深度。"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from html import escape
from pathlib import Path

import numpy as np

C = Path("work/v2archive/runs/route_b_20261215/calibration")
R = C / "B-03-V2"
TARGET = Path("outputs/B-03-V2_实图选点核验.html")


def _embedded(path: Path, sha: str, label: str, css: str = "") -> str:
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    mime = "jpeg" if path.suffix == ".jpg" else "png"
    return (f'<img class="{css}" width="640" height="480" alt="{escape(label)}" '
            f'src="data:image/{mime};base64,{base64.b64encode(raw).decode()}">')


def _table(d: np.ndarray) -> str:
    html = '<table class="depth" aria-label="5×5 对齐深度的 Z16 原始值">'
    for y, row in enumerate(d):
        html += "<tr>"
        for x, number in enumerate(row):
            attr = ' class="active"' if (x,y) == (2,2) else ""
            html += f"<td{attr}>{number}</td>"
        html += "</tr>"
    return html+"</table>"


def main() -> None:
    """生成不发出网络请求的单文件实图核验页。"""
    data = json.loads((R/"scores.json").read_text())
    history = json.loads((R/"wire_audit.json").read_text())
    trials = json.loads((R/"predictions.json").read_text())
    sections = []
    for i, (row, trial, code) in enumerate(zip(data["frames"], trials, history, strict=True)):
        frame = row["frame"]
        u, v = row["u"], row["v"]
        raw = _embedded(C/"live"/frame/"rgb.png",trial["rgb_sha256"],"未叠加网格的原图")
        grid = _embedded(R/trial["harness_dir"]/"pictures/001_start_wrist.jpg",trial["grid_sha256"],"9B 实际输入","grid")
        pred = _embedded(R/"prediction"/frame/"mask.png",row["automatic_mask_sha256"],"9B 正点返回的首选掩码")
        ref = _embedded(C/"sam"/(frame+"_point_0.png"),row["manual_prompt_mask_sha256"],"人工正点基线，仅在评分时读取","ref")
        depth_path = C / "live" / frame / "aligned_z16.npy"
        assert hashlib.sha256(depth_path.read_bytes()).hexdigest() == trial["aligned_sha256"]
        d = np.load(depth_path,allow_pickle=False)[v-2:v+3,u-2:u+3]
        assert np.count_nonzero(d) == row["window_nonzero"]
        good = row["xyz_z_m"] is not None
        state = "深度有效" if good else "深度缺失"
        color = "ok" if good else "bad"
        coord = ("(" + ", ".join(f'{row["xyz_"+k+"_m"]*1000:.1f}' for k in "xyz") + ") mm") if good else "未返回坐标"
        marker = f'<i class="point" style="left:{(u+0.5)/640*100:.6f}%;top:{(v+0.5)/480*100:.6f}%"></i>'
        sections.append(f"""
<section id="frame{i}">
<div class="bar"><h2>帧 0{i} <span>({u}, {v})</span></h2>
<div class="meta">SAM3 <b>{row["sam_score"]:.4f}</b>　IoU <b>{row["iou_same_frame_manual_prompt"]:.4f}</b>　<span class="{color}">{state}</span></div></div>
<div class="panel"><figure><div class="photo">{raw}{grid}{marker}</div><figcaption><span class="ifgrid">9B 实际输入 · 原生网格</span><span class="ifraw">SAM3 输入 · 无网格 RGB</span></figcaption></figure>
<figure><div class="photo">{pred}{ref}{marker}</div><figcaption><span class="ifauto">自动选点 · 首选掩码 {row["area_px"]} px</span><span class="ifref">人工正点 · 评分参照</span></figcaption></figure>
<aside><h3>5×5 对齐深度 <small>Z16</small></h3>{_table(d)}<p>窗口非零 {row["window_nonzero"]}/25<br>掩码有效深度 {row["mask_valid_depth_pct"]:.2f}%</p><small>彩色光学系 XYZ</small><strong class="{color}">{coord}</strong></aside></div>
<details><summary>核对原始调用、交并集和文件摘要</summary>
<code>{escape(code["code"])}</code><p>本地 9B 请求 {code["gateway_id"]}，一次 python 工具调用。SAM3 返回 {code["sam_candidates"]} 个候选。按原生排序只取第一个。<br>
同帧掩码交集 {row["intersection_px"]} px，并集 {row["union_px"]} px。模型点同时落在预测和参照内。</p>
<code>RGB　{trial["rgb_sha256"]}<br>预测　{row["automatic_mask_sha256"]}<br>参照　{row["manual_prompt_mask_sha256"]}</code></details></section>""")
    body = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>B-03-V2 · 真实单腕自动选点</title>
<style>
:root{--text:#172d38;--gray:#49616e;--line:#cbd9dd;--green:#03675f;--rust:#a13d1c}
*{box-sizing:border-box}body{color:var(--text);background:#f4f7f8;max-width:1310px;margin:auto;padding:32px 4vw 55px;font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}header{border-top:5px solid var(--text);padding:18px 0 0}small,figcaption,p,details{color:var(--gray)}p,h1,h2,h3,figure{margin:0}h1{font-size:clamp(23px,3.2vw,36px);line-height:1.2;margin:12px 0}
h2{font-size:21px}h2 span{font-size:17px;font-weight:500;color:var(--gray);margin-left:6px}h3{font-size:16px;margin-bottom:8px}h3 small{font-weight:450}
.controls{display:flex;gap:7px;align-items:center;padding:10px 0 10px;flex-wrap:wrap;border-bottom:1px solid var(--line);margin-top:12px;position:sticky;top:0;z-index:5;background:#f4f7f8f7}
label{cursor:pointer;background:white;padding:6px 10px;border:1px solid var(--line);border-radius:5px;font-size:14px}
input{accent-color:var(--green);vertical-align:middle;margin-right:7px}.controls small{margin-left:auto}
section{border-bottom:1px solid var(--line);padding:18px 0;scroll-margin:100px}.bar{display:flex;gap:4px 12px;flex-wrap:wrap;justify-content:space-between;align-items:center;margin:0 0 10px}.panel{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) 235px;gap:16px}
.photo{aspect-ratio:4/3;position:relative;background:#fff;overflow:hidden;border-radius:5px}
img{display:block;width:100%;height:auto;position:absolute;inset:0}.point{width:15px;height:15px;position:absolute;border:2px solid #ff512b;transform:translate(-50%,-50%);border-radius:50%;box-shadow:0 0 0 1.2px white,0 0 0 2px #10253299;pointer-events:none}
figcaption{font-size:13px;margin-top:5px}.ifraw,.ifref,.ref{display:none}
body:not(:has(#grid:checked)) .grid,body:not(:has(#grid:checked)) .ifgrid,body:has(#ref:checked) .ifauto,body:not(:has(#pt:checked)) .point{display:none}
body:not(:has(#grid:checked)) .ifraw,body:has(#ref:checked) .ifref,body:has(#ref:checked) .ref{display:inline}
aside{background:white;padding:12px;border-radius:5px;align-self:start}
.depth{border-collapse:collapse;width:100%;text-align:center;font-size:13px;color:#415d67}.depth td{border:1px solid #dbe3e5;height:22px;width:20%}.depth td.active{background:var(--text);color:white;font-weight:700}
.ok{color:var(--green)}.bad{color:var(--rust)}.meta{font-size:15px}.meta span{font-weight:650}aside p{font-size:14px;margin:9px 0}strong{display:block;font-size:15px}details{font-size:14px;margin-top:8px}summary{cursor:pointer}code{font-size:13px;display:block;overflow-wrap:anywhere;padding:8px;background:#e7eef1;margin:8px 0}footer{padding-top:16px;font-size:14px}footer p{margin-bottom:9px}
@media(max-width:960px){.panel{grid-template-columns:1fr 1fr}aside{grid-column:1/-1;display:grid;grid-template-columns:200px 1fr;gap:5px 15px}.depth{grid-column:1;grid-row:2/5}aside p,aside small,aside strong{grid-column:2}.controls small{width:100%}}
@media(max-width:570px){body{padding:13px}.panel{display:flex;flex-direction:column}aside{display:block;width:100%}label{padding:4px}aside strong{font-size:14px}.meta{font-size:14px}section{padding:12px 0}}
@media print{.controls{position:static}section,aside{break-inside:avoid}details{display:none}}
</style></head><body><header><small>FAST-RUA　 /　B-03-V2　 /　2026-12-15　 /　DGX Spark</small>
<h1>三帧均命中 UAV，只有一帧返回三维坐标</h1>
<p>9B 在三张真实腕图中各调用一次 Python 工具，首选掩码平均 IoU 为 0.9905。前两帧的选点窗口全为零。没有补点、裁剪越界坐标或从掩码中另选位置。</p></header>
<div class="controls"><label><input type="checkbox" id="grid" checked>像素网格</label><label><input type="checkbox" id="pt" checked>显示模型点</label><label><input type="checkbox" id="ref">切到人工点参照</label>
<small>橙色圆环仅供复核，推理输入不含标记</small></div>
<main>"""+"".join(sections)+"""</main><footer>
<p><b>判读规则</b>　自动点须落在同帧 B-03-P 人工正点的首选掩码内，预测首选掩码须包含该自动点，两者 IoU 至少 0.50。按这一规则为 3/3。参照同样来自 SAM3，未经逐像素人工标注。比较的是掩码重合度，无法证明点位居中或可用于抓取。</p>
<p><b>深度</b>　Z16 比例约为 1 mm/单位。第三帧中心原值 314，原生工具取 5×5 有效邻域中位数 313。相机光学系为右、下、前，XYZ 未转换到机器人基座。</p>
<p><b>范围</b>　D435i（序列号由环境配置），640×480，三帧来自同一静止姿态。模型 Fast-RUA-9B-SFT，temperature 0，top_p 1。原生 Episode 和 Kernel 调用 python，图像经 grid=True 与 JPEG 90 编码，SAM3 只看 RGB 原图。冻结预测后才对照参照。无运动、无仿真、未启动盲测。</p></footer></body></html>"""
    TARGET.write_text(body)
    logging.warning("生成 %s，嵌入 %d 幅原始证据。",TARGET, body.count("data:image/"))


if __name__ == "__main__":
    main()
