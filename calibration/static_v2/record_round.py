"""仅对已有签收证据记账，不发起请求。"""
from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path

from basis import digest, require_static, save_json

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
HEADER = "round_id,project,base_ckpt,changed_var,dual_score,single_wrist_score,max_r_env_mm,failure_pair,KEEP/DROP"


def main() -> None:
    """核对前序台账与冻结预测，并以单独九列记录保留逐帧数值。"""
    require_static()
    out = ROOT / "EXPERIMENTS.csv"
    previous = (HERE / "ledger_before.csv").read_bytes()
    records = list(csv.reader(io.StringIO(previous.decode())))
    if previous != out.read_bytes() or ",".join(records[0]) != HEADER or records[-1][0] != "B-03-V":
        raise ValueError("Ledger conflict.")
    if any(x[0] == "B-03-V2" or len(x) != 9 for x in records):
        raise ValueError("Duplicate or bad row.")
    data = json.loads((HERE / "scores.json").read_text())
    summary, frames = data["summary"], data["frames"]
    assert summary["prediction_lock_sha256"] == digest(HERE/"prediction_lock.json")
    assert summary["native_find"] == 3 and summary["hit_2d"] == 3 and summary["valid_xyz"] == 1
    assert [f["window_nonzero"] for f in frames] == [0, 0, 25]
    all_scores = [f"static2D={summary['hit_2d']}/3",f"camXYZ={summary['valid_xyz']}/3",
                  f"meanIoU_B03P={summary['mean_iou']:.6f}"]
    for f in frames:
        xyz = "NA" if f["xyz_z_m"] is None else "("+",".join(f"{f['xyz_'+axis+'_m']:.4f}" for axis in "xyz")+")"
        all_scores.append(f"{f['frame']} uv=({f['u']},{f['v']}) score={f['sam_score']:.4f} "
                          f"IoU={f['iou_same_frame_manual_prompt']:.6f} xyz_m={xyz}")
    row = ["B-03-V2","Fast-RUA","Fast-RUA-9B-SFT","native_grid_python_pixel_interface","NA",
           "|".join(all_scores),"NA","frame_00+frame_01:aligned_Z16_no_depth_5x5","KEEP"]
    buffer = io.StringIO()
    csv.writer(buffer,lineterminator="\n").writerow(row)
    after = previous + buffer.getvalue().encode()
    assert list(csv.reader(io.StringIO(after.decode()))) == records + [row]
    pending = ROOT / ".EXPERIMENTS.B-03-V2.tmp"
    with pending.open("xb") as fp:
        fp.write(after)
    pending.chmod(out.stat().st_mode & 0o777)
    if previous != out.read_bytes():
        raise RuntimeError("Ledger changed while staging.")
    pending.replace(out)
    save_json(HERE/"recorded.json",{"ledger_sha256":digest(out),"scores_sha256":digest(HERE/"scores.json"),
                                    "row":row,"keep_scope":"2D perception only","allow_motion":False})
    logging.warning("已核对 %d 行九列台账。",len(records))


if __name__=="__main__":
    main()
