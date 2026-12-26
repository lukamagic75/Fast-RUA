"""Independent stationary capture for observed FR3C 954 telemetry, leaving the 001 entry unchanged."""
import sys,time,math
import dump_pose as dp
from dump_pose import require
def progress(previous,row):
    p=row["packet"]
    now=row["metadata"]["receive_time"]["value"]
    require(type(p["frame_cnt"]) is int and type(row["receive_call_index"]) is int,"非法帧计数")
    if previous is None:return None
    then=previous["metadata"]["receive_time"]["value"]
    step=(p["frame_cnt"]-previous["packet"]["frame_cnt"])&255
    require(step in (1,2),"重复、反向或超出现场计数增量")
    require(row['connection_id']==previous['connection_id'] and row["sequence"]==previous["sequence"]+1,"接收连接或解码序列变化")
    require(0<=now-then<=60_000_000 and row["receive_call_index"]>=previous["receive_call_index"],"接收时标跳变")
    return step
def sample(rx):
    frames=[];prev=None;counts={1:0,2:0}
    until=time.monotonic()+3.
    while time.monotonic()<until:
        require(not rx.error,"接收异常")
        rows=rx.drain_packets();rx.drain_chunks()
        for r in rows:
            p=dp.check(r)
            inc=progress(prev,r)
            if inc is not None:counts[inc]+=1
            if frames:
                a=frames[0]['packet']
                require(dp.delta(a['jt_cur_pos'],p['jt_cur_pos'])<=.05 and dp.delta(a['tl_cur_pos'],p['tl_cur_pos'])<=.3,"位姿变化")
            frames.append(r);prev=r
        if frames:
            span=frames[-1]['metadata']['receive_time']['value']-frames[0]['metadata']['receive_time']['value']
            batches=len({f['receive_call_index'] for f in frames})
            if span>=500_000_000 and batches>=25:break
        time.sleep(.004)
    else:raise TimeoutError("静止窗口不足")
    require(not rx.error,"反馈状态异常")
    r=frames[-1];p=dp.check(r)
    return dict(schema="T005_POSE_V1",utc=dp.stamp(),host=dp.HOST,profile=dp.PROFILE,layout=dp.LAYOUT,
        jt_cur_pos=dp.vec(p["jt_cur_pos"]),tl_cur_pos=dp.vec(p["tl_cur_pos"]),units=["deg","mm,deg"],
        flags={k:p[k] for k in (*dp.ZERO,*dp.IDLE,"robot_mode","rbtEnableState")},frame_cnt=p['frame_cnt']&255,
        receive_ns=r["metadata"]["receive_time"]["value"],receive_batches=batches,window_ns=span,
        increments={str(k):v for k,v in counts.items()},counter_loss_free_verified=False,
        max_joint_span_deg=max(dp.delta(p['jt_cur_pos'],x['packet']['jt_cur_pos']) for x in frames),
        stationary_ok=True,motion_write_count=0)
def main():
    if sys.argv[1:]!=["--read"]:
        print("仅 --read 读取当前静止状态。未连接。")
        return 0
    log=dp.Log("pose")
    try:
        rx=dp.receiver()
        try:
            rx.start();r=sample(rx)
            require(rx.diagnostics()['application_payloads_sent']==0,"非只读连接")
        finally:rx.close()
        path=dp.ROOT/'poses'/(log.id+'.json')
        pin=dp.save(path,r)
        log("pose_saved",file=path.name,sha256=pin,motion_write_count=0)
        print("已保存静止测姿，不变更控制器。",path.name,pin)
        return 0
    except (Exception,KeyboardInterrupt) as ex:
        log("failed",reason=str(ex),motion_write_count=0)
        print("未保存",type(ex).__name__,str(ex));return 2
    finally:log.close()
if __name__=="__main__":raise SystemExit(main())
