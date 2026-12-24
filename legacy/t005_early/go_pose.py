"""T005 single destination. A preview never sends a motion request."""
import argparse
import dump_pose as dp
from arm_io import Arm,add_bounds,limits,read_pose,recipe,require,close,session

def plan_home(arm,q,measured_tcp):
    arm.space.q(q)
    target=arm.fk(q)
    if measured_tcp is not None:require(close(target,measured_tcp,1.,1.),"目标测姿与 FK 不符")
    arm.space.tcp(target,True)
    chain=[]
    start=arm.current
    lift=arm.space.lift(start["tl_cur_pos"])
    if lift:
        chain.append(arm.plan(start,"保持 XY 和姿态，沿基座 Z 抬升","MoveL",lift,vertical=True))
        start=chain[-1]['end']
    chain.append(arm.plan(start,"净空上方到目标","MoveJ",q,travel=True))
    return chain

def run(args,log):
    cfg=recipe()
    space=limits(args,cfg)
    if args.initial:
        q=cfg["initial_pose"];tcp=None
        log("destination",source="initial")
    else:
        q,tcp,pin=read_pose(args.pose)
        log("destination",source="measured",sha256=pin)
    with Arm(space,log) as arm:
        chain=plan_home(arm,q,tcp)
        if not args.execute:
            print("仅完成只读反馈与正逆解预检。未发运动。")
            return
        arm.approve("仅空手回位。核实起终点、抬升空间、全臂路径及周围人员已避开，速度 "+str(args.speed)+"%","GO")
        arm.allowed=True
        for leg in chain:arm.run_leg(leg)
        arm.still(arm.current)
        print("目标反馈通过。")
def main():
    parser=argparse.ArgumentParser(allow_abbrev=False,description="T005 低速回位。无参不接设备。指定目标时仅做在线预检，运动还需 --execute 和前台确认。")
    g=parser.add_mutually_exclusive_group()
    g.add_argument("--initial",action="store_true",help="原 P 初始关节位")
    g.add_argument("--pose",help="T005 poses 目录中的测姿文件名")
    add_bounds(parser)
    parser.add_argument("--execute",action="store_true")
    a=parser.parse_args()
    if not a.pose and not a.initial:
        if a.execute or a.box or a.clearance is not None:parser.error("请选择目标")
        recipe();print("未指定目标。未连接设备或发出指令。");return 0
    return session("go",lambda log:run(a,log))
if __name__=="__main__":raise SystemExit(main())
