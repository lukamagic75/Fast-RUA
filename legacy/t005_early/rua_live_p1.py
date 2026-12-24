"""T005 AGV visual pickup. Operator-supervised phases, no initialization on import."""
import argparse,math,os
import numpy as np
from scipy.spatial.transform import Rotation
import dump_pose as dp
from dump_pose import ROOT,vec,scalar,require
from arm_io import Arm,recipe,add_bounds,session,rotation,angle,close,limits,yes
import hand_io,vision_link as vision
PICK="HMIRobotCatchAUVFromAGV"
PLACE="HMIRobotPutDownAUVIntoCurving"
BACK="ChildCMDRobotRecenterTray"
def geometry(args):
    require(args.object_rpy is not None and args.surface_mm is not None,"缺实测物体系相对相机的姿态和中心至表面偏置")
    r=vec(args.object_rpy,3)
    require(all(abs(x)<=180 for x in r),"角度制范围")
    return Rotation.from_euler("xyz",r,degrees=True),np.array(vec(args.surface_mm,3))/1000.
def matrix(value):
    require(len(value)==4,"外参格式")
    m=np.array([vec(row,4) for row in value])
    r=m[:3,:3]
    require(np.allclose(m[3],[0.,0.,0.,1.],atol=1e-9,rtol=0) and
            np.allclose(r.T@r,np.eye(3),atol=1e-6,rtol=0) and abs(np.linalg.det(r)-1)<1e-6,"非刚性变换")
    return m
def compute(tcp,xyz,objrot,surface,cfg,space,pick_space):
    """xyz is a camera-frame surface point in metres. Use original B compensation exactly once."""
    tool=matrix(cfg["camera_in_tool_m"])
    tcp=space.tcp(tcp,True)
    xyz=np.array(vec(xyz,3))
    require(.2<=xyz[2]<=.4,"识别表面超出原视觉深度范围")
    center=xyz-objrot.apply(vec(surface.tolist(),3))
    require(center[2]>0,"物体中心无效")
    target=np.eye(4);target[:3,:3]=objrot.as_matrix();target[:3,3]=center
    err=vec(cfg['error_offset_mm'],3)
    require(err==[0.,0.,15.] and scalar(cfg["approach_tool_z_mm"])==30.,"原配方发生变化")
    x,y,z=(np.array([7.,5.,-200.])+err)/1000.
    contact=np.array([[0,0,-1,-z],[-1,0,0,-x],[0,1,0,y],[0,0,0,1.]])
    offset=matrix((tool@target@contact).tolist())
    rr=Rotation.from_matrix(offset[:3,:3])
    require(abs(offset[2,0])<.999999,"相对欧拉角奇异")
    d=np.round(offset[:3,3]*1000.,2)
    rot=Rotation.from_euler("xyz",np.round(rr.as_euler("xyz",degrees=True),2),degrees=True)
    lim=cfg["limits"]
    require(np.linalg.norm(d)<=lim['max_visual_translation_mm'] and math.degrees(rot.magnitude())<=lim['max_visual_rotation_deg'],"超出原配方视觉限位")
    r0=rotation(tcp)
    position=np.array(tcp[:3])+r0.apply(d)
    attitude=r0*rot
    require(abs(attitude.as_matrix()[2,0])<.999999,"目标欧拉角奇异")
    angles=attitude.as_euler("xyz",degrees=True).tolist()
    down=attitude.apply([0.,0.,cfg["approach_tool_z_mm"]])
    require(down[2]<0,"接近方向错误")
    above=position.tolist()+angles
    below=(position+down).tolist()+angles
    space.tcp(above,True);space.tcp(below)
    pick_space.tcp(above);pick_space.tcp(below)
    return above,below
def route(arm,above,below,cfg):
    chain=[]
    def add(label,kind,target,travel=False):
        start=chain[-1]["end"] if chain else arm.current
        leg=arm.plan(start,label,kind,target,travel=travel)
        chain.append(leg)
    add("预抓悬停","MoveL",above,True)
    add("沿工具轴接近","MoveL",below)
    add("原路退回悬停","MoveL",above)
    ops=cfg['operation']
    add("原 AGV 撤离点","MoveJ",ops[PICK]['pos1'],True)
    add("原放置接近点","MoveJ",ops[PLACE]['pos1'],True)
    dest=ops[PLACE]['pos2']
    place=arm.fk(dest)
    pre=chain[-1]['end']['tl_cur_pos']
    require(place[2]<pre[2],"放置方向不符")
    add("直线放置","MoveL",place)
    require(dp.delta(chain[-1]['end']['jt_cur_pos'],dest)<=.5,"放置逆解与原构型不一致")
    add("沿原路上撤","MoveL",pre)
    require(dp.delta(chain[-1]['end']['jt_cur_pos'],ops[PLACE]['pos1'])<=.5,"撤离构型变化")
    add("原撤离点 1","MoveJ",ops[BACK]['pos1'],True)
    add("原撤离点 2","MoveJ",ops[BACK]['pos2'],True)
    return chain
def execute(args,log):
    cfg=recipe()
    space=limits(args,cfg)
    require(args.pick_box is not None,"缺本工位 --pick-box 区域")
    from arm_io import Space
    small=vec(args.pick_box)
    pick=Space(cfg,small,(small[2]+small[5])/2,args.speed)
    space.tcp(pick.lo+[0.,0.,0.]);space.tcp(pick.hi+[0.,0.,0.])
    rot,surface=geometry(args)
    mark,xyz,q,t=vision.load(args.batch,args.pose)
    above,below=compute(t,xyz,rot,surface,cfg,space,pick)
    print("独立核对相机安装、工具坐标系、表面偏置和本批识别点。未核实请退出。")
    print("核对图",ROOT/"sessions"/args.batch/"review.png")
    print("预抓与下探 TCP (mm,deg)",above,below)
    log('targets',session=mark['session'],above=above,below=below,object_rpy=args.object_rpy,surface_mm=args.surface_mm,pick_box=small)
    if not args.execute:
        print("仅预览，未连接运动或手部。")
        return
    hand_io.sources()
    hand=hand_io.Hand(log)
    try:
        with Arm(space,log) as arm:
            require(dp.delta(arm.current['jt_cur_pos'],q)<=.1 and close(arm.current['tl_cur_pos'],t,.5,.3),"当前姿态与识别时不同")
            chain=route(arm,above,below,cfg)
            for i in (1,2):chain[i]['pick_bounds']=(pick.lo,pick.hi)
            vision.fresh(mark)
            arm.guard=lambda:vision.fresh(mark)
            arm.approve("已核本工位标定、目标与全臂路径，手已空且张开。仅授权连接手部并开启反馈，会发送 CAN 配置和查询","CONNECT")
            hand.connect()
            def ready():
                vision.fresh(mark)
                hand.check()
            arm.guard=ready
            arm.approve("第一步，仅到预抓悬停，速度 "+str(args.speed)+"%。确认人已离开运动区域","HOVER")
            require(vision.load(args.batch,args.pose)[0]==mark,"识别记录变化")
            dp.save(ROOT/"sessions"/("used-"+mark['session']),dict(run=log.id,utc=dp.stamp()))
            arm.allowed=True
            arm.run_leg(chain[0])
            arm.approve("第二步，悬停目视核准后继续下探、抓放与撤离。开合分别确认","DESCEND")
            arm.run_leg(chain[1])
            hand.change(arm,True)
            arm.guard=hand.check
            arm.approve("确认三指确实夹持工件、未夹托座且可撤离","HELD")
            for leg in chain[2:6]:arm.run_leg(leg)
            hand.change(arm,False)
            arm.approve("确认物体已独立稳放，三指与工件已脱离，可沿预检路径撤离","CLEAR")
            for leg in chain[6:]:arm.run_leg(leg)
            arm.still(arm.current);hand.check()
            log("transfer_finished")
    finally:
        hand.close()
def main():
    p=argparse.ArgumentParser(description="T005 Fast-RUA 单批实测，无参不接设备。",allow_abbrev=False)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--observe",action="store_true",help="本机静止 RGB-D 和直连 Spark 单次视觉，须当前相机空闲")
    g.add_argument("--batch",help="本机 T005 视觉批次，默认只计算预览")
    p.add_argument("--pose",help="本次观察位的 T005 测姿文件名")
    p.add_argument("--object-rpy",nargs=3,type=float,help="实测相机系物体姿态 rx ry rz，单位度，Rz Ry Rx")
    p.add_argument("--surface-mm",nargs=3,type=float,help="物体系中心到识别实面的实测向量，单位 mm")
    p.add_argument("--pick-box",nargs=6,type=float,help="AGV 接近区基座系 TCP 下界三项及上界三项 mm")
    add_bounds(p)
    p.add_argument("--execute",action="store_true",help="进入真机前台逐阶段确认")
    a=p.parse_args()
    if a.execute and not a.batch:p.error("执行须指定本机新批次")
    if not a.observe and not a.batch:
        recipe();print("未选择批次，未连接设备、相机或 Spark。");return 0
    if not a.pose:p.error("须指定本次观察位 --pose")
    if a.observe:return session("observe",lambda log:vision.observe(a.pose,log))
    return session("transfer",lambda log:execute(a,log))
if __name__=="__main__":raise SystemExit(main())
