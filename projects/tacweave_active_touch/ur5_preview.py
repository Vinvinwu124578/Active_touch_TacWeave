"""Render actual trajectory snapshots from a UR5 side-touch rollout."""
from pathlib import Path
import sys

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .ur5 import UR5ActiveTouchEnv


class Recorder(UR5ActiveTouchEnv):
    def _begin_probe(self, axis):
        super()._begin_probe(axis)
        self.moves = 0
        self.start_pose = None
        self.contact_pose = None

    def _move(self, goal, speed, listener=None):
        self.moves += 1
        stopped = super()._move(goal,speed,listener)
        if self.moves == 2 and not stopped:
            self.start_pose = self.data.qpos.copy()
        return stopped

    def _contact(self, axis, u, v):
        reading = super()._contact(axis,u,v)
        if reading[0] is not None and self.contact_pose is None:
            self.contact_pose = self.data.qpos.copy()
        return reading


def render(out):
    env = Recorder(budget=1)
    env.reset(seed=9, options={"shape":"box","mobile":False})
    d=env.step(12)[-1]
    assert d["contact"] and not d["retreat_failed"] and env.start_pose is not None
    poses = [env.start_pose,env.contact_pose,env.data.qpos.copy()]
    canvas=Image.new("RGB",(1420,455),"#f9fbfb")
    draw=ImageDraw.Draw(canvas)
    bold="C:/Windows/Fonts/msyhbd.ttc"
    normal="C:/Windows/Fonts/msyh.ttc"
    title=ImageFont.truetype(bold,30)
    small=ImageFont.truetype(normal,17)
    draw.text((20,16),"UR5 + TacTip：实跑侧向探触",fill="#163541",font=title)
    draw.text((21,59),"MuJoCo 关节位置控制  |  固定盒体  |  不运行重建",fill="#486070",font=small)
    opts=mj.MjvOption()
    opts.geomgroup[3]=0
    view=mj.MjvCamera()
    view.azimuth=-38
    view.elevation=-28
    view.lookat[:]=[.14,-.13,.12]
    view.distance=1.14
    with mj.Renderer(env.model,width=454,height=302) as renderer:
        for k,(pose,title_text) in enumerate(zip(poses,("01  预接触","02  侧面接触","03  退回待机"),strict=True)):
            env.data.qpos[:]=pose
            mj.mj_forward(env.model,env.data)
            renderer.update_scene(env.data,camera=view,scene_option=opts)
            if k == 1:
                import numpy as np

                scene = renderer.scene
                slot = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(slot,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,.007),
                                np.asarray(d["hit_xyz_m"]),np.eye(3).ravel(),
                                np.asarray([1.,.43,.06,1.],dtype=np.float32))
                scene.ngeom += 1
            im=Image.fromarray(renderer.render()).convert("RGB")
            x=20+k*468
            canvas.paste(im,(x,93))
            draw.text((x,409),title_text,fill="#00675c",font=title)
    canvas.save(out)


if __name__=="__main__":
    render(Path(sys.argv[1]))
