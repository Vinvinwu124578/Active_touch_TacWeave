"""Live MuJoCo active-touch viewer; no video capture and no reconstruction."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time
import traceback

import mujoco as mj
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw

from .env import PROBES
from .policy import PPOProbePolicy
from .ur5 import UR5ActiveTouchEnv


PANEL_W, PANEL_H = 362, 302
PROBE_COLOR = np.array([.10, .75, .85, .85], dtype=np.float32)
CONTACT_COLOR = np.array([1., .55, .12, 1.], dtype=np.float32)


def probe_name(action):
    if action < 0:
        return "Waiting"
    x, y, z = PROBES[action].start
    if PROBES[action].axis[2] < -.8:
        return f"Top ({x * 1000:+.0f}, {y * 1000:+.0f}) mm"
    angle = np.degrees(np.arctan2(y, x)) % 360
    return f"Side {z * 1000:.0f} mm / {angle:.0f} deg"


class Restart(Exception):
    pass


class Closed(Exception):
    pass


class LiveEnv(UR5ActiveTouchEnv):
    def __init__(self, speed, log, budget=8):
        if not 1 <= budget <= len(PROBES):
            raise ValueError(f"Budget must be between 1 and {len(PROBES)} untried probes")
        super().__init__(budget=budget)
        self.speed, self.log_path = speed, log
        self.viewer = None
        self.paused = self.repeat = self.follow = self.closed = False
        self.trace = deque(maxlen=110)
        self.phase = "Ready"
        self.last_frame = -1.
        self.capture_count = 0
        self.episode = 0
        self.attempt = 0
        self.live_force = 0.
        self.hit_points = []
        self.result = "-"

    def log(self, event, **values):
        if self.log_path is not None:
            with self.log_path.open("a",encoding="utf-8") as f:
                f.write(json.dumps(dict(event=event, **values))+"\n")

    def key(self, code):
        if code == 32:                 # GLFW space
            self.paused = not self.paused
        elif code == ord("F"):
            self.follow = not self.follow
            self.camera_dirty = True
        elif code == ord("R"):
            self.repeat = True
        elif code == 256:              # GLFW escape
            self.closed = True

    def activate(self, viewer, renderer):
        self.viewer, self.renderer = viewer, renderer
        self.overview = mj.MjvCamera()
        self.overview.azimuth = -38
        self.overview.elevation = -28
        self.overview.lookat[:] = [.14,-.13,.12]
        self.overview.distance = 1.10
        self.closeup = mj.MjvCamera()
        self.closeup.azimuth = -36
        self.closeup.elevation = -24
        self.closeup.distance = .27
        self.inset_opts = mj.MjvOption()
        self.inset_opts.geomgroup[[3,5]] = 0
        with viewer.lock():
            viewer.opt.geomgroup[3] = 0
            viewer.opt.geomgroup[5] = 1
            for i in range(self.model.ngeom):
                g=self.model.geom(i)
                if g.group == 2 and "tactip" not in g.name and "tcp_link" not in g.name:
                    self.model.geom_group[i] = 5
        self.camera_dirty = True
        self.recapture_clock()

    def recapture_clock(self):
        self.sim_anchor = float(self.data.time)
        self.clock_anchor = time.perf_counter()
        self.last_frame = self.sim_anchor - 1.

    def _begin_probe(self, axis):
        super()._begin_probe(axis)
        self.moves = 0
        self.phase = "Transit to pre-contact"
        self.first_hit_logged = False
        self.present(force=True)

    def _move(self, goal, speed, listener=None):
        self.moves += 1
        phase = {1:"Transit to pre-contact",2:"Orient and approach",
                 3:"Probing along tool axis",4:"Contact / limited indentation"}
        self.phase = phase.get(self.moves,self.phase)
        return super()._move(goal,speed,listener)

    def _contact(self, axis, u, v):
        result = super()._contact(axis,u,v)
        if result[0] is not None and not self.first_hit_logged:
            self.first_hit_logged = True
            self.phase = "TacTip contact"
            self.log("first_contact",episode=self.episode,attempt=self.attempt,
                     sim_s=float(self.data.time),xyz_m=result[0].tolist(),force_n=result[2])
            self.present(force=True)
        return result

    def _retreat(self, start, above, transit_blocked):
        self.phase = "Blocked: retracting" if transit_blocked or self._forbidden_contact() else "Retracting"
        self.present(force=True)
        return super()._retreat(start,above,transit_blocked)

    def _actuate(self, q, listener):
        stopped = super()._actuate(q,listener)
        self.present()
        return stopped

    def _force(self):
        total = 0.
        for i,c in enumerate(self.data.contact[:self.data.ncon]):
            if {c.geom1,c.geom2} == {self.tip,self.target}:
                wrench=np.zeros(6)
                mj.mj_contactForce(self.model,self.data,i,wrench)
                total+=max(0.,wrench[0])
        return float(total)

    def _panel(self):
        tip = self._tcp()
        z = self.data.site_xmat[self.site].reshape(3,3)[:,2]
        self.closeup.lookat[:] = tip-.025*z
        self.renderer.update_scene(self.data,camera=self.closeup,scene_option=self.inset_opts)
        panel=Image.new("RGB",(PANEL_W,PANEL_H),"#f6fafb")
        panel.paste(Image.fromarray(self.renderer.render()).convert("RGB"),(0,24))
        draw=ImageDraw.Draw(panel)
        draw.rectangle((0,0,PANEL_W-1,23),fill="#113542")
        draw.text((10,6),"LIVE TAC TIP  |  external close-up",fill="white")
        draw.text((10,221),f"Simulated normal force   {self.live_force:5.2f} N",fill="#123646")
        lo, hi = 246, 292
        baseline=max(5.,max(self.trace,default=0.))
        draw.line((11,hi,PANEL_W-11,hi),fill="#a7b9be")
        draw.line((11,lo,11,hi),fill="#a7b9be")
        pts=[(11+i*(PANEL_W-24)/109,hi-(hi-lo)*f/baseline) for i,f in enumerate(self.trace)]
        if len(pts)>1:
            draw.line(pts, fill="#007e72", width=2)
        return panel

    def _paint_probes(self, scene):
        if scene is None:
            return
        scene.ngeom = 0
        if self.action >= 0:
            probe = PROBES[self.action]
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                           np.eye(3).ravel(), PROBE_COLOR)
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, .0015, probe.start, probe.limit)
            scene.ngeom += 1
        for point in self.hit_points:
            if scene.ngeom >= scene.maxgeom:
                break
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .003), point,
                           np.eye(3).ravel(), CONTACT_COLOR)
            scene.ngeom += 1

    def _paint(self):
        h = self.viewer
        self.live_force = self._force()
        if not self.paused:
            self.trace.append(self.live_force)
        with h.lock():
            self._paint_probes(h.user_scn)
            if self.follow:
                h.cam.lookat[:]=self._tcp()
                h.cam.distance=.30
                if self.camera_dirty:
                    h.cam.azimuth=-38
                    h.cam.elevation=-26
            elif self.camera_dirty:
                for name in ("azimuth","elevation","distance"):
                    setattr(h.cam,name,getattr(self.overview,name))
                h.cam.lookat[:]=self.overview.lookat
            self.camera_dirty=False
        v = h.viewport
        if v is not None and v.width>310 and v.height>210:
            panel=self._panel()
            w=min(PANEL_W,int(v.width*.41))
            size=(w,round(w*PANEL_H/PANEL_W))
            if size != panel.size:
                panel=panel.resize(size,Image.Resampling.LANCZOS)
            h.set_images((mj.MjrRect(v.left+v.width-size[0]-10,v.bottom+10,*size),np.asarray(panel)))
        h.set_texts([
            (mj.mjtFontScale.mjFONTSCALE_150,mj.mjtGridPos.mjGRID_TOPLEFT,
             "UR5 active touch\nMode\nTarget prior\nEpisode\nPPO probe\nLast result\nStatus\nSim time",
             "Live MuJoCo\n"+("Free body" if self.mobile else "Fixed body")
             +f"\nUnknown shape and pose\n{self.episode}\n"
             +probe_name(self.action)+f" ({self.attempt}/{self.budget})\n"
             +f"{self.result}\n"
             +("Paused" if self.paused else self.phase)+f"\n{self.data.time:.2f} s"),
            (mj.mjtFontScale.mjFONTSCALE_100,mj.mjtGridPos.mjGRID_BOTTOMLEFT,
             "Space: pause    F: follow tip    R: new target    Esc: quit\nCyan: planned probe    Orange: measured contacts    No reconstruction",
             ""),
        ])
        h.sync()
        self.capture_count+=1
        if self.capture_count==1:
            self.log("viewer_ready",model="ur5_tactip",width=v.width if v else None,
                     height=v.height if v else None,mode="mobile" if self.mobile else "fixed",
                     episode=self.episode, target_prior="workspace_only", policy="ppo_untried")

    def present(self, force=False):
        h=self.viewer
        if self.closed or not h.is_running():
            raise Closed
        if self.repeat:
            raise Restart
        if self.paused:
            t0=time.perf_counter()
            while self.paused:
                if self.closed or not h.is_running():
                    raise Closed
                if self.repeat:
                    raise Restart
                self._paint()
                time.sleep(.07)
            self.clock_anchor+=time.perf_counter()-t0
        sim=float(self.data.time)
        if force or sim-self.last_frame>=1./28.:
            remaining=self.clock_anchor+(sim-self.sim_anchor)/self.speed-time.perf_counter()
            if remaining>0:
                time.sleep(remaining)
            self._paint()
            self.last_frame=sim

    def idle(self, seconds):
        start=time.perf_counter()
        while time.perf_counter()-start<seconds:
            self.present(force=True)
            time.sleep(.05)

    def new_episode(self, *, seed=None, mobile=False):
        obs, info = self.reset(seed=seed, options={"mobile": mobile})
        self.trace.clear()
        self.hit_points.clear()
        self.result="-"
        self.episode+=1
        self.capture_count=0
        self.attempt=0
        self.action=-1
        self.phase="Ready"
        self.repeat=False
        return obs, info


def run(args):
    if args.speed <= 0:
        raise ValueError("Playback rate must be positive")
    env=LiveEnv(args.speed,args.log,args.budget)
    policy=PPOProbePolicy.load(args.ppo, env.observation_space, env.action_space)
    env.log("policy_loaded", checkpoint=str(args.ppo), trained_steps=policy.model.num_timesteps)
    while not env.closed:
        obs,_=env.new_episode(seed=args.seed if env.episode == 0 else None, mobile=args.mode=="mobile")
        # The passive viewer and renderer are bound to the compiled model for this episode.
        try:
            with mj.Renderer(env.model,width=PANEL_W,height=196) as renderer:
                with mj.viewer.launch_passive(env.model,env.data,key_callback=env.key,
                                              show_left_ui=False,show_right_ui=False) as viewer:
                    env.activate(viewer,renderer)
                    env.idle(.8)
                    env.recapture_clock()
                    for i in range(1, env.budget + 1):
                        a=policy.choose(obs)
                        env.attempt,env.action=i,a
                        env.log("policy_decision",episode=env.episode,attempt=i,probe=a,
                                previous_probes=np.flatnonzero(obs["attempted"]).tolist(),
                                surface_cells=int(np.count_nonzero(obs["map"][1])),
                                free_cells=int(np.count_nonzero(obs["map"][0])),
                                tactile_contact_frames=int(np.count_nonzero(obs["tactile"][:, -1])))
                        obs,_,done,truncated,info=env.step(a)
                        if info["hit_xyz_m"] is not None:
                            env.hit_points.append(np.asarray(info["hit_xyz_m"]))
                        env.result="Blocked" if info["blocked"] else "Contact" if info["contact"] else "Miss"
                        env.log("probe_complete", episode=env.episode,attempt=i,**info)
                        if done or truncated:
                            break
                    env.phase="Episode complete; sampling next target"
                    env.log("episode_complete",episode=env.episode,frames=env.capture_count,
                            contacts=len(env.hit_points),sim_s=float(env.data.time))
                    env.idle(2.)
        except Restart:
            continue
        except Closed:
            break
    env.log("viewer_closed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("fixed","mobile"),default="fixed")
    p.add_argument("--ppo",type=Path,required=True,help="Trained UR5 PPO checkpoint (.zip)")
    p.add_argument("--budget",type=int,default=8,help="Probes per target; match the training budget")
    p.add_argument("--seed",type=int,help="Reproduce the sequence of hidden targets")
    p.add_argument("--speed",type=float,default=1.)
    p.add_argument("--log",type=Path)
    a=p.parse_args()
    try:
        run(a)
    except Exception:
        if a.log is not None:
            with a.log.open("a",encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
        raise
