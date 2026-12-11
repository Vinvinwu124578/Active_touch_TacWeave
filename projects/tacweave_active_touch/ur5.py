"""UR5/TacTip backend using the repository's saved MuJoCo scene."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .env import ActiveTouchEnv, DT, PARK, mjcf
from .scene import asset_root, robot_scene


DEFAULT_TEMPLATE = None
JOINTS = tuple("ur5_" + name + "_joint" for name in
               ("base", "shoulder", "elbow", "wrist_1", "wrist_2", "wrist_3"))
HOME = np.array([.166827, -2.16515, -1.64365, -.90317, 1.57315, 1.74001])
TIP = "ur5_ur5_collision_tactip_tip_link_0_collision"


def resolve_mesh(filename, template):
    path = template.parent / filename
    if path.is_file():
        return path.resolve()
    relative = filename.replace("\\", "/")
    marker = "/tactile_gym/assets/"
    if marker in relative:
        relative = relative.split(marker, 1)[1]
    if relative.startswith("robot_assets/"):
        path = asset_root() / relative
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Missing mesh {filename} for {template}")


@lru_cache(maxsize=4)
def template_text(path):
    root = robot_scene() if path is None else ET.parse(path).getroot()
    world = root.find("worldbody")
    old = world.find("body[@name='object']")
    arm = world.find("body[@name='ur5_world']")
    if arm is None:
        raise ValueError("Expected the repository UR5+TacTip scene")
    asset = root.find("asset")
    object_meshes = set()
    if old is not None:
        object_meshes = {g.get("mesh") for g in old.iter("geom")}
        world.remove(old)
    for m in list(asset.findall("mesh")):
        if m.get("name") in object_meshes:
            asset.remove(m)
            continue
        filename = m.get("file")
        if filename and path is not None:
            m.set("file", resolve_mesh(filename, path).as_posix())
    arm.set("pos", ".31 -.40 -.06")
    for body in arm.iter("body"):
        body.set("gravcomp", "1")
    for geom in arm.iter("geom"):
        if geom.get("group") == "2":
            geom.set("mass", "0")
    tip = arm.find(f".//geom[@name='{TIP}']")
    tip.set("name", "probe")
    tip.set("priority", "1")
    tip.set("solref", ".044 1")
    tip.set("solimp", ".60 .88 .004")
    tip.set("friction", ".55 .004 .001")
    tip.set("rgba", ".10 .58 .51 1")
    for joint in arm.iter("joint"):
        joint.set("range", "-6.28318531 6.28318531")
    act = ET.SubElement(root, "actuator")
    for i, name in enumerate(JOINTS):
        kp, kv, lim = (1300, 58, 150) if i < 3 else (520, 28, 36)
        ET.SubElement(act, "position", name=f"position_{name}", joint=name,
                      kp=str(kp), kv=str(kv), forcerange=f"-{lim} {lim}")
    root.find("option").attrib.update(gravity="0 0 -9.81", timestep=str(DT), integrator="implicitfast")
    root.set("model", "tacweave_active_touch_ur5")
    ET.SubElement(world, "geom", name="table", type="box", pos="0 0 -.021",
                  size=".235 .235 .021", rgba=".83 .85 .86 1")
    ET.SubElement(world, "camera", name="active_overview", pos=".82 -.84 .66",
                  xyaxes=".735 .678 0 -.333 .361 .871", fovy="45")
    return ET.tostring(root, encoding="unicode")


def orientation(axis, roll=0.):
    z = np.asarray(axis)
    up = np.array([0., 0., 1.]) if abs(z[2]) < .8 else np.array([1., 0., 0.])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    matrix = np.column_stack((c*x+s*y, -s*x+c*y, z)).reshape(-1)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, matrix)
    return quat


class UR5ActiveTouchEnv(ActiveTouchEnv):
    """Position-controlled six joint UR5, with physical TacTip contacts."""
    def __init__(self, *args, template=DEFAULT_TEMPLATE, **kwargs):
        super().__init__(*args, **kwargs)
        self.template = None if template is None else Path(template).resolve(strict=True)

    def _make_model(self, *params):
        root = ET.fromstring(template_text(self.template))
        source = ET.fromstring(mjcf(*params))
        src_world, world = source.find("worldbody"), root.find("worldbody")
        world.find("geom[@name='table']").set("friction", src_world.find("geom").get("friction"))
        world.append(src_world.find("body[@name='target']"))
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def _setup_robot(self):
        self.site = self.model.site("tactip_tip_site").id
        joints = [self.model.joint(name).id for name in JOINTS]
        self.q_indices = self.model.jnt_qposadr[joints]
        self.d_indices = self.model.jnt_dofadr[joints]
        self.arm_geoms = {g.id for g in
                          (self.model.geom(i) for i in range(self.model.ngeom))
                          if g.name.startswith("ur5_") or g.id == self.tip}
        self.ik_data = mj.MjData(self.model)
        self.jp = np.zeros((3, self.model.nv))
        self.jr = np.zeros_like(self.jp)
        self.park_quat = orientation([0., 0., -1.])
        q = self._ik(PARK, self.park_quat, HOME, 200)
        if q is None:
            raise RuntimeError("UR5 cannot reach the designated home TCP pose")
        self.data.qpos[self.q_indices] = self.data.ctrl[:] = q
        self.q_cmd = q
        self.route = []
        self.failure = None
        mj.mj_forward(self.model, self.data)

    def _ik(self, goal, quat, q0, steps=36):
        data = self.ik_data
        data.qpos[:] = self.data.qpos
        q = np.asarray(q0).copy()
        cur, neg, dq = np.empty(4), np.empty(4), np.empty(4)
        rot = np.empty(3)
        for _ in range(steps):
            data.qpos[self.q_indices] = q
            mj.mj_kinematics(self.model, data)
            mj.mj_comPos(self.model, data)
            pos = goal - data.site_xpos[self.site]
            mj.mju_mat2Quat(cur, data.site_xmat[self.site])
            mj.mju_negQuat(neg, cur)
            mj.mju_mulQuat(dq, quat, neg)
            mj.mju_quat2Vel(rot, dq, 1.)
            if np.linalg.norm(pos) < .00045 and np.linalg.norm(rot) < .012:
                return q
            mj.mj_jacSite(self.model, data, self.jp, self.jr, self.site)
            j = np.concatenate((self.jp[:, self.d_indices], .26*self.jr[:, self.d_indices]), axis=0)
            error = np.concatenate((pos, .26*rot))
            lhs = np.einsum("ki,kj->ij",j,j) + .0009*np.eye(6)
            rhs = np.einsum("ki,k->i",j,error)
            delta = np.empty(6)
            mj.mju_cholFactor(lhs, 1e-12)
            mj.mju_cholSolve(delta, lhs, rhs)
            q = np.clip(q + np.clip(delta, -.15, .15), -6.28, 6.28)
        return None

    def _tcp(self):
        return self.data.site_xpos[self.site]

    def _command_xyz(self):
        return self.last_command

    def _free_sample(self, axis):
        return self._tcp()

    def _probe_speed(self):
        return .028

    def _begin_probe(self, axis):
        self.axis = axis
        self.oriented = False
        self.route = [self.q_cmd.copy()]
        self.last_command = self._tcp().copy()
        self.failure = None
        self.peak_joint_motion = 0.

    def _pairs(self):
        return {frozenset((int(c.geom1), int(c.geom2))) for c in self.data.contact[:self.data.ncon]
                if c.geom1 in self.arm_geoms or c.geom2 in self.arm_geoms}

    def _transit_blocked(self):
        return bool(self._pairs())

    def _forbidden_contact(self):
        return bool(self._pairs() - {frozenset((self.tip,self.target))})

    def _motion_fault(self):
        return self.failure is not None

    def _known_clear(self, q0, q1, samples):
        """Check the table and self-collision only; never plan against the hidden target."""
        scratch = self.ik_data
        scratch.qpos[:] = self.data.qpos
        for f in np.linspace(0., 1., samples):
            scratch.qpos[self.q_indices] = (1-f)*q0+f*q1
            mj.mj_fwdPosition(self.model, scratch)
            for c in scratch.contact[:scratch.ncon]:
                if self.target not in (c.geom1,c.geom2) and (
                        c.geom1 in self.arm_geoms or c.geom2 in self.arm_geoms):
                    return False
        return True

    def _actuate(self, q, listener):
        self.data.ctrl[:] = q
        self.q_cmd = q.copy()
        mj.mj_step(self.model, self.data)
        self.peak_joint_motion = max(self.peak_joint_motion, float(
            np.linalg.norm(self.data.qpos[self.q_indices] - self.route[0])))
        return listener is not None and listener()

    def _segment(self, q, seconds, listener, goal=None):
        start = self.q_cmd.copy()
        delta = q - start
        n = max(1, int(np.ceil(max(seconds, float(np.max(np.abs(delta)))/1.25) / DT)))
        xyz0 = self.last_command.copy()
        for k in range(1,n+1):
            f = k/n
            if goal is not None:
                self.last_command = xyz0 + f * (goal - xyz0)
            ctrl = start+f*delta
            self.route.append(ctrl)
            if self._actuate(ctrl, listener):
                return True
        return False

    def _move(self, goal, speed, listener=None):
        if not self.oriented:
            proposals = []
            for roll in (0., np.pi/2, -np.pi/2, np.pi):
                quat = orientation(self.axis, roll)
                q = self._ik(goal, quat, self.q_cmd, 115)
                if q is not None:
                    proposals.append((float(np.linalg.norm(q-self.q_cmd)),q,quat))
            if not proposals:
                self.failure = "precontact_ik"
                return True
            for _,q,quat in sorted(proposals, key=lambda p:p[0]):
                if self._known_clear(self.q_cmd,q,24):
                    self.probe_quat = quat
                    break
            else:
                self.failure = "precontact_collision"
                return True
            self.oriented = True
            stopped = self._segment(q, np.linalg.norm(goal-self.last_command)/speed, listener, goal)
            if stopped:
                return True
            for _ in range(17):
                if self._actuate(q, listener):
                    return True
            return False
        start = self.last_command.copy()
        d = goal-start
        count = max(1, int(np.ceil(np.linalg.norm(d)/.004)))
        for k in range(1,count+1):
            waypoint = start + k/count*d
            q = self._ik(waypoint, self.probe_quat, self.q_cmd)
            if q is None:
                self.failure = "cartesian_ik"
                return True
            if self._segment(q, np.linalg.norm(waypoint-self.last_command)/speed, listener, waypoint):
                return True
        return False

    def _retreat(self, start, above, transit_blocked):
        # Reverse exactly the executed command history, including a partial approach.
        tolerated = self._pairs() - {frozenset((self.tip,self.target))}
        for q in reversed(self.route):
            self._actuate(q, None)
            pairs = self._pairs() - {frozenset((self.tip,self.target))}
            if pairs - tolerated:
                self.failure = "retreat_collision"
                return True
            tolerated &= pairs
        for _ in range(75):
            self._actuate(self.route[0], None)
        if self._transit_blocked() or np.linalg.norm(self._tcp()-PARK)>.012:
            self.failure = "retreat_tracking"
            return True
        return False

    def _diagnostics(self):
        return {"backend": "ur5_tactip", "ur5_motion_fault": self.failure,
                "ur5_joint_motion_rad": self.peak_joint_motion,
                "ur5_park_error_m": float(np.linalg.norm(self._tcp()-PARK))}
