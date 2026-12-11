"""Build the simulation model from the upstream Tactile Gym URDF at runtime."""

from importlib.util import find_spec
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STANDARD_URDF = Path("robot_assets/ur5/tactip/ur5_with_standard_tactip.urdf")


def asset_root():
    override = os.environ.get("TACTILE_GYM_ASSETS")
    if override:
        candidates = [Path(override)]
    else:
        candidates = [ROOT / "vendor/tactile_gym/tactile_gym/assets"]
        package = find_spec("tactile_gym")
        if package and package.origin:
            candidates.append(Path(package.origin).parent / "assets")
    for root in candidates:
        if (root / STANDARD_URDF).is_file():
            return root
    raise FileNotFoundError("Missing Tactile Gym URDF. Run python scripts/fetch_assets.py "
                            "or set TACTILE_GYM_ASSETS to the upstream tactile_gym/assets directory.")


def vec(text):
    return np.asarray(text.split(), dtype=np.float32)


def fmt(values):
    return " ".join(f"{x:.8g}" for x in values)


def pose(element):
    origin = element.find("origin")
    if origin is None:
        return {"pos": "0 0 0", "quat": "1 0 0 0"}
    r, p, y = [float(x) * .5 for x in vec(origin.get("rpy", "0 0 0"))]
    cr, cp, cy = (math.cos(x) for x in (r, p, y))
    sr, sp, sy = (math.sin(x) for x in (r, p, y))
    q = np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                  cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy], dtype=np.float32)
    return {"pos": fmt(vec(origin.get("xyz", "0 0 0"))), "quat": fmt(q / np.linalg.norm(q))}


def robot_scene():
    source = asset_root() / STANDARD_URDF
    urdf = ET.parse(source).getroot()
    links = {link.get("name"): link for link in urdf.findall("link")}
    children = {}
    for joint in urdf.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    root = ET.Element("mujoco", model="ur5_tactip")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", boundmass=".001",
                  boundinertia=".001", balanceinertia="true")
    ET.SubElement(root, "option")
    palette = {"tactip_body_link": ".8 .8 .8 .92", "tactip_tip_link": "0 0 0 .92"}
    asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
    ET.SubElement(asset, "texture", name="background_skybox", type="skybox",
                  builtin="gradient", rgb1=".88 .94 1", rgb2=".88 .94 1",
                  width="64", height="64")
    ET.SubElement(world, "light", name="key", pos="0 -1.2 1.4", dir="0 1 -1", diffuse=".8 .8 .8")
    meshes = {}

    def emit(parent, link, joint=None):
        body = ET.SubElement(parent, "body", name=f"ur5_{link}", **(pose(joint) if joint is not None else {}))
        if joint is not None and joint.get("type") != "fixed":
            if joint.get("type") != "revolute":
                raise ValueError(f"Unsupported joint type in {source}: {joint.get('type')}")
            limit = joint.find("limit")
            ET.SubElement(body, "joint", name=f"ur5_{joint.get('name')}", type="hinge",
                          axis=joint.find("axis").get("xyz"), damping="1", armature=".01",
                          limited="true", range=f"{limit.get('lower')} {limit.get('upper')}")
        if link == "tactip_body_link":
            tcp = next(j for j in children[link] if j.find("child").get("link") == "tcp_link")
            ET.SubElement(body, "site", name="tactip_tip_site", size=".006", rgba="1 .1 .1 1", **pose(tcp))
            ET.SubElement(body, "camera", name="tactip_internal_camera", pos="0 0 .03",
                          xyaxes="0 1 0 1 0 0", fovy="60")
        for kind in ("visual", "collision"):
            for i, shape in enumerate(links[link].findall(kind)):
                attrs = pose(shape)
                geometry = shape.find("geometry")
                mesh = geometry.find("mesh")
                sphere = geometry.find("sphere")
                if mesh is not None:
                    filename = mesh.get("filename").replace("\\", "/")
                    path = (source.parent.parent / filename).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing URDF mesh: {path}")
                    scale = fmt(vec(mesh.get("scale", "1 1 1")))
                    key = (path, scale)
                    if key not in meshes:
                        meshes[key] = f"mesh_{len(meshes):04d}_{path.stem}"
                        ET.SubElement(asset, "mesh", name=meshes[key], file=path.as_posix(), scale=scale)
                    attrs.update(type="mesh", mesh=meshes[key])
                elif sphere is not None:
                    attrs.update(type="sphere", size=sphere.get("radius"))
                else:
                    raise ValueError(f"Unsupported geometry on {link} in {source}")
                collision = kind == "collision"
                ET.SubElement(body, "geom", name=f"ur5_ur5_{kind}_{link}_{i}_{kind}",
                              group="3" if collision else "2",
                              contype="1" if collision else "0", conaffinity="1" if collision else "0",
                              rgba=".18 .42 .95 .22" if collision else palette.get(link, ".78 .82 .86 1"),
                              **attrs)
        for child in children.get(link, ()):
            emit(body, child.find("child").get("link"), child)

    # Use the same mesh-derived inertia convention as the original scene.
    emit(world, "world")
    return root
