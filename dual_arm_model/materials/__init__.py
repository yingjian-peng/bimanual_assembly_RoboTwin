"""Sensor-independent material assignments. Linear RGB and mesh-local coordinates."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MATERIALS = json.loads((ROOT / "materials.json").read_text())
MAP = json.loads((ROOT / "robot_materials.json").read_text())
MESHES = MAP["meshes"]
STL = np.dtype("3f4,(3,3)f4,u2")


def finish(name):
    m = MATERIALS[name]
    return m["rgb"], m["metallic"], m["roughness"]


def srgb(linear):
    c = np.asarray(linear).clip(0, 1)
    return np.where(c <= .0031308, 12.92*c, 1.055*c**(1/2.4)-.055)


def arm_surface(path, rgb):
    r, _, b = rgb
    key = "blue" if b > r + .05 else "dark" if r < .08 else "light" if r > .31 else "grey"
    regions = []
    if path.parent.parent.name == "ur3" and key in ("light", "grey"):
        regions = MAP["ur3_ring_regions_mm"].get(path.stem, [])
    return MAP["arm"][key], regions


def ring_mask(regions, y, z):
    mask = np.zeros(np.broadcast_shapes(y.shape, z.shape), dtype=bool)
    for region in regions:
        mask |= ((y >= region.get("y_min", -np.inf)) & (y < region.get("y_max", np.inf))
                 & (z >= region.get("z_min", -np.inf)) & (z < region.get("z_max", np.inf)))
    return mask


def ring_map(vertices, regions, metal):
    """Project the joint seals onto existing faces without changing their topology."""
    yz = vertices[:, 1:3] * 1000
    lo = np.floor(yz.min(axis=0)) - 2
    width, height = (2 * (np.ceil(yz.max(axis=0)) + 2 - lo)).astype(int)
    z, y = np.ogrid[:height, :width]
    mask = ring_mask(regions, lo[0] + (y + .5) / 2, lo[1] + (z + .5) / 2)
    uv = ((yz - lo) * 2 / [width, height]).astype(np.float32)
    return uv, np.where(mask[..., None], finish(MAP["arm"]["ring"])[0], finish(metal)[0])


def _slots(section, axial, half_width):
    radius = np.abs(section).max(axis=2)
    return (np.ptp(axial, axis=1) > 1e-6) & (radius.mean(axis=1) < half_width - .0006)


def support_labels(path, triangles):
    """One material name per original triangle, independent of STL import order."""
    labels = np.full(len(triangles), MESHES[path.stem], dtype=object)
    if path.stem == "base_desk_159_5":
        posts = triangles[:, :, 2].max(axis=1) > -.22949
        xy = triangles[posts, :, :2]
        centers = np.sign(xy.mean(axis=1)) * [.045, .0475]
        slots = _slots(xy - centers[:, None], triangles[posts, :, 2], .015)
        labels[posts] = np.where(slots, MAP["profile_slot"], MAP["desk_posts"])
    elif path.stem in ("camera_stand", "post", "beam"):
        if path.stem == "camera_stand":
            def key(t):
                return tuple(sorted(map(tuple, np.rint(t * 1e6).astype(int))))
            pieces = {}
            for name in ("post", "beam", "bracket"):
                stl = np.fromfile(path.with_name(name + ".stl"), dtype=STL, offset=84)
                pieces.update((key(t), name) for t in stl["f1"])
            names = np.array([pieces[key(t)] for t in triangles])
        else:
            names = np.full(len(triangles), path.stem)
        labels[names == "bracket"] = MESHES["bracket"]
        for name, axis in (("post", 2), ("beam", 1)):
            selected = names == name
            if not selected.any():
                continue
            member = triangles[selected]
            section = np.delete(member, axis, axis=2)
            center = (section.max((0, 1)) + section.min((0, 1))) / 2
            slots = _slots(section - center, member[:, :, axis], .020)
            labels[selected] = np.where(slots, MAP["profile_slot"], MESHES[name])
    return labels
