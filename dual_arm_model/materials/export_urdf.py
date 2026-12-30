"""Bake colours into a standalone URDF and STL folder. Run from the repo root
with python -m dual_arm_model.materials.export_urdf [output_directory].
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np

from . import ROOT, MAP, MESHES, STL, arm_surface, finish, ring_mask, support_labels
from .dae_visual import visual_parts

MODEL = ROOT.parent


def split_at(triangles, axis, plane):
    """Split straddling visual faces at a paint boundary, retaining winding."""
    d = triangles[:, :, axis] - plane
    cut = (d.min(axis=1) < -1e-10) & (d.max(axis=1) > 1e-10)
    if not cut.any():
        return triangles
    # Rotate each triangle so A is the only vertex on its side of the plane.
    positive = d[cut] > 0
    first = np.argmax(positive == (positive.sum(axis=1) == 1)[:, None], axis=1)
    corners = (first[:, None] + np.arange(3)) % 3
    a, b, c = triangles[cut][np.arange(len(first))[:, None], corners].transpose(1, 0, 2)

    def intersection(end):
        t = (plane - a[:, axis]) / (end[:, axis] - a[:, axis])
        return a + (end - a) * t[:, None]

    ab, ac = intersection(b), intersection(c)
    pieces = np.concatenate([np.stack(p, axis=1) for p in ((a, ab, ac), (ab, b, c), (ab, c, ac))])
    return np.concatenate([triangles[~cut], pieces])


def surfaces(path):
    if path.suffix == ".stl":
        triangles = np.fromfile(path, dtype=STL, offset=84)["f1"]
        labels = support_labels(path, triangles)
        for name in np.unique(labels):
            yield name, triangles[labels == name]
        return
    for (vertices, faces), _, rgb in visual_parts(path):
        name, regions = arm_surface(path, rgb)
        triangles = vertices[faces]
        if regions:
            for field, value in sorted({item for box in regions for item in box.items()}):
                triangles = split_at(triangles, "xyz".index(field[0]), value / 1000)
            _, y, z = triangles.mean(axis=1).T * 1000
            ring = ring_mask(regions, y, z)
            if ring.any():
                yield MAP["arm"]["ring"], triangles[ring]
            triangles = triangles[~ring]
        if len(triangles):
            yield name, triangles


def write_stl(path, triangles):
    a, b, c = triangles.astype(np.float32).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normal, axis=1)
    valid = lengths > 0
    records = np.zeros(valid.sum(), dtype=STL)
    records["f0"] = normal[valid] / lengths[valid, None]
    records["f1"] = triangles[valid]
    path.write_bytes(struct.pack("<80sI", path.stem.encode(), len(records)) + records.tobytes())


def export(folder):
    if folder.resolve() == MODEL:
        raise ValueError("Choose a separate directory, not the source model.")
    robot = ET.parse(MODEL / "dual_pgi.urdf")
    visual_dir = folder / "visual"
    visual_dir.mkdir(parents=True, exist_ok=True)
    for config in (ROOT / "materials.json", MODEL / "d435_rgb.json", MODEL / "pregrasp.json"):
        shutil.copyfile(config, folder / config.name)
    meshes = {}
    for link in robot.findall("link"):
        for collision in link.findall("collision/geometry/mesh"):
            relative = collision.get("filename")
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(MODEL / relative, target)
        for visual in link.findall("visual"):
            path = MODEL / visual.find("geometry/mesh").get("filename")
            if path not in meshes:
                groups = {}
                for name, faces in surfaces(path):
                    groups.setdefault(name, []).append(faces)
                meshes[path] = {}
                for name, batches in groups.items():
                    stem = "_".join(path.relative_to(MODEL / "modules").with_suffix("").parts)
                    target = visual_dir / f"{stem}_{name}.stl"
                    write_stl(target, np.concatenate(batches))
                    meshes[path][name] = target.relative_to(folder).as_posix()
            link.remove(visual)
            for name, filename in meshes[path].items():
                item = deepcopy(visual)
                item.find("geometry/mesh").set("filename", filename)
                mat = item.find("material")
                if mat is None:
                    mat = ET.SubElement(item, "material")
                mat.clear()
                mat.set("name", name)
                ET.SubElement(mat, "color", rgba=" ".join(map(str, [*finish(name)[0], 1])))
                link.append(item)
    ET.indent(robot, space="  ")
    robot.write(folder / "dual_pgi.urdf", encoding="utf-8", xml_declaration=True)
    # A portable export may change visual meshes only.
    source = ET.parse(MODEL / "dual_pgi.urdf")
    exported = ET.parse(folder / "dual_pgi.urdf")
    for mesh in exported.findall(".//mesh"):
        if not (folder / mesh.get("filename")).is_file():
            raise FileNotFoundError(mesh.get("filename"))
    for doc in (source, exported):
        for link in doc.findall("link"):
            for visual in link.findall("visual"):
                link.remove(visual)
        ET.indent(doc)
    if ET.tostring(source.getroot()) != ET.tostring(exported.getroot()):
        raise ValueError("Non-visual URDF elements changed during export")
    print(folder / "dual_pgi.urdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=MODEL / "outputs/portable")
    parser.add_argument("--zip", action="store_true", help="also package the entire output folder")
    args = parser.parse_args()
    export(args.folder)
    if args.zip:
        print(shutil.make_archive(str(args.folder.parent / "dual_pgi_portable"), "zip",
                                  args.folder.parent, args.folder.name))
