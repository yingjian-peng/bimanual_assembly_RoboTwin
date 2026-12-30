"""MuJoCo classic renderer uses sRGB textures and specular/shininess."""
import io
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from . import MATERIALS, MESHES, STL, arm_surface, finish, ring_map, srgb, support_labels
from ..wrist_finish import ATLAS, obj_bytes


def material(asset, files, name, key=None, pixels=None):
    color, metallic, roughness = finish(name)
    key = key or name
    if asset.find(f"material[@name='{key}']") is not None:
        return key
    opts = dict(specular=str(.1 + .7 * metallic), shininess=str(1 - roughness))
    if pixels is not None:
        stream = io.BytesIO()
        Image.fromarray((srgb(pixels)*255).round().astype(np.uint8)).save(stream, format="PNG")
        files[key + ".png"] = stream.getvalue()
        ET.SubElement(asset, "texture", type="2d", name=key, file=key + ".png")
        opts["texture"] = key
    elif MATERIALS[name].get("atlas"):
        if ATLAS.name not in files:
            files[ATLAS.name] = ATLAS.read_bytes()
            ET.SubElement(asset, "texture", type="2d", name="wrist", file=ATLAS.name)
        opts["texture"] = "wrist"
    else:
        opts["rgba"] = " ".join(map(str, [*srgb(color), 1]))
    ET.SubElement(asset, "material", name=key, **opts)
    return key


def arm_obj(path, part, key, asset, files):
    (vertices, faces), (normals, indices), rgb = part
    name, regions = arm_surface(path, rgb)
    out = io.StringIO()
    np.savetxt(out, vertices, fmt="v %.10g %.10g %.10g")
    np.savetxt(out, normals, fmt="vn %.10g %.10g %.10g")
    if regions:
        uv, pixels = ring_map(vertices, regions, name)
        uv[:, 1] = 1 - uv[:, 1]
        np.savetxt(out, uv, fmt="vt %.9g %.9g")
        corners = np.stack((faces, faces, indices), axis=2)
        fmt = "f %d/%d/%d %d/%d/%d %d/%d/%d"
        mat = material(asset, files, name, key, pixels)
    else:
        corners = np.stack((faces, indices), axis=2)
        fmt = "f %d//%d %d//%d %d//%d"
        mat = material(asset, files, name)
    np.savetxt(out, corners.reshape(len(faces), -1) + 1, fmt=fmt)
    return out.getvalue().encode(), mat, len(faces)


def finish_supports(scene, files, stls):
    # Offline analysis can split the original STL into convex parts in decorate().
    # Only texture unchanged visual meshes, after those transformations.
    asset = scene.find("asset")
    for path, key in stls.items():
        if path.stem not in ("camera_stand", "base_desk_159_5", "post", "beam"):
            continue
        mesh = asset.find(f"mesh[@name='{key}']")
        geoms = scene.findall(f".//geom[@mesh='{key}']")
        if mesh is None or not geoms:
            continue
        raw = files[mesh.get("file")]
        triangles = np.frombuffer(raw, dtype=STL, offset=84)["f1"]
        names, index = np.unique(support_labels(path, triangles), return_inverse=True)
        # A flat colour per face with a UV seam at every material transition.
        uv = np.full((*triangles.shape[:2], 2), .5)
        uv[:, :, 0] = (index[:, None] + .5) / len(names)
        pixels = np.array([[finish(n)[0] for n in names]])
        mat = material(asset, files, MESHES[path.stem], key + "_finish", pixels)
        files[key + ".obj"] = obj_bytes(key, raw, uv)
        mesh.set("file", key + ".obj")
        for geom in geoms:
            geom.attrib.pop("rgba", None)
            geom.set("material", mat)
