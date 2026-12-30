"""Read the Blender COLLADA subset used by the bundled UR arm visuals."""
import xml.etree.ElementTree as ET
import numpy as np


def visual_parts(path):
    root = ET.parse(path)
    for item in root.iter():
        item.tag = item.tag.split("}")[-1]
    ids = {"#" + x.get("id"): x for x in root.iter() if x.get("id")}
    if root.findtext("asset/up_axis") != "Z_UP" or float(root.find("asset/unit").get("meter")) != 1:
        raise ValueError(f"Unexpected units or axes in {path}")

    def vectors(ref):
        return np.fromstring(ids[ref].findtext("float_array"), sep=" ").reshape(-1, 3)

    for node in root.findall(".//visual_scene/node"):
        for instance in node.findall("instance_geometry"):
            matrix = np.fromstring(node.findtext("matrix"), sep=" ").reshape(4, 4)
            linear = matrix[:3, :3]
            mesh = ids[instance.get("url")].find("mesh")
            materials = {m.get("symbol"): ids[m.get("target")]
                         for m in instance.findall(".//instance_material")}
            for part in mesh.findall("triangles") + mesh.findall("polylist"):
                if any(n != "3" for n in part.findtext("vcount", "").split()):
                    raise ValueError(f"Non-triangular surface in {path}")
                inputs = {i.get("semantic"): i for i in part.findall("input")}
                width = 1 + max(int(i.get("offset")) for i in inputs.values())
                indices = np.fromstring(part.findtext("p"), dtype=int, sep=" ").reshape(-1, width)
                if len(indices) != 3 * int(part.get("count")):
                    raise ValueError(f"Face count mismatch in {path}")
                vertices = ids[inputs["VERTEX"].get("source")]
                positions = vectors(vertices.find("input[@semantic='POSITION']").get("source"))
                normals = vectors(inputs["NORMAL"].get("source"))
                def subset(kind, values):
                    used, remap = np.unique(indices[:, int(inputs[kind].get("offset"))], return_inverse=True)
                    return values[used], remap.reshape(-1, 3)

                normals = normals @ np.linalg.inv(linear)
                normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-15)
                effect = ids[materials[part.get("material")].find("instance_effect").get("url")]
                rgb = np.fromstring(effect.findtext(".//diffuse/color"), sep=" ")[:3]
                yield (subset("VERTEX", positions @ linear.T + matrix[:3, 3]),
                       subset("NORMAL", normals), rgb)
