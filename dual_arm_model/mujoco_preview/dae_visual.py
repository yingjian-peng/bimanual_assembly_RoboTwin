"""Read the Blender COLLADA subset used by the bundled UR arm visuals."""
import io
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
                stream = io.StringIO()
                # Reindex only the vertices used by this material, keeping all corners.
                def write(kind, label, values):
                    used, remap = np.unique(indices[:, int(inputs[kind].get("offset"))], return_inverse=True)
                    np.savetxt(stream, values[used], fmt=label + " %.10g %.10g %.10g")
                    return remap + 1

                v = write("VERTEX", "v", positions @ linear.T + matrix[:3, 3])
                normals = normals @ np.linalg.inv(linear)
                normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-15)
                n = write("NORMAL", "vn", normals)
                faces = np.column_stack((v, n)).reshape(-1, 6)
                np.savetxt(stream, faces, fmt="f %d//%d %d//%d %d//%d")
                effect = ids[materials[part.get("material")].find("instance_effect").get("url")]
                # Blender stores linear diffuse colors. Map them to display RGB.
                rgba = np.fromstring(effect.findtext(".//diffuse/color"), sep=" ")
                rgb = rgba[:3].clip(0, 1)
                rgba[:3] = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
                yield stream.getvalue().encode(), " ".join(map(str, rgba.tolist())), len(faces)
