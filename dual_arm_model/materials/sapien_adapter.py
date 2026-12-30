"""Apply the shared finish once, immediately after creating a SAPIEN robot."""
from pathlib import Path
import numpy as np
import sapien

from . import MATERIALS, MESHES, arm_surface, finish, ring_map, support_labels
from ..wrist_finish import ATLAS, texture_uv


def _texture(values, levels=1):
    rgba = np.ones((*values.shape[:2], 4), dtype=np.float32)
    rgba[..., :3] = values
    return sapien.render.RenderTexture2D((rgba * 255).astype(np.uint8), "R8G8B8A8Unorm", mipmap_levels=levels)


def _apply(part, path, atlas):
    m = part.material
    if path.suffix == ".dae":
        name, regions = arm_surface(path, m.base_color[:3])
        color, metal, rough = finish(name)
        if regions:
            uv, rgb = ring_map(part.vertices, regions, name)
            part.set_vertex_uv(uv)
            m.base_color_texture = _texture(rgb, 3)
            color = [1, 1, 1]
    elif path.stem in MESHES:
        name = MESHES[path.stem]
        color, metal, rough = finish(name)
        faces = part.triangles
        if MATERIALS[name].get("atlas"):
            uv = np.empty((len(part.vertices), 2), dtype=np.float32)
            uv[faces] = texture_uv(path.stem, part.vertices[faces])
            part.set_vertex_uv(uv)
            m.base_color_texture = atlas
            color = [1, 1, 1]
        elif path.stem in ("camera_stand", "base_desk_159_5"):
            labels = support_labels(path, part.vertices[faces])
            names, index = np.unique(labels, return_inverse=True)
            palette = np.array([[*finish(k)[0], *finish(k)[1:]] for k in names])
            uv = np.empty((len(part.vertices), 2), dtype=np.float32)
            uv[faces, 0] = (index[:, None] + .5) / len(names)
            uv[faces, 1] = .5
            part.set_vertex_uv(uv)
            m.base_color_texture = _texture(palette[None, :, :3])
            m.metallic_texture = _texture(palette[None, :, 3:4])
            m.roughness_texture = _texture(palette[None, :, 4:5])
            color, metal, rough = [1, 1, 1], 1, 1
    else:
        return
    m.base_color = [*color, 1.]
    m.metallic, m.roughness = metal, rough


def apply_robot_materials(robot):
    atlas = sapien.render.RenderTexture2D(str(ATLAS), mipmap_levels=5)
    for link in robot.links:
        body = link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if body:
            for shape in body.render_shapes:
                path = Path(getattr(shape, "filename", "") or "")
                for part in shape.parts:
                    _apply(part, path, atlas)
