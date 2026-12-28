"""Appearance shared by the MuJoCo and SAPIEN inspection scenes, in STL coordinates."""
from pathlib import Path
import numpy as np

ATLAS = Path(__file__).with_name("modules") / "wrist_finish.png"
# Metallic, roughness, MuJoCo specular, shininess.
FINISH = {
    "D435_Solid": (.18, .29, .53, .68),
    "pgi_base_link": (.49, .36, .42, .49),
    "pgi_up_Link": (.27, .42, .28, .43),
    "pgi_down_Link": (.27, .42, .28, .43),
    "d435_bracket_inward": (0, .81, .09, .23),
}


def texture_uv(key, triangles):
    """Return three UV pairs per original triangle, top-left texture origin."""
    points = triangles.astype(float)*1000
    x, y, z = points.transpose(2, 0, 1)
    a, b, c = points.mean(axis=1).T
    uv = np.empty((*points.shape[:2], 2))
    u, v = uv.transpose(2, 0, 1)

    def paint(mask, index):
        uv[mask] = [128+256*index, 1448]

    paint(slice(None), 0)
    if key == "D435_Solid":
        paint(slice(None), 2)
        front = (z.min(axis=1) > -.12) & (np.abs(y).max(axis=1) < 7.95)
        u[front], v[front] = 768+16*x[front], 160-16*y[front]
        rear = z.max(axis=1) < -25
        u[rear], v[rear] = 768-16*x[rear], 480-16*y[rear]
        paint((abs(b) < 11.4) & (abs(b) > 11.2) & (c < -9) & (c > -17) & (abs(a)<33), 5)
    elif key == "pgi_base_link":
        paint((c > 13.1) & (c < 62.5), 1)
        paint((c > 60) & (abs(b) > 47) & (c < 80), 0)
        paint((b > 47.6) & (c < 63), 4)
        panel = (x.min(axis=1) > 30.8) & (z.min(axis=1) > 13)
        u[panel], v[panel] = 768+14*y[panel], 640+8.3*z[panel]
        paint((abs(a) < 25) & (c > 82) & (abs(a) > 13), 4)
    elif key == "d435_bracket_inward":
        paint(slice(None), 2)
    else:
        paint(abs(b) < 5.6, 3)
        face = (np.abs(np.abs(y)-21).max(axis=1) < .01)
        u[face], v[face] = 598+20*x[face], 1792+20*z[face]
    return uv / [1536, 2048]


def obj_bytes(key, stl):
    """Keep original faces, including UV seams at the borders of material regions."""
    records = np.frombuffer(stl, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")], offset=84)
    triangles = records["v"]
    uv = texture_uv(key, triangles).reshape(-1, 2)
    lines = ["v %.9g %.9g %.9g" % tuple(p) for p in triangles.reshape(-1, 3)]
    lines.extend("vt %.8g %.8g" % (u, 1-v) for u, v in uv)
    lines.extend(f"f {i}/{i} {i+1}/{i+1} {i+2}/{i+2}" for i in range(1, len(uv), 3))
    return "\n".join(lines).encode()
