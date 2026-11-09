"""The camera and each pixel's view direction, as input channels."""
import numpy as np

SC = 4096.0  # map units per unit


def camera_inputs(x, y, z, ang, W, H):
    ys, xs = np.mgrid[0:H, 0:W]
    u = -(xs + .5 - W / 2) / (W / 2)
    v = (H / 2 - ys - .5) / (W / 2) * (200 / H) * (W / 320)
    return dict(px=x / SC, py=y / SC, e=z / SC, ca=np.cos(ang), sa=np.sin(ang),
                u=u.reshape(-1).astype(np.float32), v=v.reshape(-1).astype(np.float32))
