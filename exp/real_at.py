"""Real Doom (ViZDoom running freedoom1.wad) from a chosen pose. ViZDoom 1.3.2 here ignores every turn input (delta and
binary buttons, turn180: tested), so the pose is set where Doom sets it: a patch WAD whose E1M1 player start has the
position and facing. Doom stores both as whole numbers (map units, degrees): the pose is rounded, and real_frame
returns the pose actually used, to render ours at exactly the same one.
    real_frame(x, y, ang_deg) -> (rgb image 200x320x3, (x, y, eye z, angle degrees))"""
import os, struct, tempfile, numpy as np
import vizdoom as vzd

IWAD = 'wad_in/freedoom-0.13.0/freedoom1.wad'
MAPLUMPS = ('THINGS', 'LINEDEFS', 'SIDEDEFS', 'VERTEXES', 'SEGS', 'SSECTORS', 'NODES', 'SECTORS', 'REJECT', 'BLOCKMAP')


def _lumps(path):
    d = open(path, 'rb').read(); n, off = struct.unpack('<ii', d[4:12])
    return d, [(struct.unpack('<ii', d[off + 16 * i:off + 16 * i + 8]), d[off + 16 * i + 8:off + 16 * i + 16].rstrip(b'\0').decode()) for i in range(n)]


def patch_wad(x, y, ang, out):
    """A PWAD with E1M1's lumps, player 1's start moved to (x, y) facing ang (whole numbers)."""
    d, dir_ = _lumps(IWAD)
    i0 = next(i for i, (_, nm) in enumerate(dir_) if nm == 'E1M1')
    lumps = [('E1M1', b'')]
    for (pos, size), nm in dir_[i0 + 1:i0 + 1 + len(MAPLUMPS)]:
        data = bytearray(d[pos:pos + size])
        if nm == 'THINGS':
            for j in range(0, len(data), 10):
                if struct.unpack('<h', data[j + 6:j + 8])[0] == 1:          # player 1 start
                    struct.pack_into('<hhh', data, j, int(x), int(y), int(ang))
        lumps.append((nm, bytes(data)))
    body, dirb, off = b'', b'', 12
    for nm, data in lumps:
        dirb += struct.pack('<ii8s', off + len(body), len(data), nm.encode()); body += data
    open(out, 'wb').write(struct.pack('<4sii', b'PWAD', len(lumps), 12 + len(body)) + body + dirb)


def real_frame(x, y, ang_deg, hud=True):
    xr, yr, ar = int(round(x)), int(round(y)), int(round(ang_deg)) % 360
    pw = os.path.join(tempfile.mkdtemp(), 'start.wad'); patch_wad(xr, yr, ar, pw)
    g = vzd.DoomGame()
    g.set_doom_game_path(IWAD); g.set_doom_scenario_path(pw); g.set_doom_map('E1M1')
    g.set_screen_resolution(vzd.ScreenResolution.RES_320X200); g.set_screen_format(vzd.ScreenFormat.RGB24)
    g.set_render_hud(hud); g.set_render_crosshair(False); g.set_render_weapon(True)
    g.set_render_particles(False); g.set_render_effects_sprites(False); g.set_render_messages(False)
    g.set_window_visible(False); g.set_mode(vzd.Mode.PLAYER); g.set_doom_skill(3)
    g.add_game_args('-nomonsters +freelook 0 +movebob 0')
    g.set_available_buttons([vzd.Button.MOVE_FORWARD])
    g.set_available_game_variables([vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y,
                                    vzd.GameVariable.POSITION_Z, vzd.GameVariable.ANGLE])
    g.init(); g.new_episode()
    for _ in range(2): g.make_action([0])
    img = g.get_state().screen_buffer.copy()
    px, py, pz, pa = (g.get_game_variable(v) for v in (vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y,
                                                        vzd.GameVariable.POSITION_Z, vzd.GameVariable.ANGLE))
    g.close()
    return img, (px, py, pz + 41.0, pa)


if __name__ == '__main__':
    import sys
    from PIL import Image
    x, y, a = (float(v) for v in sys.argv[1:4])
    img, pose = real_frame(x, y, a); print('pose used', pose)
    Image.fromarray(img).resize((640, 480), 0).save('exp/real_at.png'); print('-> exp/real_at.png')
