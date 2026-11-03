"""Record ViZDoom's per-tic player state for a button sequence: the ground truth for movement."""
import sys, numpy as np
import vizdoom as vzd
WAD = 'wad_in/freedoom-0.13.0/freedoom1.wad'
BTN = [vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD, vzd.Button.MOVE_RIGHT, vzd.Button.MOVE_LEFT,
       vzd.Button.TURN_RIGHT, vzd.Button.TURN_LEFT, vzd.Button.SPEED]
GV = [vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y, vzd.GameVariable.POSITION_Z, vzd.GameVariable.ANGLE,
      vzd.GameVariable.VELOCITY_X, vzd.GameVariable.VELOCITY_Y, vzd.GameVariable.VELOCITY_Z]

def game():
    g = vzd.DoomGame(); g.set_doom_game_path(WAD); g.set_doom_map('E1M1')
    g.set_screen_resolution(vzd.ScreenResolution.RES_160X120); g.set_window_visible(False)
    g.set_doom_skill(3); g.add_game_args('-nomonsters +freelook 0 +sv_cheats 1')
    g.set_available_buttons(BTN); g.set_available_game_variables(GV); g.init(); g.new_episode()
    return g

def run(seq, warp=None):
    """seq: list of button tuples (fwd, back, right, left, turnR, turnL, speed); returns states before each tic + final."""
    g = game()
    if warp: g.send_game_command('warp %d %d' % warp); g.make_action([0] * 7)
    out = [[g.get_game_variable(v) for v in GV]]
    for b in seq:
        g.make_action(list(b)); out.append([g.get_game_variable(v) for v in GV])
    g.close(); return np.array(out)

if __name__ == '__main__':
    np.set_printoptions(suppress=True, precision=4, linewidth=150)
    fwd = [(1, 0, 0, 0, 0, 0, 0)] * 20 + [(0,) * 7] * 10
    r = run(fwd); print('forward\n', r[:, [0, 1, 3, 4, 5]])
    d = np.diff(r[:, 0]); print('dx per tic', d)
    turn = [(0, 0, 0, 0, 0, 1, 0)] * 12
    r = run(turn); print('turn left angles', r[:, 3], np.diff(r[:, 3]))
    st = [(0, 0, 1, 0, 0, 0, 0)] * 15
    r = run(st); print('strafe right dy', np.diff(r[:, 1]))
