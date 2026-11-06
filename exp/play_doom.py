"""Real Doom, to compare against p(Doom) by hand: ViZDoom (a ZDoom engine) running freedoom1.wad's E1M1 at skill 3
(Hurt Me Plenty, as ours), with the status bar, the weapon and real-time play (35 tics a second) in a window.
Controls as play_live: W A S D move, mouse or arrows turn, left click or Ctrl fires, Space or E uses, Esc for ZDoom's
menu (quit there, or close the window). play_doom.py [check]   (check: start without a window, run a second, quit)"""
import sys, os, time
import vizdoom as vzd

CHECK = 'check' in sys.argv[1:]
WAD = os.path.join('wad_in', 'freedoom-0.13.0', 'freedoom1.wad')
g = vzd.DoomGame()
g.set_doom_game_path(WAD); g.set_doom_map('E1M1'); g.set_doom_skill(3)
g.set_screen_resolution(vzd.ScreenResolution.RES_640X400); g.set_screen_format(vzd.ScreenFormat.RGB24)
g.set_render_hud(True); g.set_render_weapon(True); g.set_render_crosshair(False); g.set_render_messages(True)
g.set_render_decals(True); g.set_render_particles(True); g.set_render_effects_sprites(True)
g.set_window_visible(not CHECK); g.set_sound_enabled(not CHECK)
g.set_mode(vzd.Mode.ASYNC_SPECTATOR)                        # a person plays, in real time
g.set_episode_timeout(0)
# ViZDoom passes a spectator's input through only for the buttons declared available: without these the menu
# worked but the player never moved (mouse turning: TURN_LEFT_RIGHT_DELTA)
B = vzd.Button
for b in (B.MOVE_FORWARD, B.MOVE_BACKWARD, B.MOVE_LEFT, B.MOVE_RIGHT, B.TURN_LEFT, B.TURN_RIGHT, B.ATTACK, B.USE,
          B.SELECT_WEAPON1, B.SELECT_WEAPON2, B.SELECT_WEAPON3, B.SELECT_WEAPON4, B.SELECT_WEAPON5,
          B.TURN_LEFT_RIGHT_DELTA):
    g.add_available_button(b)
binds = [('w', '+forward'), ('s', '+back'), ('a', '+moveleft'), ('d', '+moveright'), ('uparrow', '+forward'),
         ('downarrow', '+back'), ('leftarrow', '+left'), ('rightarrow', '+right'), ('e', '+use'), ('space', '+use'),
         ('mouse1', '+attack'), ('ctrl', '+attack'), ('1', 'slot 1'), ('2', 'slot 2'), ('3', 'slot 3'), ('4', 'slot 4'), ('5', 'slot 5')]
g.add_game_args(' '.join(f'+bind {k} "{a}"' for k, a in binds) + ' +freelook 0 +lookspring 1 +cl_run 0 +m_pitch 0')
g.init(); g.new_episode()
t0 = time.time()
while not g.is_episode_finished():
    g.advance_action()
    if CHECK and time.time() - t0 > 1.0: break
print('real Doom started and ran' if CHECK else 'episode over')
g.close()
print('DONE')
