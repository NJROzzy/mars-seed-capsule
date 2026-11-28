import os
os.environ["MUJOCO_GL"] = "egl"
import math, mujoco, imageio

N_PETALS = 8
CLOSED, PARTIAL, OPEN = -12.0, 30.0, 100.0   # petal angles, degrees
PIN_LEN, PIN_R, CORE_R, PITCH = 5.0, 0.2, 1.5, 0.3
FPS, W, H = 30, 1280, 720

petals = ""
for i in range(N_PETALS):
    th = 360 * i / N_PETALS
    x, y = 2.5 * math.cos(math.radians(th)), 2.5 * math.sin(math.radians(th))
    petals += f"""
      <body name="petal{i}" pos="{x:.3f} {y:.3f} 5" euler="0 0 {th}">
        <joint name="hinge{i}" type="hinge" axis="0 1 0" range="-35 110"/>
        <geom type="box" pos="0 0 2.5" size="0.04 0.95 2.5" rgba=".85 .85 .92 1"/>
      </body>"""
threads = "".join(
    f'<geom type="cylinder" pos="0 0 {0.3 + 0.3 * k:.2f}" size="0.3 0.03" rgba=".5 .5 .55 1"/>'
    for k in range(16))

xml = f"""
<mujoco>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient=".4 .4 .4" diffuse=".6 .6 .6"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".8 .55 .4" rgb2=".2 .1 .1" width="512" height="3072"/>
  </asset>
  <worldbody>
    <light pos="10 -10 30" dir="-.3 .3 -1" diffuse=".9 .9 .9" castshadow="true"/>
    <geom type="plane" size="40 40 .1" rgba=".7 .35 .2 1"/>
    <body name="capsule">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <joint name="spin" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" pos="0 0 {PIN_LEN/2}" size="{PIN_R} {PIN_LEN/2}" rgba=".6 .6 .65 1"/>
      {threads}
      <geom type="cylinder" pos="0 0 7" size="{CORE_R} 2" rgba=".2 .7 .3 1"/>
      {petals}
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
lift_adr = model.joint("lift").qposadr
spin_adr = model.joint("spin").qposadr
hinge_adr = [model.joint(f"hinge{i}").qposadr for i in range(N_PETALS)]

ease = lambda u: u * u * (3 - 2 * u)
def seg(t, t0, t1):                      # progress 0..1 inside [t0, t1]
    return ease(min(max((t - t0) / (t1 - t0), 0.0), 1.0))

def pose(t):
    lift = 8 * (1 - seg(t, 0, 2))        # 0-2 s   descent
    depth = 4 * seg(t, 2, 8)             # 2-8 s   screw the pin in
    lift -= depth
    spin = (depth / PITCH) * 2 * math.pi
    # 8-11 s sealed growth (closed), 11-14 partial opening, 14-16 hold,
    # 16-20 full bloom, 20-22 hold, 22-26 close again
    p = CLOSED + (PARTIAL - CLOSED) * seg(t, 11, 14)
    p += (OPEN - PARTIAL) * seg(t, 16, 20)
    p -= (OPEN - CLOSED) * seg(t, 22, 26)
    return lift, spin, p

renderer = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
cam.distance, cam.elevation = 26, -8
cam.lookat[:] = [0, 0, 4]
frames, total = [], 26
for f in range(total * FPS):
    t = f / FPS
    lift, spin, petal = pose(t)
    data.qpos[lift_adr], data.qpos[spin_adr] = lift, spin
    for a in hinge_adr:
        data.qpos[a] = math.radians(petal)
    mujoco.mj_forward(model, data)
    cam.azimuth = 120 + 2.5 * t           # slow orbit around the capsule
    renderer.update_scene(data, camera=cam)
    frames.append(renderer.render())
renderer.close()
imageio.mimsave("design_v2.mp4", frames, fps=FPS, quality=8)
print("saved design_v2.mp4,", len(frames), "frames")
