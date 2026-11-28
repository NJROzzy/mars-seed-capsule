import os
os.environ["MUJOCO_GL"] = "egl"
import math, mujoco, imageio

N = 8
CLOSED, PARTIAL, OPEN = -12.0, 30.0, 100.0     # petal angles, degrees
PIN_LEN, PIN_R, PITCH = 8.0, 0.2, 0.3
Z0 = PIN_LEN                                   # heat-shield disk height above pin tip
FPS, W, H = 30, 1280, 720
WATER, ALGAE, STEEL = ".2 .5 1 1", ".3 .9 .3 1", ".7 .7 .75 1"

def pt(r, th, dz, dy=0.0):
    t = math.radians(th)
    return (r * math.cos(t) - dy * math.sin(t), r * math.sin(t) + dy * math.cos(t), Z0 + dz)

def pipe(a, b, r, rgba):
    return (f'<geom type="cylinder" fromto="{a[0]:.3f} {a[1]:.3f} {a[2]:.3f} '
            f'{b[0]:.3f} {b[1]:.3f} {b[2]:.3f}" size="{r}" rgba="{rgba}"/>')

petals = pipes = ""
for i in range(N):
    th = 360 * i / N
    x, y, z = pt(2.5, th, 0.1)
    petals += f"""
      <body name="petal{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {th}">
        <joint name="hinge{i}" type="hinge" axis="0 1 0" range="-35 110"/>
        <geom type="box" pos="0 0 2.5" size="0.04 0.95 2.5" rgba=".85 .85 .92 1"/>
        <geom type="box" pos="-0.1 0 2.6" size="0.05 0.7 2.1" rgba=".2 .8 .3 .85"/>
        <geom type="cylinder" fromto="-0.1 -0.85 0.1 -0.1 -0.85 4.9" size="0.05" rgba="{WATER}"/>
        <geom type="cylinder" fromto="-0.1 0.85 0.1 -0.1 0.85 4.9" size="0.05" rgba="{ALGAE}"/>
      </body>"""
    pipes += pipe(pt(0.6, th, 0.4, -0.2), pt(2.4, th, 0.4, -0.2), 0.07, WATER)
    pipes += pipe(pt(0.6, th, 0.4, 0.2), pt(2.4, th, 0.4, 0.2), 0.07, ALGAE)

threads = "".join(
    f'<geom type="cylinder" pos="0 0 {0.3 + 0.3 * k:.2f}" size="0.3 0.03" rgba=".5 .5 .55 1"/>'
    for k in range(26))

boosters = ""
for k in range(4):
    th = 22.5 + 90 * k
    x, y, _ = pt(3.0, th, 0)
    boosters += pipe((x, y, Z0 - 0.1), (x, y, Z0 - 1.6), 0.28, STEEL)
    boosters += pipe((x, y, Z0 - 1.6), (x, y, Z0 - 2.0), 0.42, ".3 .3 .35 1")
    boosters += pipe(pt(0.6, th, -0.05), (x, y, Z0 - 0.4), 0.08, ".6 .6 .65 1")
    boosters += (f'<geom name="flame{k}" type="cylinder" fromto="{x:.3f} {y:.3f} {Z0-2.0:.3f} '
                 f'{x:.3f} {y:.3f} {Z0-4.2:.3f}" size="0.3" rgba="1 .55 .1 0" contype="0" conaffinity="0"/>')

stage = pipe((0, 0, Z0 + 3.2), (0, 0, Z0 + 5.4), 0.3, STEEL)
stage += pipe((0, 0, Z0 + 5.4), (0, 0, Z0 + 8.4), 1.3, ".8 .8 .82 1")
for k in range(3):
    th = 120 * k
    stage += pipe(pt(0.7, th, 8.4), pt(0.7, th, 9.0), 0.35, ".3 .3 .35 1")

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
    <light pos="15 -15 50" dir="-.3 .3 -1" diffuse=".9 .9 .9" castshadow="true"/>
    <geom type="plane" size="60 60 .1" rgba=".7 .35 .2 1"/>
    <body name="capsule">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <joint name="spin" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" pos="0 0 {PIN_LEN/2}" size="{PIN_R} {PIN_LEN/2}" rgba=".6 .6 .65 1"/>
      {threads}
      <geom type="cylinder" pos="0 0 {Z0}" size="3.4 0.1" rgba=".25 .25 .28 1"/>
      {pipe((0, 0, Z0), (0, 0, Z0 + 3.2), 0.6, ".55 .55 .6 1")}
      {pipes}
      {boosters}
      {petals}
      <body name="tmi">
        <joint name="sep" type="slide" axis="0 0 1"/>
        {stage}
      </body>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
adr = lambda n: model.joint(n).qposadr
lift_a, spin_a, sep_a = adr("lift"), adr("spin"), adr("sep")
hinge_a = [adr(f"hinge{i}") for i in range(N)]
flame_ids = [model.geom(f"flame{k}").id for k in range(4)]

ease = lambda u: u * u * (3 - 2 * u)
def seg(t, t0, t1):
    return ease(min(max((t - t0) / (t1 - t0), 0.0), 1.0))

def pose(t):
    depth = 3.5 * seg(t, 4, 11)                            # screw-in
    lift = 14 * (1 - seg(t, 0.3, 4.0)) - depth             # pin-first descent
    spin = (depth / PITCH) * 2 * math.pi
    sep = 25 * seg(t, 0, 1.5)                              # main stage separates
    p = CLOSED + (PARTIAL - CLOSED) * seg(t, 14, 17)       # sealed hold 11-14, partial open
    p += (OPEN - PARTIAL) * seg(t, 19, 23)                 # full bloom
    p -= (OPEN - CLOSED) * seg(t, 25, 29)                  # close again
    flame = 0.85 * (0.85 + 0.15 * math.sin(45 * t)) if 0.3 <= t < 4.0 else 0.0
    return lift, spin, sep, p, flame

renderer = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
cam.elevation = -6
frames, total = [], 29
for f in range(total * FPS):
    t = f / FPS
    lift, spin, sep, petal, flame = pose(t)
    data.qpos[lift_a], data.qpos[spin_a], data.qpos[sep_a] = lift, spin, sep
    for a in hinge_a:
        data.qpos[a] = math.radians(petal)
    for g in flame_ids:
        model.geom_rgba[g] = [1.0, 0.55, 0.1, flame]
    mujoco.mj_forward(model, data)
    cam.distance = 42 - 12 * seg(t, 3, 8)
    cam.lookat[:] = [0, 0, 12 - 5 * seg(t, 3, 8)]
    cam.azimuth = 120 + 2.5 * t
    renderer.update_scene(data, camera=cam)
    frames.append(renderer.render())
renderer.close()
imageio.mimsave("design_v3.mp4", frames, fps=FPS, quality=8)
print("saved design_v3.mp4,", len(frames), "frames")
