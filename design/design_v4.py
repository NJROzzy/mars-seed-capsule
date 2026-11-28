import os
os.environ["MUJOCO_GL"] = "egl"
import math, mujoco, imageio

N = 8
OUTER = (-20.0, 30.0, 100.0)     # closed, partial, open (degrees)
INNER = (-8.0, 20.0, 65.0)
PIN_LEN, PIN_R, PITCH, DEPTH = 8.0, 0.2, 0.3, 3.5
Z0 = PIN_LEN                      # heat-shield disk height above pin tip
FPS, W, H = 30, 1280, 720
WATER, ALGAE, STEEL = ".2 .5 1 1", ".3 .9 .3 1", ".7 .7 .75 1"

def pt(r, th, dz, dy=0.0):
    t = math.radians(th)
    return (r * math.cos(t) - dy * math.sin(t), r * math.sin(t) + dy * math.cos(t), Z0 + dz)

def pipe(a, b, r, rgba, extra=""):
    return (f'<geom type="cylinder" fromto="{a[0]:.3f} {a[1]:.3f} {a[2]:.3f} '
            f'{b[0]:.3f} {b[1]:.3f} {b[2]:.3f}" size="{r}" rgba="{rgba}" {extra}/>')

# ---- lotus petals: outer ring (with bioreactor leaves) + inner ring ----
petals = pipes = ""
for i in range(N):
    th = 360 * i / N
    x, y, z = pt(2.5, th, 0.1)
    petals += f"""
      <body name="po{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {th}">
        <joint name="ho{i}" type="hinge" axis="0 1 0" range="-40 110"/>
        <geom type="ellipsoid" pos="0 0 2.8" size="0.05 1.0 2.8" rgba=".95 .72 .85 1"/>
        <geom type="ellipsoid" pos="-0.1 0 2.9" size="0.05 0.7 2.3" rgba=".2 .8 .3 .85"/>
        <geom type="cylinder" fromto="-0.1 -0.6 0.3 -0.1 -0.6 4.8" size="0.05" rgba="{WATER}"/>
        <geom type="cylinder" fromto="-0.1 0.6 0.3 -0.1 0.6 4.8" size="0.05" rgba="{ALGAE}"/>
      </body>"""
    th2 = th + 180 / N
    x, y, z = pt(1.5, th2, 0.1)
    petals += f"""
      <body name="pi{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {th2}">
        <joint name="hi{i}" type="hinge" axis="0 1 0" range="-25 90"/>
        <geom type="ellipsoid" pos="0 0 1.8" size="0.04 0.6 1.8" rgba="1 .9 .95 1"/>
      </body>"""
    pipes += pipe(pt(0.6, th, 0.4, -0.2), pt(2.4, th, 0.4, -0.2), 0.07, WATER)
    pipes += pipe(pt(0.6, th, 0.4, 0.2), pt(2.4, th, 0.4, 0.2), 0.07, ALGAE)

threads = "".join(
    f'<geom type="cylinder" pos="0 0 {0.3 + 0.3 * k:.2f}" size="0.3 0.03" rgba=".5 .5 .55 1"/>'
    for k in range(26))

# ---- horizontal spin thrusters on the rim (fire along the tangent) ----
thrusters = ""
for k in range(4):
    th = 22.5 + 90 * k
    a = math.radians(th)
    tx, ty = -math.sin(a), math.cos(a)                 # tangent direction
    px, py, pz = 3.5 * math.cos(a), 3.5 * math.sin(a), Z0 - 0.5
    P = lambda s: (px + s * tx, py + s * ty, pz)
    thrusters += pipe(P(-0.8), P(0.4), 0.25, STEEL)
    thrusters += pipe(P(0.4), P(0.8), 0.38, ".3 .3 .35 1")
    thrusters += pipe(pt(0.6, th, -0.05), P(0.0), 0.08, ".6 .6 .65 1")
    thrusters += pipe(P(0.8), P(3.0), 0.28, "1 .55 .1 0", f'name="tflame{k}" contype="0" conaffinity="0"')

# ---- small attitude thrusters (pitch flip): nozzles + plumes ----
rcs = ""
for k, (x, dirz) in enumerate([(3.3, -1), (-3.3, 1), (3.3, 1), (-3.3, -1)]):
    rcs += pipe((x, 0, Z0 - 0.15), (x, 0, Z0 + 0.15), 0.15, ".3 .3 .35 1")
    rcs += pipe((x, 0, Z0 + 0.15 * dirz), (x, 0, Z0 + 1.4 * dirz), 0.12, "1 .8 .4 0",
                f'name="rcs{k}" contype="0" conaffinity="0"')

# ---- main (trans-Mars) stage on top ----
stage = pipe((0, 0, Z0 + 3.2), (0, 0, Z0 + 5.8), 0.3, STEEL)
stage += pipe((0, 0, Z0 + 5.8), (0, 0, Z0 + 8.8), 1.3, ".8 .8 .82 1")
for k in range(3):
    th = 120 * k
    stage += pipe(pt(0.7, th, 8.8), pt(0.7, th, 9.4), 0.35, ".3 .3 .35 1")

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
    <geom type="plane" size="80 80 .1" rgba=".7 .35 .2 1"/>
    <body name="capsule">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <joint name="tilt" type="hinge" axis="0 1 0" pos="0 0 {Z0}"/>
      <joint name="spin" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" pos="0 0 {PIN_LEN/2}" size="{PIN_R} {PIN_LEN/2}" rgba=".6 .6 .65 1"/>
      {threads}
      <geom type="cylinder" pos="0 0 {Z0}" size="3.4 0.1" rgba=".25 .25 .28 1"/>
      {pipe((0, 0, Z0), (0, 0, Z0 + 3.2), 0.6, ".55 .55 .6 1")}
      {pipes}
      {thrusters}
      {rcs}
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
lift_a, tilt_a, spin_a, sep_a = adr("lift"), adr("tilt"), adr("spin"), adr("sep")
ho = [adr(f"ho{i}") for i in range(N)]
hi = [adr(f"hi{i}") for i in range(N)]
tflames = [model.geom(f"tflame{k}").id for k in range(4)]
rcsf = [model.geom(f"rcs{k}").id for k in range(4)]

ease = lambda u: u * u * (3 - 2 * u)
def seg(t, t0, t1):
    return ease(min(max((t - t0) / (t1 - t0), 0.0), 1.0))

TOTAL_TURNS = 3.5 + DEPTH / PITCH            # 3.5 turns spin-up, then screwing in
def turns(t):
    if t < 5.5: return 0.0
    if t < 7.0: return (2.0 / 1.5) / 2 * (t - 5.5) ** 2   # spin-up
    return 1.5 + 2.0 * (t - 7.0)                           # 2 rev/s

def bloom(t, c, p, o):
    return c + (p - c) * seg(t, 17, 20) + (o - p) * seg(t, 22, 26) - (o - c) * seg(t, 28, 32)

def flicker(t, base=0.85):
    return base * (0.85 + 0.15 * math.sin(45 * t))

def pose(t):
    tc = min(turns(t), TOTAL_TURNS)
    depth = min(DEPTH, PITCH * max(0.0, tc - 3.5))
    lift = 22 * (1 - seg(t, 1.5, 8)) - depth
    tilt = math.radians(90 * (1 - seg(t, 1.5, 5.5)))        # sideways -> pin down
    spin = -2 * math.pi * tc                                 # clockwise = screws in
    sep = 25 * seg(t, 0, 1.5)
    thrust = flicker(t) if (t >= 5.5 and turns(t) < TOTAL_TURNS) else 0.0
    r_start = flicker(t, 0.8) if 1.5 <= t < 2.4 else 0.0
    r_end = flicker(t, 0.8) if 4.6 <= t < 5.5 else 0.0
    return lift, tilt, spin, sep, thrust, (r_start, r_start, r_end, r_end), \
        bloom(t, *OUTER), bloom(t, *INNER)

renderer = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
cam.elevation = -6
frames, total = [], 32
for f in range(total * FPS):
    t = f / FPS
    lift, tilt, spin, sep, thrust, rc, po, pi_ = pose(t)
    data.qpos[lift_a], data.qpos[tilt_a], data.qpos[spin_a], data.qpos[sep_a] = lift, tilt, spin, sep
    for a in ho: data.qpos[a] = math.radians(po)
    for a in hi: data.qpos[a] = math.radians(pi_)
    for g in tflames: model.geom_rgba[g] = [1.0, 0.55, 0.1, thrust]
    for g, a in zip(rcsf, rc): model.geom_rgba[g] = [1.0, 0.8, 0.4, a]
    mujoco.mj_forward(model, data)
    cam.distance = 46 - 14 * seg(t, 2, 9)
    cam.lookat[:] = [0, 0, 24 - 18 * seg(t, 2, 9)]
    cam.azimuth = 120 + 2 * t
    renderer.update_scene(data, camera=cam)
    frames.append(renderer.render())
renderer.close()
imageio.mimsave("design_v4.mp4", frames, fps=FPS, quality=8)
print("saved design_v4.mp4,", len(frames), "frames")
