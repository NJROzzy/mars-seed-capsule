import os, sys, math
os.environ["MUJOCO_GL"] = "egl"
import numpy as np
import mujoco
import imageio
import imageio.v3 as iio

# usage: python design_v7.py [quick] [angle]   (angle = pin tilt from vertical, degrees, default 20)
ARGS = sys.argv[1:]
QUICK = "quick" in ARGS
_nums = [a for a in ARGS if a != "quick"]
TILT_DEG = float(_nums[0]) if _nums else 20.0
TILT = math.radians(TILT_DEG)
AXIS = np.array([math.sin(TILT), 0.0, math.cos(TILT)])   # pin axis (tip -> capsule) in world frame
FPS, W, H = (15, 640, 360) if QUICK else (30, 1280, 720)

N = 8
OUTER = (-20.0, 30.0, 100.0)     # petal angles: closed, partial, open (degrees)
INNER = (-8.0, 20.0, 65.0)
ROD_R, Z0 = 0.35, 12.0
SLEEVE_LEN, SLEEVE_R = 3.0, 0.75
PITCH = 1.0
IMPACT_DEPTH, STROKE, DRILL_DEPTH = 4.0, 2.0, 3.5
WATER, ALGAE, STEEL = ".2 .5 1 1", ".3 .9 .3 1", ".7 .7 .75 1"

def pt(r, th, dz, dy=0.0):
    t = math.radians(th)
    return (r * math.cos(t) - dy * math.sin(t), r * math.sin(t) + dy * math.cos(t), Z0 + dz)

def pipe(a, b, r, rgba, extra=""):
    return (f'<geom type="cylinder" fromto="{a[0]:.3f} {a[1]:.3f} {a[2]:.3f} '
            f'{b[0]:.3f} {b[1]:.3f} {b[2]:.3f}" size="{r}" rgba="{rgba}" {extra}/>')

# ---------- procedural textures ----------
def fbm(shape, seed, p=1.8):
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    filt = 1.0 / (np.sqrt(fx**2 + fy**2) + 0.004) ** p
    out = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * filt).real
    return (out - out.min()) / (out.max() - out.min())

def png_bytes(arr):
    return iio.imwrite("<bytes>", arr, extension=".png")

noise = fbm((512, 1024), 3)
stops = [0.0, 0.45, 0.75, 1.0]
cols = np.array([[.30, .13, .08], [.62, .31, .18], [.80, .50, .30], [.93, .78, .62]])
planet = np.stack([np.interp(noise, stops, cols[:, c]) for c in range(3)], axis=-1)
MARS_PNG = png_bytes((planet * 255).astype(np.uint8))

M = 257
xs = np.linspace(-80, 80, M)
X, Y = np.meshgrid(xs, xs)
rr_grid = np.hypot(X, Y)
sm = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))
mask = sm((rr_grid - 28) / 30) * (1 - sm((rr_grid - 68) / 12))     # flat landing zone, hills around
hmap = mask * (0.3 + 0.7 * fbm((M, M), 7))
TERRAIN_PNG = png_bytes((hmap * 255).astype(np.uint8))

rng = np.random.default_rng(11)
rocks = ""
for _ in range(60):
    a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(7, 27)
    sx, sy = rng.uniform(.25, 1.1), rng.uniform(.25, 1.1)
    sz = min(sx, sy) * rng.uniform(.4, .8)
    sh = rng.uniform(.5, .9)
    rocks += (f'<geom type="ellipsoid" pos="{rr*np.cos(a):.2f} {rr*np.sin(a):.2f} {sz*.5:.2f}" '
              f'euler="0 0 {rng.uniform(0, 180):.0f}" size="{sx:.2f} {sy:.2f} {sz:.2f}" '
              f'rgba="{.45*sh:.2f} {.25*sh:.2f} {.15*sh:.2f} 1" contype="0" conaffinity="0"/>')

clouds = ""
for _ in range(45):                      # puffs along the fall path (speed cue)
    a, rr, cz = rng.uniform(0, 2 * np.pi), rng.uniform(8, 40), rng.uniform(60, 600)
    cx = rr * np.cos(a) + cz * math.tan(TILT)          # shift puffs onto the slanted fall path
    clouds += (f'<geom type="ellipsoid" pos="{cx:.1f} {rr*np.sin(a):.1f} {cz:.0f}" '
               f'size="{rng.uniform(3, 7):.1f} {rng.uniform(3, 7):.1f} {rng.uniform(1.2, 2.5):.1f}" '
               f'rgba="1 .85 .7 .25" contype="0" conaffinity="0"/>')

N_DUST = 14
dust = "".join(f'<geom name="dust{k}" type="sphere" size="3" pos="0 0 0" rgba=".8 .6 .45 0" '
                f'contype="0" conaffinity="0"/>' for k in range(N_DUST))

# ---------- the capsule ----------
def capsule_xml(stage, glow, tilt_deg=0.0):
    pin = pipe((0, 0, 0), (0, 0, Z0 - 0.5), ROD_R, ".6 .6 .65 1")
    pin += pipe((0, 0, 0), (0, 0, 0.9), 0.42, ".35 .35 .4 1")
    spp = 14
    helix = [(0.5 * math.cos(2 * math.pi * k / spp), 0.5 * math.sin(2 * math.pi * k / spp),
              1.0 + PITCH * k / spp) for k in range(int(7.5 * spp) + 1)]
    for a, b in zip(helix, helix[1:]):
        pin += pipe(a, b, 0.1, ".8 .8 .85 1")

    sleeve = pipe((0, 0, Z0 - SLEEVE_LEN), (0, 0, Z0), SLEEVE_R, ".95 .6 .1 1")
    for k in range(5):
        z = Z0 - SLEEVE_LEN + 0.15 + k * 0.65
        sleeve += pipe((0, 0, z), (0, 0, z + 0.08), SLEEVE_R + 0.06, ".6 .35 .05 1")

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

    thr = ""
    for k in range(4):
        th = 22.5 + 90 * k
        a = math.radians(th)
        tx, ty = -math.sin(a), math.cos(a)
        px, py, pz = 3.5 * math.cos(a), 3.5 * math.sin(a), Z0 - 0.5
        P = lambda s: (px + s * tx, py + s * ty, pz)
        thr += pipe(P(-0.8), P(0.4), 0.25, STEEL)
        thr += pipe(P(0.4), P(0.8), 0.38, ".3 .3 .35 1")
        thr += pipe(pt(0.6, th, -0.05), P(0.0), 0.08, ".6 .6 .65 1")
        thr += pipe(P(0.8), P(3.0), 0.28, "1 .55 .1 0", f'name="tflame{k}" contype="0" conaffinity="0"')

    for k, (x, dz) in enumerate([(3.3, -1), (-3.3, 1), (3.3, 1), (-3.3, -1)]):
        thr += pipe((x, 0, Z0 - 0.15), (x, 0, Z0 + 0.15), 0.15, ".3 .3 .35 1")
        thr += pipe((x, 0, Z0 + 0.15 * dz), (x, 0, Z0 + 1.4 * dz), 0.12, "1 .8 .4 0",
                    f'name="rcs{k}" contype="0" conaffinity="0"')

    stage_xml = ""
    if stage:
        st = pipe((0, 0, Z0 + 3.2), (0, 0, Z0 + 5.8), 0.3, STEEL)
        st += pipe((0, 0, Z0 + 5.8), (0, 0, Z0 + 8.8), 1.3, ".8 .8 .82 1")
        for k in range(3):
            st += pipe(pt(0.7, 120 * k, 8.8), pt(0.7, 120 * k, 9.4), 0.35, ".3 .3 .35 1")
            st += pipe(pt(0.7, 120 * k, 9.4), pt(0.7, 120 * k, 16), 0.4, ".7 .8 1 0",
                       f'name="sflame{k}" contype="0" conaffinity="0"')
        stage_xml = f'<body name="tmi"><joint name="sep" type="slide" axis="0 0 1"/>{st}</body>'

    glow_xml = ""
    if glow:
        glow_xml = (
            f'<geom name="glowA" type="ellipsoid" pos="0 0 {Z0-0.5}" size="4.6 4.6 3.2" rgba="1 .55 .15 0" contype="0" conaffinity="0"/>'
            f'<geom name="glowB" type="ellipsoid" pos="0 0 {Z0-3.0}" size="1.8 1.8 4.2" rgba="1 .85 .5 0" contype="0" conaffinity="0"/>'
            f'<geom name="trail" type="cylinder" fromto="0 0 {Z0+5.5} 0 0 {Z0+40}" size="2.2" rgba="1 .6 .3 0" contype="0" conaffinity="0"/>')

    return f"""
    <!-- assembly frame is rotated about the pin tip (body origin), so every joint below
         (lift, stroke, spin) acts along / about the tilted pin axis -->
    <body name="assy" euler="0 {tilt_deg} 0">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <joint name="tilt" type="hinge" axis="0 1 0" pos="0 0 {Z0}"/>
      <joint name="spin" type="hinge" axis="0 0 1"/>
      {pin}
      {glow_xml}
      <body name="capsule">
        <joint name="stroke" type="slide" axis="0 0 1"/>
        {sleeve}
        <geom type="cylinder" pos="0 0 {Z0}" size="3.4 0.1" rgba=".25 .25 .28 1"/>
        {pipe((0, 0, Z0), (0, 0, Z0 + 3.2), 0.6, ".55 .55 .6 1")}
        {pipes}
        {thr}
        {petals}
        {stage_xml}
      </body>
    </body>"""

SPACE_XML = f"""
<mujoco>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <quality offsamples="8"/>
    <headlight ambient=".25 .25 .3" diffuse=".35 .35 .4"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".02 .02 .06" rgb2="0 0 0" width="1024" height="1024"
             mark="random" markrgb="1 1 1" random="0.002"/>
    <texture name="marstex" type="2d" file="mars.png"/>
    <material name="mars" texture="marstex"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 100" dir="-.5 .4 -.3" diffuse="1.3 1.2 1.1" specular=".2 .2 .2"/>
    <body name="planet" pos="0 0 {-(150 + 45)}">
      <joint name="approach" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="150" material="mars" contype="0" conaffinity="0"/>
      <geom type="sphere" size="154" rgba="1 .65 .45 .16" contype="0" conaffinity="0"/>
    </body>
    {capsule_xml(stage=True, glow=False)}
  </worldbody>
</mujoco>"""

MARS_XML = f"""
<mujoco>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient=".45 .4 .38" diffuse=".5 .45 .4"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".80 .56 .42" rgb2=".38 .22 .16" width="512" height="3072"/>
    <hfield name="terrain" file="terrain.png" size="80 80 14 1"/>
    <material name="dust" rgba=".72 .38 .22 1"/>
  </asset>
  <worldbody>
    <light pos="30 -30 80" dir="-.4 .4 -1" diffuse="1.0 .9 .8" castshadow="true"/>
    <geom type="plane" size="800 800 .1" pos="0 0 -0.03" material="dust"/>
    <geom type="hfield" hfield="terrain" pos="0 0 0" material="dust" contype="0" conaffinity="0"/>
    {rocks}
    {clouds}
    {dust}
    {capsule_xml(stage=False, glow=True, tilt_deg=TILT_DEG)}
  </worldbody>
</mujoco>"""

space = mujoco.MjModel.from_xml_string(SPACE_XML, assets={"mars.png": MARS_PNG})
mars = mujoco.MjModel.from_xml_string(MARS_XML, assets={"terrain.png": TERRAIN_PNG})

# ---------- helpers ----------
ease = lambda u: u * u * (3 - 2 * u)
def seg(t, t0, t1):
    return ease(min(max((t - t0) / (t1 - t0), 0.0), 1.0))
def flicker(t, base=0.85):
    return base * (0.85 + 0.15 * math.sin(45 * t))
def set_q(model, data, name, val):
    data.qpos[model.joint(name).qposadr] = val
def set_petals(model, data, po, pi_):
    for i in range(N):
        set_q(model, data, f"ho{i}", math.radians(po))
        set_q(model, data, f"hi{i}", math.radians(pi_))
def set_rgba(model, name, rgba):
    model.geom_rgba[model.geom(name).id] = rgba

def turns(t):                                   # spin-up, then 1 rev/s
    if t < 5.5: return 0.0
    if t < 7.0: return (1.0 / 1.5) / 2 * (t - 5.5) ** 2
    return 0.75 + 1.0 * (t - 7.0)
TURNS_IMPACT = turns(8.8)
TURNS_END = TURNS_IMPACT + DRILL_DEPTH / PITCH

def bloom(t, c, p, o):
    return c + (p - c) * seg(t, 15, 18) + (o - p) * seg(t, 20, 24) - (o - c) * seg(t, 26, 30)

# ---------- scene 1: space ----------
def space_frame(u, data, cam):
    set_q(space, data, "lift", -Z0)
    set_q(space, data, "tilt", math.radians(90 * (1 - seg(u, 3.5, 7.5))))
    set_q(space, data, "sep", 25 * seg(u, 2, 3.5))
    set_q(space, data, "approach", 15 * seg(u, 0, 9))
    set_petals(space, data, OUTER[0], INNER[0])
    burn = flicker(u, 0.7) if u < 2 else 0.0
    for k in range(3): set_rgba(space, f"sflame{k}", [.7, .8, 1, burn])
    r1 = flicker(u, .8) if 3.5 <= u < 4.4 else 0.0
    r2 = flicker(u, .8) if 6.6 <= u < 7.5 else 0.0
    for k, a in enumerate((r1, r1, r2, r2)): set_rgba(space, f"rcs{k}", [1, .8, .4, a])
    cam.azimuth, cam.elevation, cam.distance = 90 + 2 * u, 8, 62
    cam.lookat[:] = [0, 0, -12]

# ---------- scene 2: Mars ----------
shake_rng = np.random.default_rng(5)
def mars_frame(u, data, cam):
    e = min(u / 4, 1.0)
    imp = seg(u, 8, 8.8)
    tc = min(turns(u), TURNS_END)
    drill = min(DRILL_DEPTH, PITCH * max(0.0, tc - TURNS_IMPACT))
    lift = 22 * (1 - seg(u, 4, 8)) + 578 * (1 - e) - IMPACT_DEPTH * imp - drill
    set_q(mars, data, "lift", lift)
    set_q(mars, data, "tilt", 0.0)
    set_q(mars, data, "spin", -2 * math.pi * tc)
    set_q(mars, data, "stroke", -STROKE * imp)
    set_petals(mars, data, bloom(u, *OUTER), bloom(u, *INNER))
    thrust = flicker(u) if (u >= 5.5 and turns(u) < TURNS_END) else 0.0
    for k in range(4): set_rgba(mars, f"tflame{k}", [1, .55, .1, thrust])
    heat = 1.0 if u < 3 else 1 - seg(u, 3, 5)                 # entry plasma, fading as it slows
    set_rgba(mars, "glowA", [1, .55, .15, .5 * heat * (.8 + .2 * math.sin(30 * u))])
    set_rgba(mars, "glowB", [1, .85, .5, .75 * heat])
    set_rgba(mars, "trail", [1, .6, .3, .4 * heat])
    dp = seg(u, 8, 11) if u >= 8 else 0.0                     # dust cloud at impact
    for k in range(N_DUST):
        a = 2 * math.pi * k / N_DUST
        gid = mars.geom(f"dust{k}").id
        rad = 1 + 12 * dp
        # ring spreads over the ground around the entry point and is thrown back up the pin axis
        mars.geom_pos[gid] = [rad * math.cos(a), rad * math.sin(a), 0.0] + (0.5 + 3 * dp) * AXIS
        mars.geom_size[gid][0] = 0.8 + 2.2 * dp
        mars.geom_rgba[gid] = [.8, .6, .45, .55 * (1 - dp) if u >= 8 else 0.0]
    # tilted runs swing to a side-on view (looking along +y, across the tilt plane) for the
    # drill-in, then drift back to the v6 orbit for the bloom; 0 deg keeps the v6 camera exactly
    side = (seg(u, 4, 8) * (1 - seg(u, 16, 20))) if TILT_DEG != 0 else 0.0
    base_az = 120 + 2 * u
    cam.azimuth = base_az + side * (90 - base_az)
    cam.elevation = -22 + 16 * seg(u, 3, 9)
    cam.distance = 70 - 38 * seg(u, 0, 9) - 10 * side         # move in while side-on
    amp = 0.4 * (1 - seg(u, 8.0, 9.0)) if u >= 8 else 0.0     # impact shake
    look = max(lift + 8, 5.0) * AXIS                          # follow the capsule along the pin axis
    cam.lookat[:] = look + amp * shake_rng.standard_normal(3)

def render(model, frame_fn, total):
    data, cam = mujoco.MjData(model), mujoco.MjvCamera()
    renderer = mujoco.Renderer(model, H, W)
    frames = []
    for f in range(int(total * FPS)):
        frame_fn(f / FPS, data, cam)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render())
    renderer.close()
    return frames

def fade(frames, n_in=0, n_out=0):
    out = []
    for i, fr in enumerate(frames):
        s = 1.0
        if n_in:  s = min(s, (i + 1) / n_in)
        if n_out: s = min(s, (len(frames) - i) / n_out)
        out.append((fr.astype(np.float32) * s).astype(np.uint8))
    return out

print("rendering space scene...")
f1 = fade(render(space, space_frame, 9), n_out=int(0.6 * FPS))
print("rendering Mars scene...")
f2 = fade(render(mars, mars_frame, 30), n_in=int(0.6 * FPS))
tag = f"{TILT_DEG:g}deg"
name = f"design_v7_{tag}_quick.mp4" if QUICK else f"design_v7_{tag}.mp4"
imageio.mimsave(name, f1 + f2, fps=FPS, quality=8)
print("saved", name, "-", len(f1 + f2), "frames")
