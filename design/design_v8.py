import os, sys, math
os.environ["MUJOCO_GL"] = "egl"
import numpy as np
import mujoco
import imageio
import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont

# design_v8: angled "dart" entry on Mars, petals stay closed.
# usage: python design_v8.py [quick] [angle]     (angle = entry angle from vertical, degrees, default 50)
ARGS = sys.argv[1:]
QUICK = "quick" in ARGS
_nums = [a for a in ARGS if a != "quick"]
TILT_DEG = float(_nums[0]) if _nums else 50.0
TILT = math.radians(TILT_DEG)
AXIS = np.array([math.sin(TILT), 0.0, math.cos(TILT)])   # pin axis (tip -> capsule) = reverse of travel direction
FPS, W, H = (15, 640, 360) if QUICK else (30, 1280, 720)
HERO_W, HERO_H = 1920, 1080
TAG = f"{TILT_DEG:g}deg"
GITHUB = "github.com/NJROzzy/mars-capsule-"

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
for _ in range(45):                      # puffs along the slanted fall path (speed cue)
    a, rr, s = rng.uniform(0, 2 * np.pi), rng.uniform(8, 40), rng.uniform(70, 600)
    cx, cy, cz = s * AXIS + [rr * np.cos(a), rr * np.sin(a), 0.0]
    clouds += (f'<geom type="ellipsoid" pos="{cx:.1f} {cy:.1f} {cz:.0f}" '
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
    <global offwidth="{max(W, HERO_W)}" offheight="{max(H, HERO_H)}"/>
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
    <light name="fill" pos="-20 -30 14" dir="20 30 -12" diffuse="0 0 0" specular="0 0 0" castshadow="false"/>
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
def lin(t, t0, t1):
    return min(max((t - t0) / (t1 - t0), 0.0), 1.0)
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
def aim(cam, eye, target):
    """Point the free camera from `eye` at `target` (MuJoCo forward = cos(el)cos(az), cos(el)sin(az), sin(el))."""
    d = np.asarray(target, float) - np.asarray(eye, float)
    r = np.linalg.norm(d)
    cam.lookat[:] = target
    cam.distance = r
    cam.azimuth = math.degrees(math.atan2(d[1], d[0]))
    cam.elevation = math.degrees(math.asin(d[2] / r))
def orbit(cam, target, az, el, dist):
    cam.lookat[:] = target
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
mix = lambda a, b, w: (1 - w) * np.asarray(a, float) + w * np.asarray(b, float)

# ---------- how deep can the pin go at this angle? ----------
# The impact drives the pin IMPACT_DEPTH along its axis; the screw-in then adds up to DRILL_DEPTH more.
# At steep entry angles the low side of the disk / thruster pods reaches the ground first, so the
# screw-in is cut short to keep everything except the pin and absorber sleeve above ground.
CLEARANCE = 0.15                                     # m kept between the lowest pod/disk point and the ground
_probe = mujoco.MjData(mars)
_cap = mars.body("capsule").id
_half = {int(mujoco.mjtGeom.mjGEOM_SPHERE): lambda s: (s[0], s[0], s[0]),       # half-extents per shape
         int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): lambda s: (s[0], s[1], s[2]),
         int(mujoco.mjtGeom.mjGEOM_CYLINDER): lambda s: (s[0], s[0], s[1]),
         int(mujoco.mjtGeom.mjGEOM_BOX): lambda s: (s[0], s[1], s[2])}
_body_geoms = [g for g in range(mars.ngeom)
               if (mars.geom_bodyid[g] == _cap or mars.body_parentid[mars.geom_bodyid[g]] == _cap)
               and mars.geom_rgba[g][3] > 0]
def lowest_point(burial):
    """Lowest z of the capsule body (pin and sleeve excluded), worst case over a full turn of spin."""
    set_q(mars, _probe, "lift", -burial)
    set_q(mars, _probe, "stroke", -STROKE)
    set_petals(mars, _probe, OUTER[0], INNER[0])
    lo = np.inf
    for spin in np.linspace(0, 2 * math.pi, 48, endpoint=False):
        set_q(mars, _probe, "spin", spin)
        mujoco.mj_kinematics(mars, _probe)
        mujoco.mj_comPos(mars, _probe)
        for g in _body_geoms:
            c = _probe.geom_xpos[g]
            if np.linalg.norm(c - (c @ AXIS) * AXIS) < SLEEVE_R + 0.15:
                continue                                   # sleeve rides on the pin: allowed into the ground
            R = _probe.geom_xmat[g].reshape(3, 3)
            e = np.array(_half[int(mars.geom_type[g])](mars.geom_size[g]))
            lo = min(lo, c[2] - np.sqrt(((R[2] * e) ** 2).sum()))
    return lo
_lo, _hi = 0.0, IMPACT_DEPTH + DRILL_DEPTH
if lowest_point(_hi) >= CLEARANCE:
    MAX_BURIAL = _hi
else:
    for _ in range(25):
        _m = 0.5 * (_lo + _hi)
        _lo, _hi = (_m, _hi) if lowest_point(_m) >= CLEARANCE else (_lo, _m)
    MAX_BURIAL = _lo
DRILL = float(np.clip(MAX_BURIAL - IMPACT_DEPTH, 0.0, DRILL_DEPTH))
print(f"entry angle {TILT_DEG:g} deg: impact depth {IMPACT_DEPTH:.2f} m, screw-in {DRILL:.2f} m "
      f"(of {DRILL_DEPTH} m planned) -> total {IMPACT_DEPTH + DRILL:.2f} m along the pin axis")
if MAX_BURIAL < IMPACT_DEPTH:
    print(f"  WARNING: at this angle the disk/pods touch the ground after {MAX_BURIAL:.2f} m, "
          f"before the {IMPACT_DEPTH} m impact stroke is complete")

# ---------- scene 1: space (coast, reorient to entry attitude, spin up) ----------
SPACE_T = 11.0
def turns_space(t):                                  # rim thrusters: spin-up to 1 rev/s
    if t < 8.3: return 0.0
    if t < 9.8: return (1.0 / 1.5) / 2 * (t - 8.3) ** 2
    return 0.75 + (t - 9.8)

def space_frame(u, data, cam):
    set_q(space, data, "lift", -Z0)
    # start side-on (pin horizontal), pitch round until the pin points along the entry direction
    set_q(space, data, "tilt", math.radians(90 + (TILT_DEG - 90) * seg(u, 4.5, 8.0)))
    set_q(space, data, "spin", -2 * math.pi * turns_space(u))
    set_q(space, data, "sep", 25 * seg(u, 2, 3.5))
    set_q(space, data, "approach", 15 * seg(u, 0, SPACE_T))
    set_petals(space, data, OUTER[0], INNER[0])
    burn = flicker(u, 0.7) if u < 2 else 0.0
    for k in range(3): set_rgba(space, f"sflame{k}", [.7, .8, 1, burn])
    r1 = flicker(u, .8) if 4.5 <= u < 5.3 else 0.0         # start the pitch-over
    r2 = flicker(u, .8) if 7.2 <= u < 8.0 else 0.0         # null the pitch rate at the entry attitude
    for k, a in enumerate((r1, r1, r2, r2)): set_rgba(space, f"rcs{k}", [1, .8, .4, a])
    spin_up = flicker(u) if 8.3 <= u < 9.8 else 0.0
    for k in range(4): set_rgba(space, f"tflame{k}", [1, .55, .1, spin_up])
    orbit(cam, [0, 0, -12], 90 + 2 * u, 8, 62)

# ---------- scene 2: Mars (slanted dart entry, impact, screw-in, pull-back) ----------
MARS_T = 21.0
T_HIT = 8.0                       # pin tip reaches the landing zone (end of the slanted path)
V_HIT = 15.0                      # m/s along the path in the last 4 s
T_PEN = 2 * IMPACT_DEPTH / V_HIT  # constant deceleration from V_HIT to rest over IMPACT_DEPTH
T_SCREW0, SCREW_T = 8.8, 2.5      # screw-in start and duration
TURNS0 = turns_space(SPACE_T)     # still spinning at 1 rev/s from the space scene
SHOTS = (4.5, 9.0, 11.6, 19.5)    # cuts: wide approach | side-on hit | close screw-in | pull-back | clean hold

def path_left(u):
    """Distance (m) still to travel along the slanted path before the tip touches the landing zone."""
    if u >= T_HIT: return 0.0
    if u >= 4.0:   return V_HIT * (T_HIT - u)
    return V_HIT * (T_HIT - u) + 480 * ((4.0 - u) / 4.0) ** 3      # fast early descent, smooth hand-off

def penetration(u):
    tau = lin(u, T_HIT, T_HIT + T_PEN)
    return IMPACT_DEPTH * (1 - (1 - tau) ** 2)

def screw(u):                    # fraction of the screw-in done
    return lin(u, T_SCREW0, T_SCREW0 + SCREW_T) if DRILL > 0 else 0.0

def turns_mars(u):
    return TURNS0 + min(u, T_HIT + T_PEN) + (DRILL / PITCH) * screw(u)

def lift_at(u):
    return path_left(u) - penetration(u) - DRILL * screw(u)

shake_rng = np.random.default_rng(5)
FILL = np.array([.75, .7, .65])

def mars_pose(u, data):
    lift = lift_at(u)
    set_q(mars, data, "lift", lift)
    set_q(mars, data, "tilt", 0.0)
    set_q(mars, data, "spin", -2 * math.pi * turns_mars(u))
    set_q(mars, data, "stroke", -STROKE * seg(u, T_HIT, T_HIT + 0.8))
    set_petals(mars, data, OUTER[0], INNER[0])                 # petals stay closed in v8
    screwing = DRILL > 0 and T_SCREW0 <= u < T_SCREW0 + SCREW_T
    for k in range(4): set_rgba(mars, f"tflame{k}", [1, .55, .1, flicker(u) if screwing else 0.0])
    heat = 1.0 if u < 3 else 1 - seg(u, 3, 5)                 # entry plasma, fading as it slows
    set_rgba(mars, "glowA", [1, .55, .15, .5 * heat * (.8 + .2 * math.sin(30 * u))])
    set_rgba(mars, "glowB", [1, .85, .5, .75 * heat])
    set_rgba(mars, "trail", [1, .6, .3, .4 * heat])
    dp = seg(u, T_HIT, T_HIT + 2) if u >= T_HIT else 0.0      # dust puff at impact, thrown back up the pin axis
    for k in range(N_DUST):
        a = 2 * math.pi * k / N_DUST
        gid = mars.geom(f"dust{k}").id
        rad = 1 + 12 * dp
        mars.geom_pos[gid] = [rad * math.cos(a), rad * math.sin(a), 0.0] + (0.5 + 3 * dp) * AXIS
        mars.geom_size[gid][0] = 0.8 + 2.2 * dp
        mars.geom_rgba[gid] = [.8, .6, .45, .55 * (1 - dp) ** 2 if u >= T_HIT else 0.0]
    mars.light_diffuse[mars.light("fill").id] = FILL * seg(u, 18.3, 19.5)   # light up the final hero hold
    return lift

def mars_frame(u, data, cam):
    lift = mars_pose(u, data)
    centre = (lift + 8) * AXIS                                  # middle of the capsule, on the pin axis
    if u < SHOTS[0]:                                            # wide approach from beyond the landing zone
        aim(cam, (-230, -270, 75), mix([0, 0, 2], centre, 0.5))
    elif u < SHOTS[1]:                                          # side-on: slanted path, then the pin goes in
        w = seg(u, SHOTS[0], T_HIT + 0.2)
        orbit(cam, mix(26 * AXIS, 6 * AXIS, w), 90, -3, 70 - 28 * w)
    elif u < SHOTS[2]:                                          # close on the screw-in, from the side the pin enters
        w = lin(u, SHOTS[1], SHOTS[2])
        orbit(cam, 1.5 * AXIS + [0, 0, 0.3], 108 + 4 * w, -5, 18 - 2 * w)
    else:                                                       # slow pull-back, then hold
        w = seg(u, SHOTS[2], SHOTS[3])
        orbit(cam, mix(1.5 * AXIS + [0, 0, 0.3], 4.0 * AXIS, w), 112 - 14 * w, -5 - 7 * w, 16 + 24 * w)
    amp = 0.4 * (1 - seg(u, T_HIT, T_HIT + 1.0)) if u >= T_HIT else 0.0   # impact shake
    cam.lookat[:] = cam.lookat + amp * shake_rng.standard_normal(3)

# ---------- title / closing cards ----------
def _font(size, bold=False):
    path = f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size=size)

def card(lines):
    """lines: list of (text, size as fraction of height, bold, rgb)."""
    y = np.linspace(0, 1, H)[:, None, None]
    bg = (np.array([.16, .06, .04]) * (1 - y) + np.array([.03, .01, .01]) * y) * 255
    img = Image.fromarray(np.broadcast_to(bg, (H, W, 3)).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    fonts = [_font(int(H * s), b) for _, s, b, _ in lines]
    heights = [draw.textbbox((0, 0), t, font=f)[3] for (t, *_), f in zip(lines, fonts)]
    gap = int(H * 0.035)
    top = (H - sum(heights) - gap * (len(lines) - 1)) // 2
    for (text, _, _, rgb), f, h in zip(lines, fonts, heights):
        wdt = draw.textlength(text, font=f)
        draw.text(((W - wdt) / 2, top), text, font=f, fill=rgb)
        top += h + gap
    return np.asarray(img)

TITLE = card([("Mars Seed Capsule", 0.10, True, (245, 225, 205)),
              (f"angled dart entry · {TILT_DEG:g}° from vertical", 0.04, False, (215, 150, 110))])
CLOSING = card([("Mars Seed Capsule", 0.06, True, (245, 225, 205)),
                (GITHUB, 0.045, False, (215, 150, 110))])

# ---------- output (frames are streamed to disk, so full 720p fits in memory) ----------
def faded(frame, i, n, n_in, n_out):
    s = 1.0
    if n_in:  s = min(s, (i + 1) / n_in)
    if n_out: s = min(s, (n - i) / n_out)
    return frame if s >= 1.0 else (frame.astype(np.float32) * s).astype(np.uint8)

def write_still(writer, img, seconds, fade_in, fade_out):
    n = int(seconds * FPS)
    for i in range(n):
        writer.append_data(faded(img, i, n, int(fade_in * FPS), int(fade_out * FPS)))
    return n

def write_scene(writer, model, frame_fn, seconds, fade_in, fade_out):
    data, cam = mujoco.MjData(model), mujoco.MjvCamera()
    renderer = mujoco.Renderer(model, H, W)
    n = int(seconds * FPS)
    for f in range(n):
        frame_fn(f / FPS, data, cam)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        writer.append_data(faded(renderer.render(), f, n, int(fade_in * FPS), int(fade_out * FPS)))
    renderer.close()
    return n

def hero_still():
    """1920x1080 still: pin tip a few metres from the ground, side-on three-quarter view, fill light on."""
    u = T_HIT - 0.25
    data, cam = mujoco.MjData(mars), mujoco.MjvCamera()
    lift = mars_pose(u, data)
    mars.light_diffuse[mars.light("fill").id] = FILL
    mujoco.mj_forward(mars, data)
    orbit(cam, mix([0, 0, 1.5], (lift + 7) * AXIS, 0.55), 72, -4, 30)
    renderer = mujoco.Renderer(mars, HERO_H, HERO_W)
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    renderer.close()
    mars.light_diffuse[mars.light("fill").id] = 0
    return img

name = f"design_v8_{TAG}_quick.mp4" if QUICK else f"design_v8_{TAG}.mp4"
writer = imageio.get_writer(name, fps=FPS, quality=8, macro_block_size=8)
total = 0
print("title card...")
total += write_still(writer, TITLE, 3.0, 0.6, 0.6)
print("rendering space scene...")
total += write_scene(writer, space, space_frame, SPACE_T, 0.6, 0.6)
print("rendering Mars scene...")
total += write_scene(writer, mars, mars_frame, MARS_T, 0.6, 0.0)
print("closing card...")
total += write_still(writer, CLOSING, 4.0, 0.8, 0.8)
writer.close()
print("saved", name, "-", total, "frames,", f"{total / FPS:.1f} s")

hero = f"hero_{TAG}.png"
iio.imwrite(hero, hero_still())
print("saved", hero)
