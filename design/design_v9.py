import os, sys, math
os.environ["MUJOCO_GL"] = "egl"
import numpy as np
import mujoco
import imageio
import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont

# design_v9: angled "dart" entry on Mars with a longer pin, then the capsule body swivels upright
# on top of the absorber sleeve while the pin stays slanted in the ground. Petals stay closed.
#
# usage: python design_v9.py [quick] [angle] [pin=<metres>] [check]
#   angle  entry angle from vertical in degrees (default 50)
#   pin=   PIN_LENGTH override (default 12)
#   check  only print the safe screw-in depth and exit (no rendering)
ARGS = sys.argv[1:]
QUICK = "quick" in ARGS
CHECK_ONLY = "check" in ARGS
_kv = dict(a.split("=", 1) for a in ARGS if "=" in a)
_nums = [a for a in ARGS if a not in ("quick", "check") and "=" not in a]
TILT_DEG = float(_nums[0]) if _nums else 50.0
TILT = math.radians(TILT_DEG)
AXIS = np.array([math.sin(TILT), 0.0, math.cos(TILT)])   # pin axis (tip -> capsule) = reverse of travel direction
FPS, W, H = (15, 640, 360) if QUICK else (30, 1280, 720)
HERO_W, HERO_H = 1920, 1080
TAG = f"{TILT_DEG:g}deg"
GITHUB = "github.com/NJROzzy/mars-capsule-"

# ---------- geometry (all heights measured along the pin axis from the tip) ----------
PIN_LENGTH = float(_kv.get("pin", 12.0))  # bare pin from the tip to the bottom of the absorber sleeve (v8: 9 m)
SLEEVE_LEN, SLEEVE_R = 3.0, 0.75
BALL_R = 0.8                              # swivel ball on top of the sleeve
SW = PIN_LENGTH + SLEEVE_LEN              # swivel centre (top of the sleeve)
Z0 = SW + 0.95                            # heat-shield disk (its underside clears the ball in any orientation)
N = 8
OUTER = (-20.0, 30.0, 100.0)              # petal angles: closed, partial, open (degrees); v9 uses closed only
INNER = (-8.0, 20.0, 65.0)
ROD_R = 0.35
PITCH = 1.0
IMPACT_DEPTH, STROKE, DRILL_DEPTH = 4.0, 2.0, 3.5
DRILL_TARGET = 2.0                        # screw-in we want to reach without any pod / rim touching the ground
CLEARANCE = 0.15                          # m kept between the lowest capsule point and the ground
WATER, ALGAE, STEEL = ".2 .5 1 1", ".3 .9 .3 1", ".7 .7 .75 1"
PLUME = 0.5                               # thruster / RCS plume opacity scale (short, semi-transparent)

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

# impact ejecta: debris chips (stay where they land) and dust puffs (drift down and thin out)
N_DEB, N_DST = 70, 40
prng = np.random.default_rng(23)
DEB_SIZE = prng.uniform(0.05, 0.22, N_DEB)
particles = "".join(
    f'<geom name="deb{k}" type="ellipsoid" size="{s:.3f} {s*.8:.3f} {s*.6:.3f}" pos="0 0 -5" '
    f'euler="{prng.uniform(0,180):.0f} {prng.uniform(0,180):.0f} 0" rgba=".33 .18 .11 0" '
    f'contype="0" conaffinity="0"/>' for k, s in enumerate(DEB_SIZE))
particles += "".join(f'<geom name="dst{k}" type="sphere" size="0.5" pos="0 0 -5" rgba=".78 .58 .42 0" '
                     f'contype="0" conaffinity="0"/>' for k in range(N_DST))

# ---------- the capsule ----------
# assy (pin, rigid with the tip)
#  └ carrier: absorber sleeve + swivel ball, slides STROKE down the pin on impact
#     └ capsule: disk, pods, petals ... swivels about the ball centre (despin / upright / respin joints)
def capsule_xml(stage, glow, tilt_deg=0.0):
    pin = pipe((0, 0, 0), (0, 0, SW - STROKE), ROD_R, ".6 .6 .65 1")       # top hides in the ball after the stroke
    pin += pipe((0, 0, 0), (0, 0, 0.9), 0.42, ".35 .35 .4 1")
    spp = 14
    thread_turns = (PIN_LENGTH - 1.5) / PITCH                               # thread from 1 m up to just below the sleeve
    helix = [(0.5 * math.cos(2 * math.pi * k / spp), 0.5 * math.sin(2 * math.pi * k / spp),
              1.0 + PITCH * k / spp) for k in range(int(thread_turns * spp) + 1)]
    for a, b in zip(helix, helix[1:]):
        pin += pipe(a, b, 0.1, ".8 .8 .85 1")

    sleeve = pipe((0, 0, SW - SLEEVE_LEN), (0, 0, SW), SLEEVE_R, ".95 .6 .1 1")
    for k in range(4):
        z = SW - SLEEVE_LEN + 0.15 + k * 0.65
        sleeve += pipe((0, 0, z), (0, 0, z + 0.08), SLEEVE_R + 0.06, ".6 .35 .05 1")
    sleeve += pipe((0, 0, SW - 0.62), (0, 0, SW - 0.45), SLEEVE_R + 0.16, ".25 .25 .28 1")   # swivel collar
    sleeve += f'<geom type="sphere" pos="0 0 {SW}" size="{BALL_R}" rgba=".42 .42 .46 1"/>'   # swivel ball
    sleeve += f'<site name="swivel" pos="0 0 {SW}" size="0.05"/>'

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
        thr += pipe(P(0.8), P(2.0), 0.22, "1 .55 .1 0", f'name="tflame{k}" contype="0" conaffinity="0"')

    for k, (x, dz) in enumerate([(3.3, -1), (-3.3, 1), (3.3, 1), (-3.3, -1)]):
        thr += pipe((x, 0, Z0 - 0.15), (x, 0, Z0 + 0.15), 0.15, ".3 .3 .35 1")
        thr += pipe((x, 0, Z0 + 0.15 * dz), (x, 0, Z0 + 0.9 * dz), 0.1, "1 .8 .4 0",
                    f'name="rcs{k}" contype="0" conaffinity="0"')

    stage_xml = ""
    if stage:
        st = pipe((0, 0, Z0 + 3.2), (0, 0, Z0 + 5.8), 0.3, STEEL)
        st += pipe((0, 0, Z0 + 5.8), (0, 0, Z0 + 8.8), 1.3, ".8 .8 .82 1")
        for k in range(3):
            st += pipe(pt(0.7, 120 * k, 8.8), pt(0.7, 120 * k, 9.4), 0.35, ".3 .3 .35 1")
            st += pipe(pt(0.7, 120 * k, 9.4), pt(0.7, 120 * k, 13.0), 0.35, ".7 .8 1 0",
                       f'name="sflame{k}" contype="0" conaffinity="0"')
        stage_xml = f'<body name="tmi"><joint name="sep" type="slide" axis="0 0 1"/>{st}</body>'

    glow_xml = ""
    if glow:
        glow_xml = (
            f'<geom name="glowA" type="ellipsoid" pos="0 0 {Z0-0.5}" size="4.6 4.6 3.2" rgba="1 .55 .15 0" contype="0" conaffinity="0"/>'
            f'<geom name="glowB" type="ellipsoid" pos="0 0 {Z0-3.0}" size="1.8 1.8 4.2" rgba="1 .85 .5 0" contype="0" conaffinity="0"/>'
            f'<geom name="trail" type="cylinder" fromto="0 0 {Z0+5.5} 0 0 {Z0+40}" size="2.2" rgba="1 .6 .3 0" contype="0" conaffinity="0"/>')

    return f"""
    <!-- assembly frame is rotated about the pin tip (body origin), so lift / stroke / spin act along the pin axis -->
    <body name="assy" euler="0 {tilt_deg} 0">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <joint name="tilt" type="hinge" axis="0 1 0" pos="0 0 {Z0}"/>
      <joint name="spin" type="hinge" axis="0 0 1"/>
      {pin}
      {glow_xml}
      <body name="carrier">
        <joint name="stroke" type="slide" axis="0 0 1"/>
        {sleeve}
        <body name="capsule">
          <!-- despin/respin cancel the pin's spin so "upright" always turns about the world y axis -->
          <joint name="despin" type="hinge" axis="0 0 1" pos="0 0 {SW}" armature="1"/>
          <joint name="upright" type="hinge" axis="0 1 0" pos="0 0 {SW}" armature="1"/>
          <joint name="respin" type="hinge" axis="0 0 1" pos="0 0 {SW}" armature="1"/>
          {pipe((0, 0, SW), (0, 0, Z0), 0.45, ".5 .5 .55 1")}
          <geom type="cylinder" pos="0 0 {Z0}" size="3.4 0.1" rgba=".25 .25 .28 1"/>
          {pipe((0, 0, Z0), (0, 0, Z0 + 3.2), 0.6, ".55 .55 .6 1")}
          {pipes}
          {thr}
          {petals}
          {stage_xml}
        </body>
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

# low warm sun (14 deg above the horizon) from the front-right of the side-on shots -> long shadows
SUN_EL, SUN_AZ = math.radians(14), math.radians(-55)
SUN = np.array([math.cos(SUN_EL) * math.cos(SUN_AZ), math.cos(SUN_EL) * math.sin(SUN_AZ), math.sin(SUN_EL)])
_v = lambda a: " ".join(f"{x:.3f}" for x in a)
MARS_XML = f"""
<mujoco>
  <statistic extent="40" center="0 0 3"/>
  <visual>
    <global offwidth="{max(W, HERO_W)}" offheight="{max(H, HERO_H)}"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight active="0" ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
    <map fogstart="4" fogend="18" haze="0.35" shadowscale="2.6" zfar="60"/>
    <rgba fog=".80 .60 .41 1" haze=".88 .68 .46 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".88 .68 .46" rgb2=".50 .34 .22" width="512" height="3072"/>
    <hfield name="terrain" file="terrain.png" size="80 80 14 1"/>
    <material name="dust" rgba=".72 .38 .22 1"/>
  </asset>
  <worldbody>
    <light name="sun" directional="true" castshadow="true" pos="{_v(SUN * 60)}" dir="{_v(-SUN)}"
           diffuse="1.30 .96 .65" specular=".25 .2 .14" ambient=".36 .26 .18"/>
    <light name="sky" directional="true" castshadow="false" dir="0 0 -1" diffuse=".22 .16 .11" specular="0 0 0"/>
    <light name="fill" pos="-20 -30 14" dir="20 30 -12" diffuse="0 0 0" specular="0 0 0" castshadow="false"/>
    <geom type="plane" size="800 800 .1" pos="0 0 -0.03" material="dust"/>
    <geom type="hfield" hfield="terrain" pos="0 0 0" material="dust" contype="0" conaffinity="0"/>
    {rocks}
    {clouds}
    {particles}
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

def set_attitude(model, data, spin_q, upright_q):
    """Pin spin about its axis; capsule body swivel about world y (spin cancelled across the swivel)."""
    set_q(model, data, "spin", spin_q)
    set_q(model, data, "despin", -spin_q)
    set_q(model, data, "upright", upright_q)
    set_q(model, data, "respin", spin_q)

# ---------- ground clearance of the capsule (everything except the bare pin) ----------
_half = {int(mujoco.mjtGeom.mjGEOM_SPHERE): lambda s: (s[0], s[0], s[0]),       # half-extents per shape
         int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): lambda s: (s[0], s[1], s[2]),
         int(mujoco.mjtGeom.mjGEOM_CYLINDER): lambda s: (s[0], s[0], s[1]),
         int(mujoco.mjtGeom.mjGEOM_BOX): lambda s: (s[0], s[1], s[2])}
_carrier = mars.body("carrier").id
def _under_carrier(b):
    while b > 0:
        if b == _carrier: return True
        b = mars.body_parentid[b]
    return False
CHECK_GEOMS = np.array([g for g in range(mars.ngeom)                 # sleeve, ball, disk, pods, petals ...
                        if _under_carrier(mars.geom_bodyid[g]) and mars.geom_rgba[g][3] > 0
                        and int(mars.geom_type[g]) in _half])
CHECK_HALF = np.array([_half[int(mars.geom_type[g])](mars.geom_size[g]) for g in CHECK_GEOMS])

def lowest_point(data):
    """Lowest z of the sleeve / swivel / capsule body (exact for spheres and ellipsoids, close for cylinders)."""
    R = data.geom_xmat[CHECK_GEOMS].reshape(-1, 3, 3)
    return float((data.geom_xpos[CHECK_GEOMS, 2] - np.sqrt(((R[:, 2, :] * CHECK_HALF) ** 2).sum(1))).min())

_probe = mujoco.MjData(mars)
def worst_clearance(burial):
    """Worst lowest point for a given burial depth: any spin angle, slanted and all along the swivel to upright."""
    set_q(mars, _probe, "lift", -burial)
    set_q(mars, _probe, "stroke", -STROKE)
    set_petals(mars, _probe, OUTER[0], INNER[0])
    lo = np.inf
    for up in np.linspace(0.0, -TILT, 9):
        for spin in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            set_attitude(mars, _probe, spin, up)
            mujoco.mj_kinematics(mars, _probe)
            lo = min(lo, lowest_point(_probe))
    return lo

_lo, _hi = 0.0, IMPACT_DEPTH + DRILL_DEPTH + 6.0
if worst_clearance(_hi) >= CLEARANCE:
    MAX_BURIAL = _hi
else:
    for _ in range(22):
        _m = 0.5 * (_lo + _hi)
        _lo, _hi = (_m, _hi) if worst_clearance(_m) >= CLEARANCE else (_lo, _m)
    MAX_BURIAL = _lo
SAFE_DRILL = max(0.0, MAX_BURIAL - IMPACT_DEPTH)
DRILL = float(min(SAFE_DRILL, DRILL_DEPTH))
print(f"pin {PIN_LENGTH:g} m (disk {Z0:.2f} m above the tip), entry {TILT_DEG:g} deg: "
      f"geometric limit for screw-in {SAFE_DRILL:.2f} m -> using {DRILL:.2f} m "
      f"(planned max {DRILL_DEPTH} m), total burial {IMPACT_DEPTH + DRILL:.2f} m along the pin")
if DRILL < DRILL_TARGET:
    print(f"  WARNING: below the {DRILL_TARGET} m screw-in target at this angle / pin length")
if MAX_BURIAL < IMPACT_DEPTH:
    print(f"  WARNING: disk/pods would touch the ground after {MAX_BURIAL:.2f} m, before the impact stroke ends")
if CHECK_ONLY:
    sys.exit(0)

# ---------- scene 1: space (coast, reorient to entry attitude, spin up) ----------
SPACE_T = 11.0
def turns_space(t):                                  # rim thrusters: spin-up to 1 rev/s
    if t < 8.3: return 0.0
    if t < 9.8: return (1.0 / 1.5) / 2 * (t - 8.3) ** 2
    return 0.75 + (t - 9.8)
def tilt_space_deg(u):
    return 90 + (TILT_DEG - 90) * seg(u, 4.5, 8.0)

def space_frame(u, data, cam):
    set_q(space, data, "lift", -Z0)
    # start side-on (pin horizontal), pitch round until the pin points along the entry direction
    set_q(space, data, "tilt", math.radians(tilt_space_deg(u)))
    set_q(space, data, "spin", -2 * math.pi * turns_space(u))
    set_q(space, data, "sep", 25 * seg(u, 2, 3.5))
    set_q(space, data, "approach", 15 * seg(u, 0, SPACE_T))
    set_petals(space, data, OUTER[0], INNER[0])
    burn = flicker(u, 0.7) if u < 2 else 0.0
    for k in range(3): set_rgba(space, f"sflame{k}", [.7, .8, 1, PLUME * burn])
    r1 = flicker(u, .8) if 4.5 <= u < 5.3 else 0.0         # start the pitch-over
    r2 = flicker(u, .8) if 7.2 <= u < 8.0 else 0.0         # null the pitch rate at the entry attitude
    for k, a in enumerate((r1, r1, r2, r2)): set_rgba(space, f"rcs{k}", [1, .8, .4, PLUME * a])
    spin_up = flicker(u) if 8.3 <= u < 9.8 else 0.0
    for k in range(4): set_rgba(space, f"tflame{k}", [1, .55, .1, PLUME * spin_up])
    orbit(cam, [0, 0, -12], 90 + 2 * u, 8, 62 + 1.5 * (Z0 - 12))

# ---------- scene 2: Mars timeline ----------
T_HIT = 8.0                       # pin tip reaches the landing zone (end of the slanted path)
V_HIT = 15.0                      # m/s along the path in the last 4 s
T_PEN = 2 * IMPACT_DEPTH / V_HIT  # constant deceleration from V_HIT to rest over IMPACT_DEPTH
T_SCREW0, SCREW_T = 8.8, 2.5      # screw-in start and duration
ROT0, ROT_T = T_SCREW0 + SCREW_T + 1.0, 12.0   # short pause, then a slow swivel upright
MARS_T = 33.0
SHOTS = (4.5, 9.0, 11.6, 19.5, 24.8, 31.3)
# cuts: wide approach | side-on hit | close screw-in | v8 pull-back | watch the swivel | final pull-back | clean hold
TURNS0 = turns_space(SPACE_T)     # still spinning at 1 rev/s from the space scene
CEN = Z0 - 4.0                    # capsule middle, along the axis from the tip

def path_left(u):
    """Distance (m) still to travel along the slanted path before the tip touches the landing zone."""
    if u >= T_HIT: return 0.0
    if u >= 4.0:   return V_HIT * (T_HIT - u)
    return V_HIT * (T_HIT - u) + 480 * ((4.0 - u) / 4.0) ** 3      # fast early descent, smooth hand-off
def penetration(u):
    tau = lin(u, T_HIT, T_HIT + T_PEN)
    return IMPACT_DEPTH * (1 - (1 - tau) ** 2)
def screw(u):
    return lin(u, T_SCREW0, T_SCREW0 + SCREW_T) if DRILL > 0 else 0.0
def turns_mars(u):
    return TURNS0 + min(u, T_HIT + T_PEN) + (DRILL / PITCH) * screw(u)
def lift_at(u):
    return path_left(u) - penetration(u) - DRILL * screw(u)
def upright_at(u):                # swivel angle (rad), ease-in / ease-out
    return -TILT * seg(u, ROT0, ROT0 + ROT_T)

# ---------- impact ejecta: ballistic under Mars gravity with light linear air drag ----------
G_MARS = 3.71
WIND = np.array([0.0, 0.6, 0.0])  # light breeze carries the dust sideways
P_DT, P_T = 1 / 120, MARS_T - T_HIT

def simulate_ejecta(n, speed, el_deg, k_drag, t_spawn, rest_z, rs, stick):
    t0 = T_HIT + rs.uniform(0, t_spawn, n)
    az = rs.uniform(0, 2 * np.pi, n)
    el = np.radians(rs.uniform(*el_deg, n))
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    d += [-0.35, 0.0, 0.0]                         # oblique hit: plume leans downrange (travel is toward -x)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    v = d * rs.uniform(*speed, n)[:, None]
    p = np.stack([0.5 * np.cos(az), 0.5 * np.sin(az), np.full(n, 0.3)], 1)
    k = rs.uniform(*k_drag, n)[:, None]
    steps = int(P_T / P_DT) + 1
    out = np.empty((steps, n, 3))
    for s in range(steps):
        live = (T_HIT + s * P_DT >= t0)[:, None]
        acc = np.array([0.0, 0.0, -G_MARS]) - k * (v - WIND)
        v = np.where(live, v + acc * P_DT, v)
        p = np.where(live, p + v * P_DT, p)
        down = p[:, 2] <= rest_z
        p[down, 2] = rest_z[down]
        if stick:
            v[down] = 0.0                              # debris chips stay where they land
        else:
            v[down, 2] = np.maximum(v[down, 2], 0.0)   # dust stops falling but keeps drifting with the breeze
        out[s] = p
    return t0, out

_rs = np.random.default_rng(31)
DEB_T0, DEB_PATH = simulate_ejecta(N_DEB, (2.5, 9.0), (30, 70), (0.05, 0.15), 0.25, DEB_SIZE * 0.5, _rs, True)
DST_T0, DST_PATH = simulate_ejecta(N_DST, (1.0, 5.0), (40, 85), (1.6, 2.8), 0.6, np.full(N_DST, 0.4), _rs, False)
DST_LIFE = _rs.uniform(11, 17, N_DST)                       # dust has thinned out well before the final hold
DEB_IDS = np.array([mars.geom(f"deb{k}").id for k in range(N_DEB)])
DST_IDS = np.array([mars.geom(f"dst{k}").id for k in range(N_DST)])

FILL = np.array([.75, .7, .65])
shake_rng = np.random.default_rng(5)

def mars_pose(u, data):
    lift = lift_at(u)
    set_q(mars, data, "lift", lift)
    set_q(mars, data, "tilt", 0.0)
    set_attitude(mars, data, -2 * math.pi * turns_mars(u), upright_at(u))
    set_q(mars, data, "stroke", -STROKE * seg(u, T_HIT, T_HIT + 0.8))
    set_petals(mars, data, OUTER[0], INNER[0])                 # petals stay closed
    screwing = DRILL > 0 and T_SCREW0 <= u < T_SCREW0 + SCREW_T
    for k in range(4): set_rgba(mars, f"tflame{k}", [1, .55, .1, PLUME * flicker(u) if screwing else 0.0])
    heat = 1.0 if u < 3 else 1 - seg(u, 3, 5)                 # entry plasma, fading as it slows
    set_rgba(mars, "glowA", [1, .55, .15, .5 * heat * (.8 + .2 * math.sin(30 * u))])
    set_rgba(mars, "glowB", [1, .85, .5, .75 * heat])
    set_rgba(mars, "trail", [1, .6, .3, .3 * heat])
    # ejecta
    i = int(round(min(max(u - T_HIT, 0.0), P_T) / P_DT))
    mars.geom_pos[DEB_IDS] = DEB_PATH[i]
    mars.geom_rgba[DEB_IDS, 3] = (u >= DEB_T0).astype(float)
    tau = u - DST_T0
    mars.geom_pos[DST_IDS] = DST_PATH[i]
    mars.geom_size[DST_IDS, 0] = 0.35 + 2.4 * (1 - np.exp(-np.clip(tau, 0, None) / 2.5))
    mars.geom_rgba[DST_IDS, 3] = np.where(tau >= 0, 0.2 * np.clip(tau / 0.2, 0, 1)
                                          * np.clip(1 - tau / DST_LIFE, 0, 1) ** 1.5, 0.0)
    mars.light_diffuse[mars.light("fill").id] = FILL * seg(u, SHOTS[5] - 1.0, SHOTS[5])   # light the final hold
    return lift

def mars_frame(u, data, cam):
    lift = mars_pose(u, data)
    mujoco.mj_kinematics(mars, data)
    ball = data.site_xpos[mars.site("swivel").id].copy()
    centre = (lift + CEN) * AXIS
    hold_t = 0.55 * ball + [0, 0, 1.0]                          # framing for the swivel and the end shots
    end_t = 0.5 * (ball + [0, 0, 3.0])
    if u < SHOTS[0]:                                            # wide approach from beyond the landing zone
        aim(cam, (-230, -270, 75), mix([0, 0, 2], centre, 0.5))
    elif u < SHOTS[1]:                                          # side-on: slanted path, then the pin goes in
        w = seg(u, SHOTS[0], T_HIT + 0.2)
        orbit(cam, mix((CEN + 18) * AXIS, (CEN - 2) * AXIS, w), 90, -3, 76 - 30 * w)
    elif u < SHOTS[2]:                                          # close on the screw-in, from the side the pin enters
        w = lin(u, SHOTS[1], SHOTS[2])
        orbit(cam, 2.0 * AXIS + [0, 0, 0.6], 108 + 4 * w, -5, 21 - 2 * w)
    elif u < SHOTS[3]:                                          # v8 pull-back (the swivel starts during it)
        w = seg(u, SHOTS[2], SHOTS[3])
        orbit(cam, mix(2.0 * AXIS + [0, 0, 0.6], hold_t, w), 112 - 14 * w, -5 - 7 * w, 19 + 23 * w)
    elif u < SHOTS[4]:                                          # watch the swivel finish
        w = seg(u, SHOTS[3], SHOTS[4])
        orbit(cam, hold_t, 98 - 6 * w, -12 + 4 * w, 42 - 4 * w)
    else:                                                       # final pull-back, then the clean hold
        w = seg(u, SHOTS[4], SHOTS[5])
        orbit(cam, mix(hold_t, end_t, w), 92 + 10 * w, -8 - 3 * w, 38 + 18 * w)
    amp = 0.4 * (1 - seg(u, T_HIT, T_HIT + 1.0)) if u >= T_HIT else 0.0   # impact shake
    cam.lookat[:] = cam.lookat + amp * shake_rng.standard_normal(3)

# ---------- telemetry overlay (values come from the same functions that drive the animation) ----------
def _font(size, bold=False, mono=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    path = f"/usr/share/fonts/truetype/dejavu/{name}{'-Bold' if bold else ''}.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size=size)

MONO = _font(max(10, int(H * 0.026)), mono=True)
def clock(t):
    sgn = "-" if t < 0 else "+"
    t = abs(t)
    return f"{sgn}{int(t // 60):02d}:{t % 60:04.1f}"
def rate(f, u, h=1 / 240):
    return (f(u + h) - f(u - h)) / (2 * h)

def telem_space(u):
    return [("MET", clock(u)[1:]), ("PHASE", "cruise / entry prep"), ("ALT", "     --"), ("SPEED", "     --"),
            ("PIN", f"{tilt_space_deg(u):6.1f} deg from vertical"),
            ("SPIN", f"{rate(turns_space, u) * 60:6.1f} rpm")], 1.0

def telem_mars(u):
    lift = lift_at(u)
    body = TILT_DEG + math.degrees(upright_at(u))
    rows = [("MET", clock(SPACE_T + u)[1:] + f"   T{clock(u - T_HIT)}"),
            ("TIP", f"{lift * math.cos(TILT):7.1f} m alt" if lift >= 0 else f"{-lift:7.2f} m in ground (axial)"),
            ("SPEED", f"{abs(rate(lift_at, u)):7.1f} m/s"),
            ("PIN", f"{TILT_DEG:7.1f} deg from vertical"),
            ("BODY", f"{body:7.1f} deg from vertical"),
            ("SPIN", f"{rate(turns_mars, u) * 60:7.1f} rpm")]
    return rows, 1.0 - seg(u, SHOTS[5] - 0.6, SHOTS[5])        # clean final hold: no overlay

def overlay(frame, rows, alpha):
    if alpha <= 0.01:
        return frame
    img = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    pad, lh = int(H * 0.018), int(H * 0.036)
    w = int(max(d.textlength(f"{k:<6}{v}", font=MONO) for k, v in rows)) + 2 * pad
    h = 2 * pad + lh * len(rows)
    x0, y0 = int(H * 0.03), H - h - int(H * 0.03)
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(12, 7, 4, int(140 * alpha)))
    for i, (k, v) in enumerate(rows):
        d.text((x0 + pad, y0 + pad + i * lh), f"{k:<6}{v}", font=MONO, fill=(255, 214, 170, int(235 * alpha)))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))

# ---------- title / closing cards ----------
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

# ---------- output (frames are streamed to disk) ----------
def faded(frame, i, n, n_in, n_out):
    s = 1.0
    if n_in:  s = min(s, (i + 1) / n_in)
    if n_out: s = min(s, (n - i) / n_out)
    return frame if s >= 1.0 else (frame.astype(np.float32) * s).astype(np.uint8)

def make_renderer(model, h, w, atmosphere):
    r = mujoco.Renderer(model, h, w)
    if atmosphere:
        r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        r.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
    return r

def write_still(writer, img, seconds, fade_in, fade_out):
    n = int(seconds * FPS)
    for i in range(n):
        writer.append_data(faded(img, i, n, int(fade_in * FPS), int(fade_out * FPS)))
    return n

SWIVEL_LOW = []                   # (u, lowest point) for every rendered frame of the swivel
def write_scene(writer, model, frame_fn, seconds, fade_in, fade_out, telem, atmosphere=False):
    data, cam = mujoco.MjData(model), mujoco.MjvCamera()
    renderer = make_renderer(model, H, W, atmosphere)
    n = int(seconds * FPS)
    for f in range(n):
        u = f / FPS
        frame_fn(u, data, cam)
        mujoco.mj_forward(model, data)
        if model is mars and ROT0 <= u <= ROT0 + ROT_T + 0.5:
            SWIVEL_LOW.append((u, lowest_point(data)))
        renderer.update_scene(data, camera=cam)
        img = overlay(renderer.render(), *telem(u))
        writer.append_data(faded(img, f, n, int(fade_in * FPS), int(fade_out * FPS)))
    renderer.close()
    return n

def hero_still():
    """1920x1080 still: capsule upright on its slanted pin, side-on, low sun plus fill light."""
    u = MARS_T - 0.5
    data, cam = mujoco.MjData(mars), mujoco.MjvCamera()
    mars_pose(u, data)
    mars.light_diffuse[mars.light("fill").id] = FILL
    mujoco.mj_forward(mars, data)
    ball = data.site_xpos[mars.site("swivel").id]
    orbit(cam, 0.5 * (ball + [0, 0, 3.0]), 100, -5, 36)
    renderer = make_renderer(mars, HERO_H, HERO_W, True)
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    renderer.close()
    mars.light_diffuse[mars.light("fill").id] = 0
    return img

name = f"design_v9_{TAG}_quick.mp4" if QUICK else f"design_v9_{TAG}.mp4"
writer = imageio.get_writer(name, fps=FPS, quality=8, macro_block_size=8)
total = 0
print("title card...")
total += write_still(writer, TITLE, 3.0, 0.6, 0.6)
print("rendering space scene...")
total += write_scene(writer, space, space_frame, SPACE_T, 0.6, 0.6, telem_space)
print("rendering Mars scene...")
total += write_scene(writer, mars, mars_frame, MARS_T, 0.6, 0.0, telem_mars, atmosphere=True)
print("closing card...")
total += write_still(writer, CLOSING, 4.0, 0.8, 0.8)
writer.close()
print("saved", name, "-", total, "frames,", f"{total / FPS:.1f} s")

lows = np.array([lo for _, lo in SWIVEL_LOW])
worst = int(lows.argmin())
print(f"swivel upright: checked {len(lows)} frames, lowest capsule point {lows.min():.2f} m above ground "
      f"(at t={SWIVEL_LOW[worst][0]:.1f} s)" + ("" if lows.min() >= 0 else "  <-- TOUCHES THE GROUND"))

hero = f"hero_v9_{TAG}.png"
iio.imwrite(hero, hero_still())
print("saved", hero)
