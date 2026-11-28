import os
os.environ["MUJOCO_GL"] = "egl"
import math, mujoco, imageio

N_PETALS = 8
CLOSED_DEG = -12            # petals lean slightly inward when closed
PIN_LEN, PIN_R = 5.0, 0.2
CORE_R = 1.5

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
    f'<geom type="cylinder" pos="0 0 {z:.2f}" size="0.3 0.03" rgba=".5 .5 .55 1"/>'
    for z in [0.3 + 0.3 * k for k in range(16)]
)

xml = f"""
<mujoco>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient=".4 .4 .4" diffuse=".6 .6 .6"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".8 .55 .4" rgb2=".2 .1 .1" width="512" height="3072"/>
  </asset>
  <worldbody>
    <light pos="10 -10 30" dir="-.3 .3 -1" diffuse=".9 .9 .9" castshadow="true"/>
    <geom type="plane" size="30 30 .1" rgba=".7 .35 .2 1"/>
    <geom name="pin" type="cylinder" pos="0 0 {PIN_LEN/2}" size="{PIN_R} {PIN_LEN/2}" rgba=".6 .6 .65 1"/>
    {threads}
    <geom name="core" type="cylinder" pos="0 0 7" size="{CORE_R} 2" rgba=".2 .7 .3 1"/>
    {petals}
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
for i in range(N_PETALS):
    data.qpos[model.joint(f"hinge{i}").qposadr] = math.radians(CLOSED_DEG)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, 1080, 1920)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 24, 130, -8
cam.lookat[:] = [0, 0, 5.5]
renderer.update_scene(data, camera=cam)
imageio.imwrite("design_v1.png", renderer.render())
renderer.close()
print("saved design_v1.png")
