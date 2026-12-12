# Mars Seed Capsule

**Work in progress.** Live site coming soon.

A one-way experiment concept: can Earth life grow, adapt, and eventually evolve on Mars?

A large (~25 t) sealed habitat capsule carries an Earth environment (microbes, algae, water) to Mars on a single burn, lands pin-point using a screw-in penetrator pin, and then runs a staged experiment: sealed growth first, then gradual, controlled exposure to the Martian environment while collecting data. The capsule does not return. The goal is data that informs how Mars could one day be made habitable.

## Science question
Do Earth organisms survive, reproduce, and adapt in Martian regolith, pressure, cold, and radiation, and how fast does that change as exposure increases?

## Experiment stages
1. Sealed hold: culture grows inside; baseline data.
2. Staged opening: lotus petals open gradually, exposing a controlled portion to Mars.
3. Monitoring: sensors log temperature, pressure, gases, light, radiation, growth.
4. Control chamber stays sealed for comparison.

## What is built so far
- `edl/` entry, descent and landing simulation (RK4, atmosphere, drag, parachute, retro-rocket variants)
- `impact/` penetrator impact model: pin + shock absorber, soil resistance, g-load limits, slanted-pin extension
- `design/` MuJoCo 3D design and landing videos: [link to video]

## Key results (placeholder soil and material values)
- For a 25 t capsule, the pin and absorber alone give a narrow safe impact window, so braking is needed.
- A vertical pin survives better than a tilted pin falling vertically; a velocity-aligned "dart" entry is the next case to model.

## Limitations
- Soil strength, pin material, and lateral resistance are placeholders, not measured Mars data.
- Planetary protection (COSPAR) is not yet addressed in the design.

## Next
- Dart-style entry at an angle, with velocity aligned to the pin
- Launch cost and mass model (5, 10, 25 t)
- Telemetry and data-analysis layer
- GPU Monte Carlo of landing outcomes (CUDA, Jetson)

## Run it
python -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib mujoco imageio imageio-ffmpeg
python impact/impact_v3.py 3