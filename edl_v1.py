import numpy as np
import matplotlib
matplotlib.use("Agg")                 # headless: save images, no window
import matplotlib.pyplot as plt

# --- Mars constants ---
MU = 4.2828e13        # gravitational parameter, m^3/s^2
R = 3389.5e3          # radius, m
RHO0 = 0.020          # surface air density, kg/m^3
H = 11100.0           # atmosphere scale height, m
G_EARTH = 9.80665

# --- Capsule ---
MASS = 1000.0         # kg
CD = 1.5              # drag coefficient
AREA = 12.0           # m^2 (frontal area)

def accel(state):
    x, y, vx, vy = state
    r = np.hypot(x, y)
    alt = r - R
    rho = RHO0 * np.exp(-alt / H)
    v = np.hypot(vx, vy)
    drag = 0.5 * rho * CD * AREA / MASS * v      # drag accel = drag * v vector
    ax = -MU * x / r**3 - drag * vx
    ay = -MU * y / r**3 - drag * vy
    return np.array([vx, vy, ax, ay])

def rk4(state, dt):
    k1 = accel(state)
    k2 = accel(state + 0.5 * dt * k1)
    k3 = accel(state + 0.5 * dt * k2)
    k4 = accel(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

# --- Entry conditions ---
alt0 = 125e3                     # entry interface altitude, m
speed0 = 5500.0                  # m/s
gamma = np.radians(15.0)         # entry angle below horizontal
state = np.array([0.0, R + alt0, speed0 * np.cos(gamma), -speed0 * np.sin(gamma)])

t, dt = 0.0, 0.05
T, ALT, SPD, G = [], [], [], []
while True:
    x, y, vx, vy = state
    alt = np.hypot(x, y) - R
    if alt <= 0 or t > 1000:
        break
    a = accel(state)
    # deceleration due to drag only (in Earth g)
    rho = RHO0 * np.exp(-alt / H)
    v = np.hypot(vx, vy)
    T.append(t); ALT.append(alt / 1000); SPD.append(v); G.append(0.5 * rho * CD * AREA / MASS * v**2 / G_EARTH)
    state = rk4(state, dt)
    t += dt

print(f"flight time: {t:.0f} s")
print(f"impact speed: {SPD[-1]:.0f} m/s")
print(f"peak deceleration: {max(G):.1f} g")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(SPD, ALT); ax[0].set_xlabel("speed (m/s)"); ax[0].set_ylabel("altitude (km)"); ax[0].set_title("Altitude vs speed")
ax[1].plot(T, G); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("deceleration (g)"); ax[1].set_title("Deceleration")
plt.tight_layout(); plt.savefig("edl_v1.png", dpi=150)
print("saved edl_v1.png")
