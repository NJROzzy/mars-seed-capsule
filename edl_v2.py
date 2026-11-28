import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MU, R = 4.2828e13, 3389.5e3
RHO0, H = 0.020, 11100.0
G_EARTH = 9.80665

MASS = 1000.0
CD_CAPSULE, AREA_CAPSULE = 1.5, 12.0
CD_CHUTE, AREA_CHUTE = 0.67, 363.0      # ~21.5 m diameter parachute
DEPLOY_SPEED = 450.0                    # m/s
INFLATE_TIME = 2.0                      # s

def cda(t, t_deploy):
    """Total drag area (Cd*A), including the parachute once deployed."""
    base = CD_CAPSULE * AREA_CAPSULE
    if t_deploy is None:
        return base
    frac = min((t - t_deploy) / INFLATE_TIME, 1.0)
    return base + frac * CD_CHUTE * AREA_CHUTE

def deriv(state, t, t_deploy):
    x, y, vx, vy = state
    r = np.hypot(x, y)
    rho = RHO0 * np.exp(-(r - R) / H)
    v = np.hypot(vx, vy)
    k = 0.5 * rho * cda(t, t_deploy) / MASS * v
    return np.array([vx, vy, -MU * x / r**3 - k * vx, -MU * y / r**3 - k * vy])

def rk4(state, t, dt, t_deploy):
    k1 = deriv(state, t, t_deploy)
    k2 = deriv(state + 0.5 * dt * k1, t + 0.5 * dt, t_deploy)
    k3 = deriv(state + 0.5 * dt * k2, t + 0.5 * dt, t_deploy)
    k4 = deriv(state + dt * k3, t + dt, t_deploy)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

alt0, speed0, gamma = 125e3, 5500.0, np.radians(15.0)
state = np.array([0.0, R + alt0, speed0 * np.cos(gamma), -speed0 * np.sin(gamma)])

t, dt, t_deploy = 0.0, 0.02, None
T, ALT, SPD, G = [], [], [], []
while True:
    x, y, vx, vy = state
    alt = np.hypot(x, y) - R
    if alt <= 0 or t > 2000:
        break
    v = np.hypot(vx, vy)
    if t_deploy is None and v < DEPLOY_SPEED:
        t_deploy = t
        print(f"parachute deployed at t={t:.0f} s, alt={alt/1000:.1f} km, speed={v:.0f} m/s")
    rho = RHO0 * np.exp(-alt / H)
    T.append(t); ALT.append(alt / 1000); SPD.append(v)
    G.append(0.5 * rho * cda(t, t_deploy) / MASS * v**2 / G_EARTH)
    state = rk4(state, t, dt, t_deploy)
    t += dt

print(f"flight time: {t:.0f} s")
print(f"impact speed: {SPD[-1]:.1f} m/s")
print(f"peak deceleration: {max(G):.1f} g")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(SPD, ALT); ax[0].set_xlabel("speed (m/s)"); ax[0].set_ylabel("altitude (km)"); ax[0].set_title("Altitude vs speed")
ax[1].plot(T, G); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("deceleration (g)"); ax[1].set_title("Deceleration")
plt.tight_layout(); plt.savefig("edl_v2.png", dpi=150)
print("saved edl_v2.png")
