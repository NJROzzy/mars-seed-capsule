import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MU, R = 4.2828e13, 3389.5e3
RHO0, H = 0.020, 11100.0
G_EARTH = 9.80665

MASS0 = 1000.0                          # kg, including propellant
CD_CAPSULE, AREA_CAPSULE = 1.5, 12.0
CD_CHUTE, AREA_CHUTE = 0.67, 363.0
DEPLOY_SPEED, INFLATE_TIME = 450.0, 2.0

# --- Powered landing ---
JETTISON_ALT = 2000.0                   # m: drop chute, start guidance
T_MAX = 25000.0                         # N
ISP = 220.0                             # s
A_PROFILE = 15.0                        # m/s^2: braking the guidance plans for
V_TOUCH = 2.0                           # m/s: target touchdown speed
KP = 2.0                                # throttle gain (1/s)

def cda(t, t_deploy, t_jet):
    base = CD_CAPSULE * AREA_CAPSULE
    if t_jet is not None or t_deploy is None:
        return base
    return base + min((t - t_deploy) / INFLATE_TIME, 1.0) * CD_CHUTE * AREA_CHUTE

def thrust(state, t_jet):
    if t_jet is None:
        return 0.0
    x, y, vx, vy, m = state
    r = np.hypot(x, y)
    alt = max(r - R, 0.0)
    v = np.hypot(vx, vy)
    v_ref = max(np.sqrt(2 * A_PROFILE * alt), V_TOUCH)
    return float(np.clip(m * (MU / r**2 + KP * (v - v_ref)), 0.0, T_MAX))

def deriv(state, t, t_deploy, t_jet):
    x, y, vx, vy, m = state
    r = np.hypot(x, y)
    v = np.hypot(vx, vy)
    rho = RHO0 * np.exp(-(r - R) / H)
    k = 0.5 * rho * cda(t, t_deploy, t_jet) / m * v
    T = thrust(state, t_jet)
    at = T / m / v if v > 1e-6 else 0.0   # thrust opposes velocity
    return np.array([vx, vy,
                     -MU * x / r**3 - k * vx - at * vx,
                     -MU * y / r**3 - k * vy - at * vy,
                     -T / (ISP * G_EARTH)])

def rk4(s, t, dt, td, tj):
    k1 = deriv(s, t, td, tj)
    k2 = deriv(s + 0.5 * dt * k1, t + 0.5 * dt, td, tj)
    k3 = deriv(s + 0.5 * dt * k2, t + 0.5 * dt, td, tj)
    k4 = deriv(s + dt * k3, t + dt, td, tj)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

alt0, speed0, gamma = 125e3, 5500.0, np.radians(15.0)
state = np.array([0.0, R + alt0, speed0 * np.cos(gamma), -speed0 * np.sin(gamma), MASS0])

t, dt, t_deploy, t_jet, ignited = 0.0, 0.02, None, None, False
T_, ALT, SPD, G, TH = [], [], [], [], []
while True:
    x, y, vx, vy, m = state
    alt = np.hypot(x, y) - R
    if alt <= 0 or t > 3000:
        break
    v = np.hypot(vx, vy)
    if t_deploy is None and v < DEPLOY_SPEED:
        t_deploy = t
        print(f"parachute deployed: t={t:.0f} s, alt={alt/1000:.1f} km, speed={v:.0f} m/s")
    if t_jet is None and t_deploy is not None and alt < JETTISON_ALT:
        t_jet = t
        print(f"chute jettisoned: alt={alt:.0f} m, speed={v:.1f} m/s")
    Tn = thrust(state, t_jet)
    if Tn > 0 and not ignited:
        ignited = True
        print(f"engine ignition: alt={alt:.0f} m, speed={v:.1f} m/s")
    rho = RHO0 * np.exp(-alt / H)
    T_.append(t); ALT.append(alt); SPD.append(v); TH.append(Tn / 1000)
    G.append(0.5 * rho * cda(t, t_deploy, t_jet) / m * v**2 / G_EARTH)
    state = rk4(state, t, dt, t_deploy, t_jet)
    t += dt

print(f"flight time: {t:.0f} s")
print(f"impact speed: {SPD[-1]:.1f} m/s")
print(f"propellant used: {MASS0 - state[4]:.1f} kg")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(SPD, np.array(ALT) / 1000); ax[0].set_xlabel("speed (m/s)"); ax[0].set_ylabel("altitude (km)"); ax[0].set_title("Altitude vs speed")
ax[1].plot(T_, G); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("drag deceleration (g)"); ax[1].set_title("Aerodynamic deceleration")
ax[2].plot(T_, TH); ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("thrust (kN)"); ax[2].set_title("Engine thrust")
plt.tight_layout(); plt.savefig("edl_v3.png", dpi=150)
print("saved edl_v3.png")
