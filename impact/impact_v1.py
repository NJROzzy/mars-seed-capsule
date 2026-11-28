import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Design assumptions ----
M_CAP, M_PIN = 25000.0, 1500.0       # kg
PIN_LEN, PIN_R, DISK_R = 8.0, 0.2, 3.4
G_LIMIT = 25.0                       # g the capsule interior tolerates
S_MAX = 4.0                          # absorber stroke, m
G_E, G_MARS = 9.80665, 3.71
F_LIM = M_CAP * G_LIMIT * G_E        # absorber crush force, N
K_E, K_B, C_B = 2e8, 2e9, 1e6        # elastic stiffness, bottoming stiffness, bottoming damping
K_NOSE, K_DISK = 0.5, 1.0            # Poncelet shape factors (pin tip, flat disk)
SOILS = {                            # (strength Rt in Pa, density kg/m^3)
    "loose regolith": (0.2e6, 1400.0),
    "compacted regolith": (2e6, 1800.0),
    "duricrust / ice-rich": (10e6, 2000.0),
}
A_PIN, A_DISK, PERIM = math.pi * PIN_R**2, math.pi * DISK_R**2, 2 * math.pi * PIN_R

class Result: pass

def simulate(v0, Rt, rho, dt=2e-4, tmax=6.0, record=False):
    tau = 0.2 * Rt                                   # skin friction on the pin
    def loads(zp, vp, zc, vc, sp):
        s = zc - zp                                  # absorber compression
        f_soil = A_PIN * (Rt + K_NOSE * rho * vp * vp) + tau * PERIM * min(max(zp, 0.0), PIN_LEN)
        f_abs = max(K_E * (s - sp), 0.0)
        if s > S_MAX:                                # absorber bottomed out
            f_abs += K_B * (s - S_MAX) + C_B * max(vc - vp, 0.0)
        f_disk = A_DISK * (Rt + K_DISK * rho * vc * vc) if (zc >= PIN_LEN and vc > 0) else 0.0
        return f_soil, f_abs, f_disk
    def deriv(y, sp):
        zp, vp, zc, vc = y
        f_soil, f_abs, f_disk = loads(zp, vp, zc, vc, sp)
        return [vp, (f_abs - f_soil) / M_PIN + G_MARS, vc, (-f_abs - f_disk) / M_CAP + G_MARS]

    y, sp, t, n = [0.0, v0, 0.0, v0], 0.0, 0.0, 0   # depths and speeds, positive downward
    r = Result(); r.peak_g = r.stroke = r.pin_depth = r.travel = 0.0
    T, G, S, Z = [], [], [], []
    while t < tmax:
        k1 = deriv(y, sp)
        k2 = deriv([y[i] + 0.5 * dt * k1[i] for i in range(4)], sp)
        k3 = deriv([y[i] + 0.5 * dt * k2[i] for i in range(4)], sp)
        k4 = deriv([y[i] + dt * k3[i] for i in range(4)], sp)
        y = [y[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(4)]
        y[1], y[3] = max(y[1], 0.0), max(y[3], 0.0)  # no rebound
        s = y[2] - y[0]
        if K_E * (s - sp) > F_LIM:                   # absorber yields (crushes)
            sp = s - F_LIM / K_E
        t += dt; n += 1
        f_soil, f_abs, f_disk = loads(y[0], y[1], y[2], y[3], sp)
        g = (f_abs + f_disk) / M_CAP / G_E
        r.peak_g = max(r.peak_g, g); r.stroke = max(r.stroke, s)
        r.pin_depth = max(r.pin_depth, y[0]); r.travel = max(r.travel, y[2])
        if record and n % 25 == 0:
            T.append(t); G.append(g); S.append(s); Z.append(y[0])
        if y[1] < 1e-3 and y[3] < 1e-3:
            break
    r.disk = r.travel >= PIN_LEN
    r.t_end, r.hist = t, (T, G, S, Z)
    return r

speeds = np.arange(10, 301, 10)
res = {name: [simulate(v, *p) for v in speeds] for name, p in SOILS.items()}

print(f"Safe impact speeds (<= {G_LIMIT:.0f} g, stroke not bottomed, disk does not hit ground):")
for name, rs in res.items():
    ok = [int(v) for v, r in zip(speeds, rs)
          if r.peak_g <= G_LIMIT * 1.05 and not r.disk and r.stroke < S_MAX]
    print(f"  {name:22s}", f"{min(ok)}-{max(ok)} m/s" if ok else "none")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for name, rs in res.items():
    ax[0].semilogy(speeds, [max(r.peak_g, 1e-1) for r in rs], label=name)
    ax[1].plot(speeds, [r.travel for r in rs], label=name)
    ax[2].plot(speeds, [r.stroke for r in rs], label=name)
ax[0].axhline(G_LIMIT, color="k", ls="--"); ax[0].set_title("Capsule peak deceleration (g)")
ax[1].axhline(PIN_LEN, color="k", ls="--"); ax[1].set_title("Capsule travel (m); dashed = disk hits ground")
ax[2].axhline(S_MAX, color="k", ls="--"); ax[2].set_title("Absorber stroke used (m); dashed = bottomed")
for a in ax: a.set_xlabel("impact speed (m/s)"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("impact_sweep.png", dpi=150)

c = simulate(60, *SOILS["compacted regolith"], record=True)
T, G, S, Z = c.hist
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(T, G); ax[0].axhline(G_LIMIT, color="k", ls="--"); ax[0].set_title("Capsule deceleration (g)")
ax[1].plot(T, S); ax[1].axhline(S_MAX, color="k", ls="--"); ax[1].set_title("Absorber stroke (m)")
ax[2].plot(T, Z); ax[2].axhline(PIN_LEN, color="k", ls="--"); ax[2].set_title("Pin depth (m)")
for a in ax: a.set_xlabel("time (s)")
plt.tight_layout(); plt.savefig("impact_case.png", dpi=150)
print("saved impact_sweep.png, impact_case.png")
