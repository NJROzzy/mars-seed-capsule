import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G_LIMIT, G_E, G_MARS, DISK_R = 25.0, 9.80665, 3.71, 3.4
K_E, K_B, C_B = 2e8, 2e9, 1e6
K_NOSE, K_DISK = 0.5, 1.0
A_DISK = math.pi * DISK_R**2

DESIGNS = {   # m_cap/m_pin (kg), pin_len = disk height above tip (m), tip_r / flight_r (m), s_max stroke (m)
    "1 baseline (25 t)":         dict(m_cap=25000, m_pin=1500, pin_len=8.0,  tip_r=0.20, flight_r=0.20, s_max=4.0),
    "2 wide + threads":          dict(m_cap=25000, m_pin=3500, pin_len=8.0,  tip_r=0.35, flight_r=0.70, s_max=4.0),
    "3 wide + threads + long":   dict(m_cap=25000, m_pin=4500, pin_len=12.0, tip_r=0.35, flight_r=0.70, s_max=3.0),
    "4 light seed (5 t)":        dict(m_cap=5000,  m_pin=600,  pin_len=8.0,  tip_r=0.25, flight_r=0.50, s_max=3.0),
}
SOILS = {     # (strength Rt in Pa, density kg/m^3): rough placeholders
    "loose regolith": (0.2e6, 1400.0),
    "compacted regolith": (2e6, 1800.0),
    "duricrust / ice-rich": (10e6, 2000.0),
}
SPEEDS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 150, 200]

class Result: pass

def simulate(d, v0, Rt, rho, dt=2e-4, tmax=8.0):
    M_CAP, M_PIN, L, S_MAX = d["m_cap"], d["m_pin"], d["pin_len"], d["s_max"]
    A_PIN, PERIM = math.pi * d["tip_r"]**2, 2 * math.pi * d["flight_r"]
    F_LIM, tau = M_CAP * G_LIMIT * G_E, 0.2 * Rt
    def loads(zp, vp, zc, vc, sp):
        s = zc - zp
        f_soil = A_PIN * (Rt + K_NOSE * rho * vp * vp) + tau * PERIM * min(max(zp, 0.0), L)
        f_abs = max(K_E * (s - sp), 0.0)
        if s > S_MAX:
            f_abs += K_B * (s - S_MAX) + C_B * max(vc - vp, 0.0)
        f_disk = A_DISK * (Rt + K_DISK * rho * vc * vc) if (zc >= L and vc > 0) else 0.0
        return f_soil, f_abs, f_disk
    def deriv(y, sp):
        zp, vp, zc, vc = y
        f_soil, f_abs, f_disk = loads(zp, vp, zc, vc, sp)
        return [vp, (f_abs - f_soil) / M_PIN + G_MARS, vc, (-f_abs - f_disk) / M_CAP + G_MARS]
    y, sp, t = [0.0, v0, 0.0, v0], 0.0, 0.0
    r = Result(); r.peak_g = r.stroke = r.travel = 0.0
    while t < tmax:
        k1 = deriv(y, sp)
        k2 = deriv([y[i] + 0.5 * dt * k1[i] for i in range(4)], sp)
        k3 = deriv([y[i] + 0.5 * dt * k2[i] for i in range(4)], sp)
        k4 = deriv([y[i] + dt * k3[i] for i in range(4)], sp)
        y = [y[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(4)]
        y[1], y[3] = max(y[1], 0.0), max(y[3], 0.0)
        s = y[2] - y[0]
        if K_E * (s - sp) > F_LIM:
            sp = s - F_LIM / K_E
        t += dt
        f_soil, f_abs, f_disk = loads(y[0], y[1], y[2], y[3], sp)
        r.peak_g = max(r.peak_g, (f_abs + f_disk) / M_CAP / G_E)
        r.stroke, r.travel = max(r.stroke, s), max(r.travel, y[2])
        if y[1] < 1e-3 and y[3] < 1e-3:
            break
    r.disk = r.travel >= L
    r.bottomed = r.stroke >= S_MAX
    return r

results = {(dn, sn): [simulate(d, v, *p) for v in SPEEDS]
           for dn, d in DESIGNS.items() for sn, p in SOILS.items()}

print(f"Safe impact speeds (<= {G_LIMIT:.0f} g, disk stays off the ground, absorber not bottomed):")
for sn in SOILS:
    print(f"\n{sn}")
    for dn in DESIGNS:
        ok = [v for v, r in zip(SPEEDS, results[(dn, sn)])
              if r.peak_g <= G_LIMIT * 1.05 and not r.disk and not r.bottomed]
        print(f"  {dn:26s}", f"{min(ok)}-{max(ok)} m/s" if ok else "none (even at 5 m/s)")

fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
for ax, sn in zip(axes, SOILS):
    for dn in DESIGNS:
        rs = results[(dn, sn)]
        line, = ax.semilogy(SPEEDS, [max(r.peak_g, 0.1) for r in rs], marker="o", ms=3, label=dn)
        bad = [(v, max(r.peak_g, 0.1)) for v, r in zip(SPEEDS, rs) if r.disk or r.bottomed]
        if bad:
            ax.plot(*zip(*bad), "x", color=line.get_color(), ms=8)
    ax.axhline(G_LIMIT, color="k", ls="--")
    ax.set_title(f"{sn}\n(x = disk hits ground or absorber bottomed)", fontsize=10)
    ax.set_xlabel("impact speed (m/s)")
axes[0].set_ylabel("capsule peak deceleration (g)")
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("impact_variants.png", dpi=150)
print("\nsaved impact_variants.png")
