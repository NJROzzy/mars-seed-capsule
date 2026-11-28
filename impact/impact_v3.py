"""impact_v3.py - slanted-pin impact model (extends impact_v2).

Adds a pin tilt angle ALPHA (from vertical) to the penetrator model:
  * capsule falls vertically at speed v; pin axis is tilted by ALPHA
  * axial speed = v*cos(ALPHA) drives the existing pin/absorber/disk model
  * lateral speed = v*sin(ALPHA) is stopped by sideways soil bearing on the pin
  * the sideways load gives a bending moment at the ground line -> pin utilization
  * the disk (perpendicular to the pin axis) touches ground earlier on its downhill
    edge: contact when travel >= L - DISK_R*tan(ALPHA)

Usage:  python impact_v3.py            (design 3)
        python impact_v3.py 2          (pick design 1-4)
Saves impact_slant.png and prints safe-speed windows per angle.
"""
import math
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G_LIMIT, G_E, G_MARS, DISK_R = 25.0, 9.80665, 3.71, 3.4
K_E, K_B, C_B = 2e8, 2e9, 1e6
K_NOSE, K_DISK = 0.5, 1.0
A_DISK = math.pi * DISK_R**2
SIGMA_Y = 1.0e9          # pin shaft yield strength, Pa (high-strength steel, placeholder)
K_LAT = 3.0              # lateral bearing multiplier on soil strength (placeholder)

DESIGNS = {
    "1 baseline (25 t)":       dict(m_cap=25000, m_pin=1500, pin_len=8.0,  tip_r=0.20, flight_r=0.20, s_max=4.0),
    "2 wide + threads":        dict(m_cap=25000, m_pin=3500, pin_len=8.0,  tip_r=0.35, flight_r=0.70, s_max=4.0),
    "3 wide + threads + long": dict(m_cap=25000, m_pin=4500, pin_len=12.0, tip_r=0.35, flight_r=0.70, s_max=3.0),
    "4 light seed (5 t)":      dict(m_cap=5000,  m_pin=600,  pin_len=8.0,  tip_r=0.25, flight_r=0.50, s_max=3.0),
}
SOILS = {
    "loose regolith":       (0.2e6, 1400.0),
    "compacted regolith":   (2e6, 1800.0),
    "duricrust / ice-rich": (10e6, 2000.0),
}
ANGLES = [0, 10, 20, 30, 40]                     # pin tilt from vertical, degrees
SPEEDS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 150, 200]


class Result:
    pass


def simulate(d, v0, alpha_deg, Rt, rho, dt=2e-4, tmax=8.0):
    a = math.radians(alpha_deg)
    M_CAP, M_PIN, L, S_MAX = d["m_cap"], d["m_pin"], d["pin_len"], d["s_max"]
    M_TOT = M_CAP + M_PIN
    A_PIN, PERIM = math.pi * d["tip_r"] ** 2, 2 * math.pi * d["flight_r"]
    D_LAT = 2 * d["flight_r"]                    # lateral projected width of threaded pin
    Z_SEC = math.pi * d["tip_r"] ** 3 / 4.0      # section modulus of solid shaft
    M_YIELD = SIGMA_Y * Z_SEC
    F_LIM, tau = M_CAP * G_LIMIT * G_E, 0.2 * Rt
    L_DISK = L - DISK_R * math.tan(a)            # axial travel at which disk edge touches ground
    va0, vl0 = v0 * math.cos(a), v0 * math.sin(a)
    gax = G_MARS * math.cos(a)

    def lateral(zp, vl):
        emb = min(max(zp, 0.0), L)
        f = K_LAT * (Rt + K_NOSE * rho * vl * vl) * D_LAT * emb if vl > 0 else 0.0
        return f, f * emb / 2.0                  # force, bending moment at ground line

    def loads(zp, vp, zc, vc, sp):
        s = zc - zp
        f_soil = A_PIN * (Rt + K_NOSE * rho * vp * vp) + tau * PERIM * min(max(zp, 0.0), L)
        f_abs = max(K_E * (s - sp), 0.0)
        if s > S_MAX:
            f_abs += K_B * (s - S_MAX) + C_B * max(vc - vp, 0.0)
        f_disk = A_DISK * (Rt + K_DISK * rho * vc * vc) if (zc >= L_DISK and vc > 0) else 0.0
        return f_soil, f_abs, f_disk

    def deriv(y, sp):
        zp, vp, zc, vc, vl = y
        f_soil, f_abs, f_disk = loads(zp, vp, zc, vc, sp)
        f_lat, _ = lateral(zp, vl)
        return [vp, (f_abs - f_soil) / M_PIN + gax,
                vc, (-f_abs - f_disk) / M_CAP + gax,
                -f_lat / M_TOT]

    y, sp, t = [0.0, va0, 0.0, va0, vl0], 0.0, 0.0
    r = Result()
    r.peak_g = r.axial_g = r.lat_g = r.stroke = r.travel = r.bend = 0.0
    n = len(y)
    while t < tmax:
        k1 = deriv(y, sp)
        k2 = deriv([y[i] + 0.5 * dt * k1[i] for i in range(n)], sp)
        k3 = deriv([y[i] + 0.5 * dt * k2[i] for i in range(n)], sp)
        k4 = deriv([y[i] + dt * k3[i] for i in range(n)], sp)
        y = [y[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(n)]
        y[1], y[3], y[4] = max(y[1], 0.0), max(y[3], 0.0), max(y[4], 0.0)
        s = y[2] - y[0]
        if K_E * (s - sp) > F_LIM:
            sp = s - F_LIM / K_E
        t += dt
        f_soil, f_abs, f_disk = loads(y[0], y[1], y[2], y[3], sp)
        f_lat, m_bend = lateral(y[0], y[4])
        ag = (f_abs + f_disk) / M_CAP / G_E
        lg = f_lat / M_TOT / G_E
        r.axial_g, r.lat_g = max(r.axial_g, ag), max(r.lat_g, lg)
        r.peak_g = max(r.peak_g, math.hypot(ag, lg))
        r.bend = max(r.bend, m_bend / M_YIELD)
        r.stroke, r.travel = max(r.stroke, s), max(r.travel, y[2])
        if y[1] < 1e-3 and y[3] < 1e-3 and y[4] < 1e-3:
            break
    r.disk = r.travel >= L_DISK
    r.bottomed = r.stroke >= S_MAX
    r.pin_ok = r.bend <= 1.0
    return r


def is_safe(r):
    return r.peak_g <= G_LIMIT * 1.05 and not r.disk and not r.bottomed and r.pin_ok


def main():
    pick = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    names = list(DESIGNS)
    results = {(dn, sn, al): [simulate(d, v, al, *p) for v in SPEEDS]
               for dn, d in DESIGNS.items() for sn, p in SOILS.items() for al in ANGLES}

    print(f"Safe impact speeds (<= {G_LIMIT:.0f} g combined, disk off ground, absorber not bottomed, pin bending <= yield)")
    for sn in SOILS:
        print(f"\n{sn}")
        for dn in DESIGNS:
            row = []
            for al in ANGLES:
                ok = [v for v, r in zip(SPEEDS, results[(dn, sn, al)]) if is_safe(r)]
                row.append(f"{al:>2}deg: " + (f"{min(ok)}-{max(ok)}" if ok else "none"))
            print(f"  {dn:26s}", " | ".join(row))

    dn = names[pick - 1]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
    for j, sn in enumerate(SOILS):
        for al in ANGLES:
            rs = results[(dn, sn, al)]
            axes[0, j].semilogy(SPEEDS, [max(r.peak_g, 0.1) for r in rs], marker="o", ms=3, label=f"{al} deg")
            axes[1, j].semilogy(SPEEDS, [max(r.bend, 1e-3) for r in rs], marker="o", ms=3, label=f"{al} deg")
        axes[0, j].axhline(G_LIMIT, color="k", ls="--")
        axes[1, j].axhline(1.0, color="r", ls="--")
        axes[0, j].set_title(sn)
        axes[1, j].set_xlabel("impact speed (m/s)")
    axes[0, 0].set_ylabel("capsule peak g (axial + lateral)")
    axes[1, 0].set_ylabel("pin bending / yield (1 = fails)")
    axes[0, 0].legend(title="pin tilt", fontsize=8)
    fig.suptitle(f"Slanted pin - {dn}")
    plt.tight_layout()
    plt.savefig("impact_slant.png", dpi=150)
    print(f"\nsaved impact_slant.png  (design: {dn})")


if __name__ == "__main__":
    main()