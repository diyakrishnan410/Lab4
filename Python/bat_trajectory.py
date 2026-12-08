"""Probllem Set 4: Bat Trajectory Generation"""

import numpy as np

DT = 0.002

def g(t, T, ta):
    if t < 0 or t > T:
        return 0
    if t < ta:
        return (T/(T-ta)) * (t/ta)
    elif t>T-ta:
        return (T/(T-ta)) * ((T-t)/ta)
    return T/(T-ta)

def mjt(x0, x1, t0, t1, t):
    tau = (t-t0)/(t1-t0)
    return x0 + (x1-x0) * (6*tau**5 - 15*tau**4 + 10*tau**3)

def mjt_segment(p0, p1, T, dt=DT):
    t = np.arange(0, T+dt/2, dt)
    x = np.array([mjt(p0[0], p1[0], 0, T, ti) for ti in t])
    y = np.array([mjt(p0[1], p1[1], 0, T, ti) for ti in t]) 
    return x, y

def const_speed_segment(xd,yd, T, ta=0.5, dt=DT):
    seg = np.hypot(np.diff(xd), np.diff(yd))
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    t = np.arange(0, T+dt/2, dt)
    g_t = np.array([g(ti, T, ta) for ti in t])
    dist = np.r_[0, np.cumsum((g_t[1:]+g_t[:-1]) /2 *dt)] * (L/T)
    dist *= (L/dist[-1])
    x = np.interp(dist, s, xd)
    y = np.interp(dist, s, yd)
    return x, y

def bat_curve(n=8000, round_m=0.0035):
    from scipy.ndimage import gaussian_filter1d
    right = np.array([
        (0.000, 0.035), #head, start and end point
        (0.005, 0.040),
        (0.014, 0.068), # right ear
        (0.026, 0.044),
        (0.045, 0.040), #shoulder        
        (0.085, 0.058),
        (0.120, 0.058), # upper wing edge
        (0.145, 0.045), # wing tip
        (0.120, 0.010), # Scallop
        (0.108, -0.035), #wing finger point
        (0.082, -0.005), #scallop
        (0.062, -0.050), #wing finger point
        (0.040, -0.015), #scallop
        (0.016, -0.060), #body bottom
    ])

    left = right[1:][::-1].copy(); left[:,0] *= -1
    pts = np.vstack([right, (0.0, -0.040), left, right[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    u = np.linspace(0, d[-1], n, endpoint=False)
    x = np.interp(u, d, pts[:,0])
    y = np.interp(u, d, pts[:,1])
    sig = round_m / (d[-1] / n)
    x = gaussian_filter1d(x, sig, mode="wrap")
    y = gaussian_filter1d(y, sig, mode="wrap")
    return np.r_[x, x[0]], np.r_[y, y[0]]


def moon_curve(cx=0.115, cy=0.115, r=0.035, n=3000):
    a = np.linspace(0, 2*np.pi, n)
    return cx + r*np.sin(a), cy - r*np.cos(a)

def make_bat_trajectory(T_bat=14.0, T_moon=5.0, T_mjt=3.0, ta=0.5, dt=DT):
    bx, by = bat_curve()
    mx, my = moon_curve()

    bat_x, bat_y = const_speed_segment(bx, by, T_bat, ta, dt)
    moon_x, moon_y = const_speed_segment(mx, my, T_moon, ta, dt)

    origin = (0.0, 0.0)
    m0x, m0y = mjt_segment(origin, (bat_x[0], bat_y[0]), T_mjt, dt)
    m1x, m1y = mjt_segment((bat_x[-1], bat_y[-1]), (moon_x[0], moon_y[0]), T_mjt, dt)
    m2x, m2y = mjt_segment((moon_x[-1], moon_y[-1]), origin, T_mjt, dt)

    parts = [
        (m0x, m0y, 0),
        (bat_x, bat_y, 1),
        (m1x, m1y, 0),
        (moon_x, moon_y, 1),
        (m2x, m2y, 0),]

    xs, ys, leds = [], [], []
    for k, (px, py, l) in enumerate(parts):
        if k > 0:
            px = px[1:]
            py = py[1:]
        xs.append(px)
        ys.append(py)
        leds.append(np.full(len(px),l, float))
    x, y, led = np.concatenate(xs), np.concatenate(ys), np.concatenate(leds)
    t = np.arange(len(x)) * dt
    return t, x, y, led

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    t, x, y, led = make_bat_trajectory()
    v = np.hypot(np.diff(x)/DT, np.diff(y)/DT)

    print(f"samples={len(t)} duration={t[-1]:.2f}s max|x|={abs(x).max():.3f} "
          f"max|y|={abs(y).max():.3f} peak speed={v.max():.3f} m/s")

    plt.figure()
    plt.plot(x[led==1], y[led==1], ',', ms=1)
    plt.plot(x[led==0], y[led==0], 'r--', lw=0.7)
    plt.axis('equal')
    plt.show()  