"""Feasibility: 2D order-8 acoustic wave, 32-bit arithmetic, 16-bit storage, stored every T steps. Error against 64 bits.
two = store p(t), p(t-dt); inc = store p and d = p(t)-p(t-dt); cmp = inc + 16-bit residual of p (three fields)."""
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
C = [-205/72, 8/5, -1/5, 8/315, -1/560]; N, NT, R = 256, 4000, 4
def run(a):
    form, S, T = a; F = np.float64 if S == "f64" else np.float32; H = {"f64": np.float64, "f32": np.float32, "f16": np.float16}[S]
    h, vmax, f0 = 10., 2500., 15.; dt = .4*h/(vmax*2**.5); v = np.full((N, N), 1500.); v[N//2:] = 2500.; k = (v*v*dt*dt/h/h).astype(F); c = [F(x) for x in C]
    p = np.zeros((N+8, N+8), F); d = np.zeros((N, N), F); I = np.s_[4:-4, 4:-4]; ps = F(2.**8); ds = F(2.**11); out = []
    r = lambda x, s: ((x*s).astype(H)/s).astype(F)
    for n in range(NT):
        L = 2*c[0]*p[I]
        for q in range(1, 5): L += c[q]*(p[4-q:N+4-q, 4:-4] + p[4+q:N+4+q, 4:-4] + p[4:-4, 4-q:N+4-q] + p[4:-4, 4+q:N+4+q])
        d = d + k*L; w = (np.pi*f0*(n*dt - 1.2/f0))**2; d[N//4, N//2] += F(.1*(1-2*w)*np.exp(-w)); pn = p[I] + d
        if (n+1) % T == 0:
            if form == "two": old = r(pn-d, ps); pn = r(pn, ps); d = pn-old
            elif form == "inc": pn = r(pn, ps); d = r(d, ds)
            else: hi = r(pn, ps); pn = hi + r(pn-hi, F(2.**19)); d = r(d, ds)
        p[I] = pn
        if (n+1) % 500 == 0: out.append(pn.astype(float).copy())
    return a, out
if __name__ == "__main__":
    J = [("inc","f64",1), ("two","f32",1), ("inc","f32",1)] + [(f,"f16",T) for f in ("two","inc","cmp") for T in (1,2,4)]
    with ProcessPoolExecutor(6) as E: Z = dict(E.map(run, J))
    ref = Z[J[0]]; print("peak", [round(float(abs(x).max()), 3) for x in ref]); res = {}
    for j in J[1:]: res["-".join(map(str, j))] = e = [float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x, y in zip(Z[j], ref)]; print("%-10s"%"-".join(map(str, j)), " ".join("%.1e"%x for x in e))
    json.dump(res, open("../results/proto.json", "w"))
