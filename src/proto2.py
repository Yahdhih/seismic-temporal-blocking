"""Which stored number limits the accuracy? 2D, inc form. K = format of k = v^2dt^2/h^2 ; S = format of p and d ; T = steps per store."""
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
C = [-205/72, 8/5, -1/5, 8/315, -1/560]; N, NT = 256, 4000
def run(a):
    K, S, T = a; F = np.float64 if S == "f64" else np.float32
    h, vmax, f0 = 10., 2500., 15.; dt = .4*h/(vmax*2**.5); z, x = np.mgrid[:N, :N]
    v = 1500 + 600*z/N + 100*np.sin(x/17.)*np.cos(z/23.); v[N//2:] += 300; k = v*v*dt*dt/h/h
    if K == "f16": k = (k*16).astype(np.float16).astype(F)/16
    elif K == "u16": lo, hi = k.min(), k.max(); k = (np.rint((k-lo)/(hi-lo)*65535)/65535*(hi-lo)+lo)
    k = k.astype(F); c = [F(q) for q in C]; p = np.zeros((N+8, N+8), F); d = np.zeros((N, N), F); I = np.s_[4:-4, 4:-4]; out = []; pm = dm = 0
    def r(x, M):   # M : full scale
        if S == "f16": s = F(1024/M); return ((x*s).astype(np.float16)/s).astype(F)
        if S == "i16": s = F(32767/M); return (np.clip(np.rint(x*s), -32767, 32767)/s).astype(F)
        return x
    for n in range(NT):
        L = 2*c[0]*p[I]
        for q in range(1, 5): L += c[q]*(p[4-q:N+4-q, 4:-4] + p[4+q:N+4+q, 4:-4] + p[4:-4, 4-q:N+4-q] + p[4:-4, 4+q:N+4+q])
        d = d + k*L; w = (np.pi*f0*(n*dt - 1.2/f0))**2; d[N//4, N//2] += F(.1*(1-2*w)*np.exp(-w)); pn = p[I] + d
        pm = max(pm, float(abs(pn).max())); dm = max(dm, float(abs(d).max()))
        if (n+1) % T == 0: pn = r(pn, 1.0); d = r(d, .15)
        p[I] = pn
        if (n+1) % 800 == 0: out.append(pn.astype(float).copy())
    return a, out, pm, dm
if __name__ == "__main__":
    J = [("f64","f64",1)] + [(K,"f32",1) for K in ("f16","u16")] + [("f64",S,T) for S in ("f16","i16") for T in (1,2,4)] + [("u16","i16",2), ("f16","f16",2)]
    with ProcessPoolExecutor(6) as E: Z = list(E.map(run, J))
    ref = Z[0][1]; print("max p, d", Z[0][2:]); res = {}
    for a, o, *_ in Z[1:]: res["-".join(map(str, a))] = e = [float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x, y in zip(o, ref)]; print("%-12s"%"-".join(map(str, a)), " ".join("%.1e"%x for x in e))
    json.dump(res, open("../results/proto2.json", "w"))
