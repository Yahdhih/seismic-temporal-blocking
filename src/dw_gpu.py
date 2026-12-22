"""Deepwave (open-source PyTorch/CUDA propagator, 32 bits, order 8) on the same 3D grid. Billions of physical points per second."""
import sys, time, torch, deepwave
from deepwave import scalar
from deepwave.wavelets import ricker
print("deepwave", deepwave.__version__ if hasattr(deepwave, "__version__") else "", "torch", torch.__version__, flush=True); dev = torch.device("cuda")
def run(n, steps, w):
    v = 1500 + 600 * torch.linspace(0, 1, n, device=dev)[:, None, None].expand(n, n, n).contiguous(); dt = .4 * 10 / (2500 * 3**.5)
    amp = ricker(15, steps, dt, 1.2 / 15).reshape(1, 1, -1).to(dev); src = torch.tensor([[[n // 4, n // 2, n // 2]]], device=dev)
    kw = dict(source_amplitudes=amp, source_locations=src, accuracy=8, pml_width=w, max_vel=2500); a = []
    with torch.no_grad():
        for i in range(6):
            torch.cuda.synchronize(); t = time.perf_counter(); o = scalar(v, 10., dt, **kw); torch.cuda.synchronize(); a.append(time.perf_counter() - t); del o
    return a[1:]
for n, w in ((384, 0), (384, 20), (512, 0), (512, 20)):
    try:
        s, l = 40, 240; A, B = sorted(run(n, s, w)), sorted(run(n, l, w)); g = lambda t, k: n**3 * k / t * 1e-9      # difference of two lengths removes the set-up time
        print(f"deepwave,f32,pml{w},{n},{n**3*(l-s)/(B[2]-A[2])*1e-9:.3f},whole_call,{g(B[2],l):.3f},{g(B[-1],l):.3f},{g(B[0],l):.3f}", flush=True)
    except Exception as e: print("deepwave", n, w, type(e).__name__, str(e)[:300], flush=True)
