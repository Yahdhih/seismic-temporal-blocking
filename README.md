# Fewer trips to memory, fewer roundings

3D acoustic wave solver (order 8, CUDA) that computes in 32 bits, stores in 16 bits, and advances `T` time steps per trip to memory.

- **Accuracy**: rounding error divided by √T (measured 1.414, 1.734, 2.002 for T = 2, 3, 4).
- **Speed**: +27 % (16 bits) and +66 % (32 bits) on an NVIDIA L4; a *loss* on T4 and A100. The paper gives a ratio to measure first.
- **Against compensated sums** (the other known cure): same accuracy at T = 4, 2.8 times faster on the L4. Combined (`r4`): error 0.27 % instead of 2.5 % for the usual 16-bit form.
- **With an absorbing layer**: +11 % (16 bits) and +44 % (32 bits) on the L4.
- **Reference**: without absorbing layers, the unblocked 32-bit kernel is 1.2 times faster than [Deepwave](https://github.com/ar4/deepwave) 0.1.1.
- Paper: [`paper/paper.pdf`](paper/paper.pdf)

## Run
```bash
cd src
nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o wave wave.cu
./wave perf16 512x512x512 48 two4-32-4-4 b3-32-96-16-8-4   # speed, billions of points/s: median, min, max
./wave err 192 3600                                        # error against 64 bits
./wave ana 192 600                                         # error against the exact solution
./wave rtm 192 1200                                        # seismic image of one shot
nvcc -DLAYER -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o wavel wave.cu
SPONGE=20 ./wavel perf16 512x512x512 48 b2-32-96-16-8-4    # same, with an absorbing layer of 20 points
python dw_gpu.py                                           # Deepwave (pip install deepwave==0.1.1)
python figs.py                                             # figures and tables, from results/
```
Variants: `two4-X-Y-Z` one step per trip, thread block X·Y·Z. `bT-h-By-X-Y-Z` T steps, slabs of h planes, tiles of By rows, 32-bit cache. `fT-…` same with a 16-bit cache (control). `rT-…` like `bT` with compensated p. `c0`, `c1`, `c2`, `c3`: one step per trip, compensating nothing, p, d, both.

`bundle.py job_final.sh` writes one self-contained script to upload to a cloud GPU.

## Closest prior work
S. H. Bryngelson, [arXiv:2612.10012](https://arxiv.org/abs/2612.10012) (December 2026) rounds once per time tile for solvers streamed from flash. Here: a linear wave, the law in T, a control run, and the cache of a single GPU.
