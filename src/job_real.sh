rm -f wave img*.txt; nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -DLAYER -o wave wave.cu 2>&1 | grep -E 'error' | head -20
[ -x wave ] || { echo DONE-FAIL; exit 1; }
echo REAL1
SPONGE=24 ./wave err 192 480 | grep -E "f16.*(two4|b4|r4|c3)"
S=16-8-4
for sp in 0 20; do echo "sponge $sp"
SPONGE=$sp ./wave perf16 512x512x512 48 two4-32-4-4 c3-32-4-4 b2-32-96-$S b3-32-96-$S r2-32-96-$S r3-32-96-$S r4-32-64-$S
SPONGE=$sp ./wave perf32 512x512x512 48 two4-32-4-4 b4-32-64-$S; done
pip install -q deepwave==0.1.1 2>&1 | tail -2
python3 dw_gpu.py
./wave ana 192 600
SPONGE=24 ./wave rtm 192 1200
python3 - <<'P'
import base64, numpy as np
L = {l.split(" ",1)[0]: np.array(l.split()[1:], float) for l in open("img.txt")}
r = L["f64"]; m = np.percentile(abs(r), 99.5); print("scale", m)
for k in ("f64", "f16two4-16-8-4", "f16b4-32-0-16-8-4", "f16r4-32-0-16-8-4"):
    a = L[k] if k == "f64" else (L[k]-r)*50
    print("IMG", k, base64.b64encode(np.clip(np.rint(a/m*127), -127, 127).astype(np.int8).tobytes()).decode())
P
echo DONE
