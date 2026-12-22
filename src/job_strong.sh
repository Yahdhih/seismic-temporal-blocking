rm -f wave img*.txt; nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -DLAYER -o wave wave.cu 2>&1 | grep -E 'error' | head -20
[ -x wave ] || { echo DONE-FAIL; exit 1; }
echo STRONG2
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
./wave err 192 3600 | grep f16
echo sponge err; SPONGE=24 ./wave err 192 1200
S=16-8-4
for sp in 0 20; do export SPONGE=$sp; echo "sponge $sp"
./wave perf16 512x512x512 48 two4-32-4-4 c1-32-4-4 c3-32-4-4 b2-32-96-$S b3-32-96-$S b4-32-64-$S r2-32-96-$S r3-32-96-$S r4-32-64-$S
./wave perf32 512x512x512 48 two4-32-4-4 b3-32-96-$S b4-32-64-$S; done
echo DONE
