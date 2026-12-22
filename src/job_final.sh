rm -f wave; nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o wave wave.cu 2>&1 | grep -E 'error' | head -20
[ -x wave ] || { echo DONE-FAIL; exit 1; }
echo FINAL
nvidia-smi --query-gpu=name,memory.total,clocks.max.mem,clocks.max.sm,power.limit,driver_version --format=csv,noheader
S=16-8-4
./wave perf16 512x512x512 48 two4-32-4-4 b2-32-96-$S b3-32-96-$S b4-32-64-$S f3-32-96-32-4-4
./wave perf32 512x512x512 48 two4-32-4-4 b2-32-96-$S b3-32-96-$S b4-32-64-$S
./wave err 192 3600 | grep -E "two4|inc-|b2-16-48|b3|b4-16|f3"
