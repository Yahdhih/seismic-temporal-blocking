rm -f wave wavel; nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o wave wave.cu 2>&1 | grep -E 'error' | head -20
nvcc -DLAYER -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o wavel wave.cu 2>&1 | grep -E 'error' | head -20
echo LAYER1
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
./wave err 192 480 | grep -E "f16.*(two4|b4|r4|c3)"
SPONGE=24 ./wavel err 192 480 | grep -E "f16.*(two4|b4|r4|c3)"
S=16-8-4
V16="two4-32-4-4 c1-32-4-4 c3-32-4-4 b2-32-96-$S b3-32-96-$S b4-32-64-$S r2-32-96-$S r3-32-96-$S r4-32-64-$S"; V32="two4-32-4-4 b3-32-96-$S b4-32-64-$S"
echo none; ./wave perf16 512x512x512 48 $V16; ./wave perf32 512x512x512 48 $V32
echo layer 20; export SPONGE=20; ./wavel perf16 512x512x512 48 $V16; ./wavel perf32 512x512x512 48 $V32
echo DONE
