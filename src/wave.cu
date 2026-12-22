// wave.cu : 3D acoustic wave, order 8 in space, 32-bit arithmetic, 32- or 16-bit storage, 1 or 2 time steps per memory sweep.
// two : store p(t), p(t-dt)          inc : store p(t) and d = p(t)-p(t-dt)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define R 4
#define P 16                                                 // padding, k = 0 there: fields stay 0 (Dirichlet)
#define CK(c) do { cudaError_t e = (c); if (e) { printf("CUDA %d %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
struct G { int nx, ny, nz, NX, NY; size_t src; float s0, s1, ps, ds, ips, ids, k0, k1; int rz, t; const float* rec; int W; float eta; };  // s0,s1 : source at the two sub-steps
template <class F> __device__ __forceinline__ F C(int r) { return r == 0 ? F(-205./72) : r == 1 ? F(8./5) : r == 2 ? F(-1./5) : r == 3 ? F(8./315) : F(-1./560); }
__device__ __forceinline__ float ld(const float* a, size_t i) { return a[i]; }
__device__ __forceinline__ float ld(const __half* a, size_t i) { return __half2float(a[i]); }
__device__ __forceinline__ double ld(const double* a, size_t i) { return a[i]; }
__device__ __forceinline__ void st(float* a, size_t i, float v) { a[i] = v; }
__device__ __forceinline__ void st(__half* a, size_t i, float v) { a[i] = __float2half(v); }
__device__ __forceinline__ void st(double* a, size_t i, double v) { a[i] = v; }

__device__ __forceinline__ float rnd(float x) { return __half2float(__float2half(x)); }
typedef unsigned short U16;
// compile with -DLAYER for the absorbing layer; left out by default, since even an unused test slows the blocked kernels
#ifdef LAYER
#define ON(g) (g.W > 0)
#else
#define ON(g) false
#endif
// absorbing layer of W points on every face but the top (free surface) : p_tt + sigma p_t = v^2 Lap p, e = sigma dt/2, computed on the fly
__device__ __forceinline__ float side(int u, int n, int W) { int s = max(W-u, u-(n-1-W)); return s > 0 ? (float)(s*s) : 0.f; }
__device__ __forceinline__ float eyz(const G& g, int y, int z) { return side(y, g.ny, g.W) + side(max(z, g.W), g.nz, g.W); }

__device__ __forceinline__ float lk(const float* a, size_t i, const G&) { return a[i]; }
__device__ __forceinline__ float lk(const __half* a, size_t i, const G&) { return __half2float(a[i])*(1/16.f); }
__device__ __forceinline__ double lk(const double* a, size_t i, const G&) { return a[i]; }
__device__ __forceinline__ float lk(const U16* a, size_t i, const G& g) { unsigned u = a[i]; return u ? fmaf((float)u, g.k1, g.k0) : 0.f; }

// one thread per point, all reads from global memory. F = arithmetic, S = storage
template <class F, class S, class K, bool INC> __global__ void naive(G g, const S* __restrict__ p, S* __restrict__ d, const K* __restrict__ k, S* __restrict__ q) {
  int x = blockIdx.x*blockDim.x + threadIdx.x, y = blockIdx.y*blockDim.y + threadIdx.y, z = blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= g.ny || z >= g.nz) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, i = (z+P)*sz + (y+P)*sy + x+P;
  F c = ld(p, i), L = 3*C<F>(0)*c;
#pragma unroll
  for (int r = 1; r <= R; r++) L += C<F>(r)*(ld(p,i-r)+ld(p,i+r)+ld(p,i-r*sy)+ld(p,i+r*sy)+ld(p,i-r*sz)+ld(p,i+r*sz));
  L = L*lk(k, i, g); if (i == g.src) L += F(g.s0)*F(g.ps); if (g.rec && z == g.rz) L += F(g.rec[((size_t)g.t*g.ny + y)*g.nx + x])*F(g.ps);      // L is in units of stored p
  if (ON(g) && INC) { F h = F(g.eta)*F(eyz(g, y, z) + side(x, g.nx, g.W)); F e = (ld(d, i)*F(g.ids*g.ps)*(1-h) + L)/(1+h); st(d, i, e*F(g.ds*g.ips)); st(q, i, c + e); return; }
  if (INC) { F e = ld(d, i)*F(g.ids*g.ps) + L; st(d, i, e*F(g.ds*g.ips)); st(q, i, c + e); }
  else st(d, i, 2*c - ld(d, i) + L);                         // d holds p(t-dt), overwritten by p(t+dt)
}
// 2.5D: current plane in shared memory, z column in registers
template <class S, class K, bool INC, int BX, int BY> __global__ void __launch_bounds__(BX*BY) tile1(G g, int zc, const S* __restrict__ p, S* __restrict__ d, const K* __restrict__ k, S* __restrict__ q) {
  __shared__ float A[BY+2*R][BX+2*R];
  int tx = threadIdx.x, ty = threadIdx.y, x = blockIdx.x*BX + tx, y = blockIdx.y*BY + ty, z0 = blockIdx.z*zc, z1 = min(z0+zc, g.nz);
  bool in = x < g.nx && y < g.ny; size_t sy = g.NX, sz = (size_t)g.NX*g.NY, i = (z0+P)*sz + (y+P)*sy + x+P; float w[2*R+1]; float ai = g.ids*g.ps, ao = g.ds*g.ips;
#pragma unroll
  for (int r = 0; r < 2*R; r++) w[r+1] = ld(p, i + (r-R)*(long long)sz);
  for (int z = z0; z < z1; z++, i += sz) {
#pragma unroll
    for (int r = 0; r < 2*R; r++) w[r] = w[r+1];
    w[2*R] = ld(p, i + R*sz);
    __syncthreads(); A[ty+R][tx+R] = w[R];
    if (tx < R) { A[ty+R][tx] = ld(p, i-R); A[ty+R][tx+R+BX] = ld(p, i+BX); }
    if (ty < R) { A[ty][tx+R] = ld(p, i-R*sy); A[ty+R+BY][tx+R] = ld(p, i+BY*sy); }
    __syncthreads();
    float c = w[R], L = 3*C<float>(0)*c;
#pragma unroll
    for (int r = 1; r <= R; r++) L += C<float>(r)*(A[ty+R][tx+R-r]+A[ty+R][tx+R+r]+A[ty+R-r][tx+R]+A[ty+R+r][tx+R]+w[R-r]+w[R+r]);
    L *= lk(k, i, g); if (i == g.src) L += g.s0*g.ps;
    if (in) { if (INC) { float e = ld(d, i)*ai + L; st(d, i, e*ao); st(q, i, c + e); } else st(d, i, 2*c - ld(d, i) + L); }
  }
}
// two steps per sweep: TX x TY threads compute t+1 on the overlapped tile, the inner (TX-8) x (TY-8) compute and store t+2
template <class S, class K, int TX, int TY> __global__ void __launch_bounds__(TX*TY) tile2(G g, int zc, const S* __restrict__ p, const S* __restrict__ d, const K* __restrict__ k, S* __restrict__ q, S* __restrict__ e) {
  __shared__ float A[TY+2*R][TX+2*R], B[TY][TX];
  const int BX = TX-2*R, BY = TY-2*R; int tx = threadIdx.x, ty = threadIdx.y, x = blockIdx.x*BX + tx - R, y = blockIdx.y*BY + ty - R, z0 = blockIdx.z*zc, z1 = min(z0+zc, g.nz);
  bool in = tx >= R && tx < TX-R && ty >= R && ty < TY-R && x < g.nx && y < g.ny;
  long long sy = g.NX, sz = (long long)g.NX*g.NY, i = (z0-R+P)*sz + (y+P)*sy + x+P; float w[2*R+1], v[2*R+1], dq[R+1], kq[R+1]; float ai = g.ids*g.ps, ao = g.ds*g.ips;
#pragma unroll
  for (int r = 0; r < 2*R; r++) { long long o = (r-R)*sz; w[r+1] = i + o >= 0 ? ld(p, i+o) : 0.f; }
#pragma unroll
  for (int r = 0; r <= 2*R; r++) v[r] = 0;
#pragma unroll
  for (int r = 0; r <= R; r++) dq[r] = kq[r] = 0;
  for (int z = z0-R; z < z1+R; z++, i += sz) {                // z : plane of step 1 ; z-R : plane of step 2
#pragma unroll
    for (int r = 0; r < 2*R; r++) { w[r] = w[r+1]; v[r] = v[r+1]; }
#pragma unroll
    for (int r = 0; r < R; r++) { dq[r] = dq[r+1]; kq[r] = kq[r+1]; }
    w[2*R] = z+R < g.nz ? ld(p, i + R*sz) : 0.f;
    __syncthreads(); A[ty+R][tx+R] = w[R];
    if (tx < R) { A[ty+R][tx] = ld(p, i-R); A[ty+R][tx+R+TX] = ld(p, i+TX); }
    if (ty < R) { A[ty][tx+R] = ld(p, i-R*sy); A[ty+R+TY][tx+R] = ld(p, i+TY*sy); }
    B[ty][tx] = v[R];                                        // p(t+1) at plane z-R-1+1 : set after the shift
    __syncthreads();
    float L = 3*C<float>(0)*w[R];
#pragma unroll
    for (int r = 1; r <= R; r++) L += C<float>(r)*(A[ty+R][tx+R-r]+A[ty+R][tx+R+r]+A[ty+R-r][tx+R]+A[ty+R+r][tx+R]+w[R-r]+w[R+r]);
    kq[R] = lk(k, i, g); dq[R] = ld(d, i)*ai + kq[R]*L; if (i == (long long)g.src) dq[R] += g.s0*g.ps;
    v[2*R] = w[R] + dq[R];
    int zz = z - R; if (zz >= z0 && in) {
      L = 3*C<float>(0)*v[R];
#pragma unroll
      for (int r = 1; r <= R; r++) L += C<float>(r)*(B[ty][tx-r]+B[ty][tx+r]+B[ty-r][tx]+B[ty+r][tx]+v[R-r]+v[R+r]);
      long long j = i - R*sz; float f = dq[0] + kq[0]*L; if (j == (long long)g.src) f += g.s1*g.ps;
      st(e, j, f*ao); st(q, j, v[R] + f);
    }
  }
}
// cache wavefront: slab [za, za+h) of time level t. Intermediate levels live in ring buffers of 32-bit planes that stay in the L2 cache;
// only the first read and the last write touch DRAM, in place and in format S. mi, mo : plane masks (-1 = full array)
__device__ __forceinline__ size_t ri(int r, int m, int b) { if (m < 0) return r; r -= b; return r >= m ? r - m : r; }
template <class SI, class SO, class K> __global__ void wave(G g, int za, int h, float src, const SI* __restrict__ p, const SI* __restrict__ d, int mi, const K* __restrict__ k, SO* __restrict__ q, SO* __restrict__ e, int mo, float pi, float di, float po, float dn, int bi, int bo) {
  int x = blockIdx.x*blockDim.x + threadIdx.x, y = blockIdx.y*blockDim.y + threadIdx.y, z = za + blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= g.ny || z >= za + h) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, xy = (y+P)*sy + x+P, i = ri(z+P, mi, bi)*sz + xy;
  float c = ld(p, i), L = 3*C<float>(0)*c;
#pragma unroll
  for (int r = 1; r <= R; r++) L += C<float>(r)*(ld(p,i-r)+ld(p,i+r)+ld(p,i-r*sy)+ld(p,i+r*sy)+ld(p,ri(z+P-r, mi, bi)*sz+xy)+ld(p,ri(z+P+r, mi, bi)*sz+xy));
  size_t f = (z+P)*sz + xy; float dd = ld(d, i)*di + (L*pi)*lk(k, f, g); if (f == g.src) dd += src;
  if (mo == -1 && (z < 0 || z >= g.nz)) return;
  size_t o = ri(z+P, mo, bo)*sz + xy; st(e, o, dd*dn); st(q, o, (c*pi + dd)*po);
}
// vector loads: one thread updates 4 points along x, so 19 loads of 4 values replace 4 x 25 loads of one value
struct F4 { float v[4]; };
__device__ __forceinline__ F4 l4(const float* a, size_t i) { float4 f = *(const float4*)(a+i); return {f.x, f.y, f.z, f.w}; }
__device__ __forceinline__ F4 l4(const __half* a, size_t i) { uint2 u = *(const uint2*)(a+i); float2 f = __half22float2(*(__half2*)&u.x), h = __half22float2(*(__half2*)&u.y); return {f.x, f.y, h.x, h.y}; }
__device__ __forceinline__ F4 k4(const float* a, size_t i, const G&) { return l4(a, i); }
__device__ __forceinline__ F4 k4(const __half* a, size_t i, const G&) { F4 f = l4(a, i); for (float& x : f.v) x *= 1/16.f; return f; }
__device__ __forceinline__ F4 k4(const U16* a, size_t i, const G& g) { ushort4 u = *(const ushort4*)(a+i); auto c = [&](unsigned w) { return w ? fmaf((float)w, g.k1, g.k0) : 0.f; }; return {c(u.x), c(u.y), c(u.z), c(u.w)}; }
__device__ __forceinline__ void s4(float* a, size_t i, F4 f) { *(float4*)(a+i) = make_float4(f.v[0], f.v[1], f.v[2], f.v[3]); }
__device__ __forceinline__ void s4(__half* a, size_t i, F4 f) { __half2 l = __floats2half2_rn(f.v[0], f.v[1]), h = __floats2half2_rn(f.v[2], f.v[3]); uint2 u = make_uint2(*(unsigned*)&l, *(unsigned*)&h); *(uint2*)(a+i) = u; }
template <class S> __device__ __forceinline__ F4 lap4(const S* p, size_t i, size_t sy, const size_t* up, const size_t* dn, F4& c) {
  F4 a = l4(p, i-4), b = l4(p, i+4), L; c = l4(p, i); float w[12] = {a.v[0],a.v[1],a.v[2],a.v[3],c.v[0],c.v[1],c.v[2],c.v[3],b.v[0],b.v[1],b.v[2],b.v[3]};
#pragma unroll
  for (int j = 0; j < 4; j++) { L.v[j] = 3*C<float>(0)*c.v[j];
#pragma unroll
    for (int r = 1; r <= R; r++) L.v[j] += C<float>(r)*(w[4+j-r] + w[4+j+r]); }
#pragma unroll
  for (int r = 1; r <= R; r++) { F4 s = l4(p, i-r*sy), n = l4(p, i+r*sy), t = l4(p, up[r]), u = l4(p, dn[r]);
#pragma unroll
    for (int j = 0; j < 4; j++) L.v[j] += C<float>(r)*((s.v[j]+n.v[j]) + (t.v[j]+u.v[j])); }
  return L;
}
template <class S, class K> __global__ void two4(G g, const S* __restrict__ p, S* __restrict__ d, const K* __restrict__ k) {
  int x = 4*(blockIdx.x*blockDim.x + threadIdx.x), y = blockIdx.y*blockDim.y + threadIdx.y, z = blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= g.ny || z >= g.nz) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, i = (z+P)*sz + (y+P)*sy + x+P, up[R+1], dn[R+1];
#pragma unroll
  for (int r = 1; r <= R; r++) { up[r] = i+r*sz; dn[r] = i-r*sz; }
  F4 c, L = lap4(p, i, sy, up, dn, c), kk = k4(k, i, g), o = l4(d, i); float hh = ON(g) ? eyz(g, y, z) : 0.f; bool ed = ON(g) && (hh > 0 || x < g.W || x+4 > g.nx-1-g.W);
#pragma unroll
  for (int j = 0; j < 4; j++) { float l = L.v[j]*kk.v[j]; if (i+j == g.src) l += g.s0*g.ps; if (g.rec && z == g.rz) l += g.rec[((size_t)g.t*g.ny + y)*g.nx + x+j]*g.ps; 
    if (ed) { float h = g.eta*(hh + side(x+j, g.nx, g.W)); o.v[j] = c.v[j] + ((c.v[j]-o.v[j])*(1-h) + l)/(1+h); } else o.v[j] = 2*c.v[j] - o.v[j] + l; }
  s4(d, i, o);
}
// compensated increment form, one step per trip: what each 16-bit store loses is kept in a second 16-bit number and added back at the next step.
// CP, CD : compensate p, d. Residuals are at most half a unit in the last place, scaled by 2048 to stay in the normal range
template <class S, class K, bool CP, bool CD> __global__ void comp4(G g, const S* __restrict__ p, S* __restrict__ d, const K* __restrict__ k, S* __restrict__ q, S* __restrict__ rp, S* __restrict__ rd) {
  int x = 4*(blockIdx.x*blockDim.x + threadIdx.x), y = blockIdx.y*blockDim.y + threadIdx.y, z = blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= g.ny || z >= g.nz) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, i = (z+P)*sz + (y+P)*sy + x+P, up[R+1], dn[R+1]; const float U = 2048.f;
#pragma unroll
  for (int r = 1; r <= R; r++) { up[r] = i+r*sz; dn[r] = i-r*sz; }
  F4 c, L = lap4(p, i, sy, up, dn, c), kk = k4(k, i, g), w = l4(d, i), a, b; if (CP) a = l4(rp, i); if (CD) b = l4(rd, i); bool ed; float hh = ON(g) ? eyz(g, y, z) : 0.f; ed = ON(g) && (hh > 0 || x < g.W || x+4 > g.nx-1-g.W); float ai = g.ids*g.ps, ao = g.ds*g.ips;
#pragma unroll
  for (int j = 0; j < 4; j++) { float D = w.v[j], C = c.v[j]; if (CD) D += b.v[j]/U; if (CP) C += a.v[j]/U;
    float h = ed ? g.eta*(hh + side(x+j, g.nx, g.W)) : 0.f, dd = D*ai*(1-h) + L.v[j]*kk.v[j]; if (i+j == g.src) dd += g.s0*g.ps; if (g.rec && z == g.rz) dd += g.rec[((size_t)g.t*g.ny + y)*g.nx + x+j]*g.ps; if (ed) dd /= 1+h;
    C += dd; D = dd*ao; if (CP) a.v[j] = (C - rnd(C))*U; if (CD) b.v[j] = (D - rnd(D))*U; c.v[j] = C; w.v[j] = D; }
  s4(q, i, c); s4(d, i, w); if (CP) s4(rp, i, a); if (CD) s4(rd, i, b);
}
template <class SI, class SO, class K> __global__ void wave4(G g, int za, int h, float src, const SI* __restrict__ p, const SI* __restrict__ d, int mi, const K* __restrict__ k, SO* __restrict__ q, SO* __restrict__ e, int mo, float pi, float di, float po, float dn_, int bi, int bo) {
  int x = 4*(blockIdx.x*blockDim.x + threadIdx.x), y = blockIdx.y*blockDim.y + threadIdx.y, z = za + blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= g.ny || z >= za + h) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, xy = (y+P)*sy + x+P, i = ri(z+P, mi, bi)*sz + xy, f = (z+P)*sz + xy, o = ri(z+P, mo, bo)*sz + xy, up[R+1], dn[R+1];
#pragma unroll
  for (int r = 1; r <= R; r++) { up[r] = ri(z+P+r, mi, bi)*sz+xy; dn[r] = ri(z+P-r, mi, bi)*sz+xy; }
  F4 c, L = lap4(p, i, sy, up, dn, c), kk = k4(k, f, g), D = l4(d, i), a, b;
#pragma unroll
  for (int j = 0; j < 4; j++) { float dd = D.v[j]*di + (L.v[j]*pi)*kk.v[j]; if (f+j == g.src) dd += src; a.v[j] = (c.v[j]*pi + dd)*po; b.v[j] = dd*dn_; }
  s4(q, o, a); s4(e, o, b);
}
// skewed cache tiles. Level l of tile j updates rows [y0-4l, y0+By-4l) of slab [za, za+h). In cache only p is kept, in 32 bits:
// p(l+1) = 2 p(l) - p(l-1) + k Lap p(l). The increment d exists only in DRAM, where rounding happens.
// The 8 rows left of the tile come from the strip saved by the previous tile (copied into the ring), the last 8 rows are saved for the next one.
template <class S, class K, bool FIRST, bool LAST, bool CR> __global__ void blk(G g, int za, int h, int ys, int ya, int ye, float src, S* __restrict__ pf, S* __restrict__ df, const K* __restrict__ k,
    const float* __restrict__ in, const float* __restrict__ pr, float* __restrict__ out, const float* __restrict__ sl, float* __restrict__ sr, int M, int bi, int bo, int re, S* __restrict__ rr) {
  int x = 4*(blockIdx.x*blockDim.x + threadIdx.x), y = ys + blockIdx.y*blockDim.y + threadIdx.y, z = za + blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= ye || z >= za + h) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, xy = (y+P)*sy + x+P, f = (z+P)*sz + xy, o = ri(z+P, M, bo)*sz + xy;
  if (!LAST && y < ya) { s4(out, o, l4(sl, ((size_t)(z+P)*8 + y-(ya-8))*sy + x+P)); return; }
  size_t up[R+1], dn[R+1]; F4 c, L, v, w, kk = k4(k, f, g); float hh = ON(g) ? eyz(g, y, z) : 0.f; bool ed = ON(g) && (hh > 0 || x < g.W || x+4 > g.nx-1-g.W);
  if (FIRST) {
#pragma unroll
    for (int r = 1; r <= R; r++) { up[r] = f+r*sz; dn[r] = f-r*sz; }
    L = lap4(pf, f, sy, up, dn, c); w = l4(df, f);
  } else {
#pragma unroll
    for (int r = 1; r <= R; r++) { up[r] = ri(z+P+r, M, bi)*sz+xy; dn[r] = ri(z+P-r, M, bi)*sz+xy; }
    L = lap4(in, ri(z+P, M, bi)*sz+xy, sy, up, dn, c); w = pr ? l4(pr, o) : l4(pf, f);
  }
  F4 u; bool cr = CR && (FIRST || !pr); if (cr) u = l4(rr, f);          // CR : the rounding of p at the last trip, kept in 16 bits, is added back
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float q; if (cr) { if (FIRST) c.v[j] += u.v[j]/2048.f; else w.v[j] += u.v[j]/2048.f; } if (FIRST) { q = c.v[j]*g.ips; w.v[j] *= g.ids; L.v[j] *= g.ips; } else { q = c.v[j]; w.v[j] = q - w.v[j]*(pr ? 1.f : g.ips); }
    float h = ed ? g.eta*(hh + side(x+j, g.nx, g.W)) : 0.f, dd = w.v[j]*(1-h) + L.v[j]*kk.v[j]; if (f+j == g.src) dd += src; if (g.rec && z == g.rz) dd += g.rec[((size_t)g.t*g.ny + y)*g.nx + x+j]; if (ed) dd /= 1+h; v.v[j] = q + dd; w.v[j] = dd; }
  if (LAST) { if (z < 0 || z >= g.nz) return;
#pragma unroll
    for (int j = 0; j < 4; j++) { v.v[j] *= g.ps; w.v[j] *= g.ds; if (CR) u.v[j] = (v.v[j] - rnd(v.v[j]))*2048.f; } if (CR) s4(rr, f, u); s4(pf, f, v); s4(df, f, w); }
  else { s4(out, o, v); if (y >= re-8) s4(sr, ((size_t)(z+P)*8 + y-(re-8))*sy + x+P, v); }
}
// fast mode: the cache rings hold (p, d) in 16 bits as well. Same rounding count as one step per sweep, about half the cache traffic
template <class S, class K, bool FIRST, bool LAST> __global__ void fblk(G g, int za, int h, int ys, int ya, int ye, float src, S* __restrict__ pf, S* __restrict__ df, const K* __restrict__ k,
    const S* __restrict__ in, const S* __restrict__ di, S* __restrict__ out, S* __restrict__ dq, const S* __restrict__ sl, S* __restrict__ sr, int M, int bi, int bo, int re) {
  int x = 4*(blockIdx.x*blockDim.x + threadIdx.x), y = ys + blockIdx.y*blockDim.y + threadIdx.y, z = za + blockIdx.z*blockDim.z + threadIdx.z;
  if (x >= g.nx || y >= ye || z >= za + h) return;
  size_t sy = g.NX, sz = (size_t)g.NX*g.NY, xy = (y+P)*sy + x+P, f = (z+P)*sz + xy, o = ri(z+P, M, bo)*sz + xy;
  if (!LAST && y < ya) { size_t q = ((size_t)(z+P)*16 + y-(ya-8))*sy + x+P; s4(out, o, l4(sl, q)); s4(dq, o, l4(sl, q + 8*sy)); return; }
  size_t up[R+1], dn[R+1], i = FIRST ? f : ri(z+P, M, bi)*sz + xy; const S* a = FIRST ? pf : in;
#pragma unroll
  for (int r = 1; r <= R; r++) { up[r] = FIRST ? f+r*sz : ri(z+P+r, M, bi)*sz+xy; dn[r] = FIRST ? f-r*sz : ri(z+P-r, M, bi)*sz+xy; }
  F4 c, L = lap4(a, i, sy, up, dn, c), kk = k4(k, f, g), w = l4(FIRST ? df : di, i); float hh = ON(g) ? eyz(g, y, z) : 0.f; bool ed = ON(g) && (hh > 0 || x < g.W || x+4 > g.nx-1-g.W); float ai = g.ids*g.ps, ao = g.ds*g.ips;
#pragma unroll
  for (int j = 0; j < 4; j++) { float h = ed ? g.eta*(hh + side(x+j, g.nx, g.W)) : 0.f, dd = w.v[j]*ai*(1-h) + L.v[j]*kk.v[j]; if (f+j == g.src) dd += src*g.ps; if (g.rec && z == g.rz) dd += g.rec[((size_t)g.t*g.ny + y)*g.nx + x+j]*g.ps; if (ed) dd /= 1+h; c.v[j] += dd; w.v[j] = dd*ao; }
  if (LAST) { if (z >= 0 && z < g.nz) { s4(pf, f, c); s4(df, f, w); } }
  else { s4(out, o, c); s4(dq, o, w); if (y >= re-8) { size_t q = ((size_t)(z+P)*16 + y-(re-8))*sy + x+P; s4(sr, q, c); s4(sr, q + 8*sy, w); } }
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float rick(int n, float dt) { float f0 = 15, a = M_PI*f0*(n*dt - 1.2f/f0); a *= a; return .1f*(1-2*a)*expf(-a); }
template <class S, class K> struct Sim {
  G g; float dt; size_t n; S *p, *q, *d, *e, *rr = 0; K *k; int zc; float *rp[4] = {}, *rd[4] = {}; int M = 0;
  float *ring[4] = {}, *str[2][4] = {}; int M2 = 0;
  S *hp[4] = {}, *hd[4] = {}, *hs[2][4] = {}; int M3 = 0;
  void tiles(int T, int h, int By, int t, dim3 b, bool fast, bool cr = false) {
    if (cr && !rr) { CK(cudaMalloc(&rr, n*sizeof(S))); CK(cudaMemset(rr, 0, n*sizeof(S))); }
    int M = h+2*R; size_t pl = (size_t)g.NX*g.NY, sp = (size_t)g.NX*8*(g.nz+2*P); if (!By) By = g.ny;
    if (fast && M3 != M) { M3 = M; for (int l = 0; l < 4; l++) { for (S** a : {&hp[l], &hd[l]}) { cudaFree(*a); CK(cudaMalloc(a, pl*M*sizeof(S))); CK(cudaMemset(*a, 0, pl*M*sizeof(S))); } for (int c = 0; c < 2; c++) if (!hs[c][l]) { CK(cudaMalloc(&hs[c][l], 2*sp*sizeof(S))); CK(cudaMemset(hs[c][l], 0, 2*sp*sizeof(S))); } } }
    if (!fast && M2 != M) { M2 = M; for (int l = 0; l < 4; l++) { cudaFree(ring[l]); CK(cudaMalloc(&ring[l], pl*M*4)); CK(cudaMemset(ring[l], 0, pl*M*4)); for (int c = 0; c < 2; c++) if (!str[c][l]) { CK(cudaMalloc(&str[c][l], sp*4)); CK(cudaMemset(str[c][l], 0, sp*4)); } } }
    for (int j = 0; j*By - R*(T-1) < g.ny; j++) for (int zs = -R*(T-1); zs < g.nz + 2*R*(T-1); zs += h) for (int l = 0; l < T; l++) {
      int lim = R*(T-1-l), a = std::max(zs - R*l, -lim), z1 = std::min(zs - R*l + h, g.nz + lim); if (z1 <= a) continue;
      int ya = std::max(0, j*By - R*l), re = (j+1)*By - R*l, ye = std::min(g.ny, re), ys = j && l < T-1 ? std::max(0, j*By - R*l - 8) : ya; if (ye <= ys) continue;
      ya = j*By - R*l; int bi = (a+P-R)/M*M, bo = (a+P)/M*M; float s = amp*rick(t+l, dt); g.t = t+l; float *in = l ? ring[l-1] : 0, *pr = l > 1 ? ring[l-2] : 0, *sl = str[j&1][l], *sr = str[1-(j&1)][l];
      // a strip row index counts from the right edge re-8; if the domain ends first, the next tile only needs rows below ny
      dim3 gr((g.nx+4*b.x-1)/(4*b.x), (ye-ys+b.y-1)/b.y, (z1-a+b.z-1)/b.z); int last = l == T-1;
      #define B1(F, LA, C) blk<S, K, F, LA, C><<<gr, b>>>(g, a, z1-a, ys, j ? ya : -1000, ye, s, p, d, k, in, pr, ring[l], sl, sr, M, bi, bo, re, rr)
      #define B(F, LA) do { if constexpr (sizeof(S) == 2) { if (cr) B1(F, LA, true); else B1(F, LA, false); } else B1(F, LA, false); } while (0)
      #define FB(F, LA) fblk<S, K, F, LA><<<gr, b>>>(g, a, z1-a, ys, j ? ya : -1000, ye, s, p, d, k, l ? hp[l-1] : 0, l ? hd[l-1] : 0, hp[l], hd[l], hs[j&1][l], hs[1-(j&1)][l], M, bi, bo, re)
      if (fast) { if (l == 0) FB(true, false); else if (last) FB(false, true); else FB(false, false); }
      else if (l == 0) { B(true, false); } else if (last) { B(false, true); } else { B(false, false); } }
  }
  void sweep(int T, int h, int t, dim3 b, bool vec) {                   // T steps, slabs of h planes
    int m = h+2*R; size_t pl = (size_t)g.NX*g.NY;
    if (M != m) { M = m; for (int l = 0; l < 4; l++) { if (rp[l]) { cudaFree(rp[l]); cudaFree(rd[l]); } CK(cudaMalloc(&rp[l], pl*m*4)); CK(cudaMalloc(&rd[l], pl*m*4)); CK(cudaMemset(rp[l], 0, pl*m*4)); CK(cudaMemset(rd[l], 0, pl*m*4)); } }
    unsigned bx = vec ? 4*b.x : b.x; dim3 gr((g.nx+bx-1)/bx, (g.ny+b.y-1)/b.y, (h+b.z-1)/b.z);
    for (int zs = -R*(T-1); zs < g.nz + 2*R*(T-1); zs += h) for (int l = 0; l < T; l++) {
      int za = zs - R*l, lim = R*(T-1-l), a = std::max(za, -lim), z1 = std::min(za + h, g.nz + lim); if (z1 <= a) continue; float s = rick(t+l, dt); int bi = (a+P-R)/M*M, bo = (a+P)/M*M;
      if (l == 0) { if (vec) wave4<S, float, K><<<gr, b>>>(g, a, z1-a, s, p, d, -1, k, rp[0], rd[0], M, g.ips, g.ids, 1.f, 1.f, bi, bo); else wave<S, float, K><<<gr, b>>>(g, a, z1-a, s, p, d, -1, k, rp[0], rd[0], M, g.ips, g.ids, 1.f, 1.f, bi, bo); }
      else if (l < T-1) { if (vec) wave4<float, float, K><<<gr, b>>>(g, a, z1-a, s, rp[l-1], rd[l-1], M, k, rp[l], rd[l], M, 1.f, 1.f, 1.f, 1.f, bi, bo); else wave<float, float, K><<<gr, b>>>(g, a, z1-a, s, rp[l-1], rd[l-1], M, k, rp[l], rd[l], M, 1.f, 1.f, 1.f, 1.f, bi, bo); }
      else { if (vec) wave4<float, S, K><<<gr, b>>>(g, a, z1-a, s, rp[l-1], rd[l-1], M, k, p, d, -1, 1.f, 1.f, g.ps, g.ds, bi, bo); else wave<float, S, K><<<gr, b>>>(g, a, z1-a, s, rp[l-1], rd[l-1], M, k, p, d, -1, 1.f, 1.f, g.ps, g.ds, bi, bo); } }
  }
  float amp = 1;
  static double vel(int m, int x, int y, int z, int nx, int ny, int nz) {
    if (m == 0) return 1500 + 600.*z/nz + 100*sin(x/17.)*cos(z/23.)*cos(y/31.) + (z >= nz/2 ? 300 : 0);
    if (m == 3) return 1500; double v = 1500 + 400.*z/nz; if (m == 2) return v;
    double a = (x-nx/2.)/(nx/5.), b = (y-ny/2.)/(ny/5.), top = nz*(.42 - .10*exp(-a*a-b*b)), fl = nz*(x > nx*.65 ? .62 : .56); return v + (z >= top ? 150 : 0) + (z >= fl ? 200 : 0); }
  Sim(int nx, int ny, int nz, int zc_, int model = 0, int zsrc = -1) : zc(zc_) {
    g = {nx, ny, nz, nx+2*P+64, ny+2*P+64}; n = (size_t)g.NX*g.NY*(nz+2*P); g.ps = sizeof(S) == 2 ? 256.f : 1.f; g.ds = sizeof(S) == 2 ? 2048.f : 1.f; g.ips = 1/g.ps; g.ids = 1/g.ds;
    dt = .4f*10/(2500*sqrtf(3)); std::vector<double> c(n, 0.); g.rec = 0; g.rz = 6; g.W = getenv("SPONGE") ? atoi(getenv("SPONGE")) : 0; g.eta = g.W ? .1f/(g.W*g.W) : 0.f; g.src = ((size_t)((zsrc < 0 ? nz/4 : zsrc)+P)*g.NY + ny/2+P)*g.NX + nx/2+P; double lo = 1e9, hi = 0;
    for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) { double v = vel(model, x, y, z, nx, ny, nz), w = v*v*dt*dt/100; c[((size_t)(z+P)*g.NY + y+P)*g.NX + x+P] = w; lo = std::min(lo, w); hi = std::max(hi, w); }
    g.k1 = hi > lo ? (hi-lo)/65534 : 1e-9; g.k0 = lo - g.k1; std::vector<K> h(n); for (size_t i = 0; i < n; i++) h[i] = enc(c[i], (K*)0);
    CK(cudaMalloc(&k, n*sizeof(K))); for (S** a : {&p, &q, &d, &e}) { CK(cudaMalloc(a, n*sizeof(S))); CK(cudaMemset(*a, 0, n*sizeof(S))); } CK(cudaMemcpy(k, h.data(), n*sizeof(K), cudaMemcpyHostToDevice));
  }
  float enc(double c, float*) { return c; } double enc(double c, double*) { return c; } __half enc(double c, __half*) { return __float2half(c*16); } U16 enc(double c, U16*) { return c == 0 ? 0 : (U16)lrint((c - g.k0)/g.k1); }
  static double val(float s) { return s; } static double val(double s) { return s; } static double val(__half s) { return __half2float(s); }
  ~Sim() { cudaFree(k); if (rr) cudaFree(rr); if (M3) for (int l = 0; l < 4; l++) for (S* a : {hp[l], hd[l], hs[0][l], hs[1][l]}) cudaFree(a); if (M2) for (int l = 0; l < 4; l++) { cudaFree(ring[l]); cudaFree(str[0][l]); cudaFree(str[1][l]); } if (M) for (int l = 0; l < 4; l++) { cudaFree(rp[l]); cudaFree(rd[l]); } for (S* a : {p, q, d, e}) cudaFree(a); }
  int step(const std::string& v, int t) {
    g.s0 = amp*rick(t, dt); g.s1 = amp*rick(t+1, dt); g.t = t; int z = zc ? zc : g.nz;
    #define DV(a, b) (((a)+(b)-1)/(b))
    #define T1(I, X, Y) tile1<S, K, I, X, Y><<<dim3(DV(g.nx,X), DV(g.ny,Y), DV(g.nz,z)), dim3(X, Y)>>>(g, z, p, d, k, q)
    #define T2(X, Y) tile2<S, K, X, Y><<<dim3(DV(g.nx,X-8), DV(g.ny,Y-8), DV(g.nz,z)), dim3(X, Y)>>>(g, z, p, d, k, q, e)
    if (v[0] == 'b' || v[0] == 'f' || v[0] == 'r') { int T, h, By, X, Y, Z; sscanf(v.c_str()+1, "%d-%d-%d-%d-%d-%d", &T, &h, &By, &X, &Y, &Z); if constexpr (sizeof(S) != 8) tiles(T, h, By, t, dim3(X, Y, Z), v[0] == 'f', v[0] == 'r'); return T; }
    if (v[0] == 'w' || v[0] == 'v') { int T, h, X, Y, Z; sscanf(v.c_str()+1, "%d-%d-%d-%d-%d", &T, &h, &X, &Y, &Z); if constexpr (sizeof(S) != 8) sweep(T, h, t, dim3(X, Y, Z), v[0] == 'v'); return T; }
    bool inc = v.find("inc") == 0; dim3 b(32,4,2), gr(DV(g.nx,32), DV(g.ny,4), DV(g.nz,2));
    if constexpr (sizeof(S) == 8) naive<double, S, K, true><<<gr, b>>>(g, p, d, k, q);
    else {
      if (v.find("two4") == 0) { int X, Y, Z; sscanf(v.c_str(), "two4-%d-%d-%d", &X, &Y, &Z); two4<S, K><<<dim3(DV(g.nx,4*X), DV(g.ny,Y), DV(g.nz,Z)), dim3(X, Y, Z)>>>(g, p, d, k); }
      else if (v[0] == 'c') { if constexpr (sizeof(S) == 2) { int m, X, Y, Z; sscanf(v.c_str(), "c%d-%d-%d-%d", &m, &X, &Y, &Z); if (!rr) { CK(cudaMalloc(&rr, n*sizeof(S))); CK(cudaMemset(rr, 0, n*sizeof(S))); } dim3 gr((g.nx+4*X-1)/(4*X), (g.ny+Y-1)/Y, (g.nz+Z-1)/Z), b(X, Y, Z);  // c0 none, c1 p, c2 d, c3 both
        if (m == 0) comp4<S, K, false, false><<<gr, b>>>(g, p, d, k, q, e, rr); else if (m == 1) comp4<S, K, true, false><<<gr, b>>>(g, p, d, k, q, e, rr); else if (m == 2) comp4<S, K, false, true><<<gr, b>>>(g, p, d, k, q, e, rr); else comp4<S, K, true, true><<<gr, b>>>(g, p, d, k, q, e, rr); std::swap(p, q); return 1; } }
      else if (v == "two-naive") naive<float, S, K, false><<<gr, b>>>(g, p, d, k, q); else if (v == "inc-naive") naive<float, S, K, true><<<gr, b>>>(g, p, d, k, q);
      else if (v == "two-32x8") T1(false,32,8); else if (v == "two-64x8") T1(false,64,8); else if (v == "two-32x16") T1(false,32,16);
      else if (v == "inc-32x8") T1(true,32,8); else if (v == "inc-64x8") T1(true,64,8); else if (v == "inc-32x16") T1(true,32,16);
      else if (v == "inc2-32x32") { T2(32,32); std::swap(p, q); std::swap(d, e); return 2; }
      else if (v == "inc2-32x24") { T2(32,24); std::swap(p, q); std::swap(d, e); return 2; }
      else if (v == "inc2-40x24") { T2(40,24); std::swap(p, q); std::swap(d, e); return 2; }
      else { printf("? %s\n", v.c_str()); exit(1); }
    }
    if (inc || sizeof(S) == 8) std::swap(p, q); else std::swap(p, d); return 1;
  }
  std::vector<float> plane(int z) { std::vector<S> h((size_t)g.NX*g.NY); CK(cudaMemcpy(h.data(), p + (size_t)(z+P)*g.NX*g.NY, h.size()*sizeof(S), cudaMemcpyDeviceToHost)); std::vector<float> o; for (int y = 0; y < g.ny; y++) for (int x = 0; x < g.nx; x++) o.push_back(val(h[(size_t)(y+P)*g.NX + x+P])/g.ps); return o; }
  std::vector<double> get() { std::vector<S> h(n); CK(cudaMemcpy(h.data(), p, n*sizeof(S), cudaMemcpyDeviceToHost)); std::vector<double> o; o.reserve((size_t)g.nx*g.ny*g.nz);
    for (int z = 0; z < g.nz; z++) for (int y = 0; y < g.ny; y++) for (int x = 0; x < g.nx; x++) o.push_back(val(h[((size_t)(z+P)*g.NY + y+P)*g.NX + x+P])/g.ps); return o; }
};
typedef std::vector<std::string> VS;
template <class S, class K> void err(const char* nm, VS vs, int n, int nt, int every, const std::vector<std::vector<double>>& ref) {
  for (auto& v : vs) { Sim<S, K> s(n, n, n, 0); printf("err,%s,%s,%d", nm, v.c_str(), n); size_t c = 0; for (int t = 0; t < nt;) { t += s.step(v, t); if (t % every == 0) { auto a = s.get(); double x = 0, y = 0; for (size_t i = 0; i < a.size(); i++) { double w = a[i]-ref[c][i]; x += w*w; y += ref[c][i]*ref[c][i]; } printf(",%.2e", sqrt(x/y)); c++; } } printf("\n"); fflush(stdout); }
}
template <class S, class K> void perf(const char* nm, VS vs, int nx, int ny, int nz, int steps) {
  for (auto& v : vs) for (int zc : {0, 64}) { if (zc && (v[0] == 'b' || v[0] == 'c' || v[0] == 'r' || v[0] == 'f' || v[0] == 'w' || v[0] == 'v' || v.find("two4") == 0 || v.find("naive") != v.npos)) continue; Sim<S, K> s(nx, ny, nz, zc); for (int t = 0; t < 10;) t += s.step(v, t); CK(cudaDeviceSynchronize()); std::vector<double> r;
    for (int k = 0; k < 5; k++) { double a = now(); for (int t = 0; t < steps;) t += s.step(v, t); CK(cudaDeviceSynchronize()); r.push_back((double)nx*ny*nz*steps/(now()-a)*1e-9); } std::sort(r.begin(), r.end());
    printf("perf,%s,%s,%dx%dx%d,%d,%.3f,%.3f,%.3f\n", nm, v.c_str(), nx, ny, nz, zc, r[2], r[0], r[4]); fflush(stdout); }
}
// error against the exact solution in a homogeneous medium, before any reflection
template <class S, class K> void ana(const char* nm, VS vs, int n, int nt) {
  for (auto& v : vs) { Sim<S, K> s(n, n, n, 0, 3, n/2); printf("ana,%s,%s,%d", nm, v.c_str(), n); for (int t = 0; t < nt;) { t += s.step(v, t); if (t % (nt/3) == 0) { auto a = s.get(); double e = 0, f = 0, c = 1500, T = t*(double)s.dt;
    #pragma omp parallel for reduction(+:e,f)
    for (int z = 0; z < n; z++) for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { double r = 10*sqrt(double((x-n/2)*(x-n/2)+(y-n/2)*(y-n/2)+(z-n/2)*(z-n/2))); if (r < 100) continue;
      double q = M_PI*15*(T - r/c - 1.2/15), w = q*q, u = T > r/c ? .1*(1-2*w)*exp(-w)*1000/(4*M_PI*c*c*r)/((double)s.dt*s.dt) : 0, d = a[((size_t)z*n+y)*n+x] - u; e += d*d; f += u*u; }
    printf(",%.3e", sqrt(e/f)); } } printf("\n"); fflush(stdout); }
}
// reverse time migration of one shot: forward field and back-propagated data correlated every 8 steps
template <class S, class K> std::vector<double> rtm(const std::string& v, int n, int nt, const float* rec) {
  std::vector<std::vector<float>> F; std::vector<double> I((size_t)n*n*n, 0.); auto run = [&](bool back) { Sim<S, K> s(n, n, n, 0, 2, 6); if (back) { s.amp = 0; s.g.rec = rec; }
    for (int t = 0; t < nt;) { t += s.step(v, t); if (t % 8 == 0) { auto a = s.get(); if (!back) F.emplace_back(a.begin(), a.end()); else if (t < nt) { auto& f = F[(nt-t)/8-1];
      #pragma omp parallel for
      for (size_t i = 0; i < I.size(); i++) I[i] += a[i]*f[i]; } } } }; run(false); run(true); return I;
}
void imaging(int n, int nt) {
  std::vector<float> tr((size_t)n*n*nt), dat; for (int m : {1, 2}) { Sim<double, double> s(n, n, n, 0, m, 6); for (int t = 0; t < nt; t++) { s.step("inc", t); auto q = s.plane(6); for (size_t i = 0; i < q.size(); i++) tr[(size_t)(nt-1-t)*n*n + i] += (m == 1 ? 1 : -1)*q[i]; } }
  float mx = 0; for (float x : tr) mx = std::max(mx, std::fabs(x)); for (float& x : tr) x *= .1f/mx; float* rec; CK(cudaMalloc(&rec, tr.size()*4)); CK(cudaMemcpy(rec, tr.data(), tr.size()*4, cudaMemcpyHostToDevice));
  auto ref = rtm<double, double>("inc", n, nt, rec); auto lapl = [&](const std::vector<double>& a) { std::vector<double> o(a.size(), 0.); for (int z = 20; z < n-8; z++) for (int y = 8; y < n-8; y++) for (int x = 8; x < n-8; x++) { size_t i = ((size_t)z*n+y)*n+x; o[i] = 6*a[i]-a[i-1]-a[i+1]-a[i-n]-a[i+n]-a[i-n*n]-a[i+n*n]; } return o; };
  auto Lr = lapl(ref); FILE* f = fopen("img.txt", "w"); auto dump = [&](const char* nm, const std::vector<double>& a) { fprintf(f, "%s", nm); for (int z = 0; z < n; z += 2) for (int x = 0; x < n; x += 2) fprintf(f, " %.3e", a[((size_t)z*n+n/2)*n+x]); fprintf(f, "\n"); }; dump("f64", Lr);
  auto cmp = [&](const char* nm, const char* v, const std::vector<double>& a) { auto L = lapl(a); double e = 0, g = 0, h = 0, c = 0; for (size_t i = 0; i < L.size(); i++) { double d = L[i]-Lr[i]; e += d*d; g += Lr[i]*Lr[i]; h += L[i]*L[i]; c += L[i]*Lr[i]; } printf("rtm,%s,%s,%d,%d,%.3e,%.7f\n", nm, v, n, nt, sqrt(e/g), c/sqrt(g*h)); fflush(stdout); dump((std::string(nm)+v).c_str(), L); };
  for (const char* v : {"two4-16-8-4"}) cmp("f32", v, rtm<float, float>(v, n, nt, rec));
  for (const char* v : {"two4-16-8-4","c0-16-8-4","c3-16-8-4","b2-32-0-16-8-4","b4-32-0-16-8-4","r4-32-0-16-8-4"}) cmp("f16", v, rtm<__half, U16>(v, n, nt, rec)); fclose(f);
}
void leave(int n, int nt) { Sim<double, double> s(n, n, n, 0, 3, n/2); printf("rest,%d,%d", s.g.W, n); double m = 0; for (int t = 0; t < nt;) { t += s.step("inc", t); if (t % (nt/8) == 0) { double e = 0; for (double x : s.get()) e += x*x; e = sqrt(e); m = std::max(m, e); printf(",%.2e", e/m); } } printf("\n"); }
int main(int c, char** a) {
  std::string m = a[1]; int n = atoi(a[2]), nt = atoi(a[3]), nx = n, ny = n, nz = n; sscanf(a[2], "%dx%dx%d", &nx, &ny, &nz);
  if (m == "leave") { leave(n, nt); return 0; }
  if (m == "rtm") { imaging(n, nt); return 0; }
  if (m == "ana") { ana<double, double>("f64", {"inc"}, n, nt); ana<float, float>("f32", {"two4-16-8-4","b4-32-0-16-8-4"}, n, nt); ana<__half, U16>("f16", {"two4-16-8-4","c0-16-8-4","c3-16-8-4","b2-32-0-16-8-4","b4-32-0-16-8-4","r4-32-0-16-8-4"}, n, nt); return 0; }
  if (m == "err") { int ev = nt/5; std::vector<std::vector<double>> ref; { Sim<double, double> s(n, n, n, 0); for (int t = 0; t < nt;) { t += s.step("inc", t); if (t % ev == 0) ref.push_back(s.get()); } }
    VS q = {"two4-32-4-2","c0-16-8-4","c1-16-8-4","c2-16-8-4","c3-16-8-4","b2-16-48-16-8-4","b3-16-40-16-8-4","b4-16-64-16-8-4","f3-16-40-16-8-4","r2-16-48-16-8-4","r3-16-40-16-8-4","r4-16-64-16-8-4"}; err<float, float>("f32/f32", {"two4-32-4-2","b2-16-48-16-8-4","b4-16-40-16-8-4"}, n, nt, ev, ref); err<__half, U16>("f16/ku16", q, n, nt, ev, ref); }
  else { VS q; for (int i = 4; i < c; i++) q.push_back(a[i]); if (m != "perf16") perf<float, float>("f32/f32", q, nx, ny, nz, nt); if (m != "perf32") perf<__half, U16>("f16/ku16", q, nx, ny, nz, nt); }
}
