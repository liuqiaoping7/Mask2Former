// Gray work images and the conversions of the optical-flow engine's output (gpu_geometry.cpp).
#include <math.h>
#include "kernels.hpp"

namespace k {
namespace {

// cv::resize INTER_AREA on each BGR channel (rounded to u8), then cv::cvtColor BGR2GRAY's fixed point
__global__ void gray_area_k(const uint8_t* __restrict__ bgr, int row, Taps x, int Kx, Taps y, int Ky,
                            uint8_t* __restrict__ out, int h, int w) {
  int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= w || oy >= h) return;
  float b = 0, g = 0, r = 0;
  for (int j = 0; j < Ky; ++j) {
    const float wy = y.w[oy * Ky + j];
    if (wy == 0.f) continue;
    const uint8_t* line = bgr + (size_t)y.i[oy * Ky + j] * row;
    for (int i = 0; i < Kx; ++i) {
      const float v = wy * x.w[ox * Kx + i];
      const uint8_t* p = line + 3 * x.i[ox * Kx + i];
      b += v * p[0];
      g += v * p[1];
      r += v * p[2];
    }
  }
  const int ib = min((int)(b + 0.5f), 255), ig = min((int)(g + 0.5f), 255), ir = min((int)(r + 0.5f), 255);
  out[(size_t)oy * w + ox] = (uint8_t)((ib * 1868 + ig * 9617 + ir * 4899 + 8192) >> 14);
}

__global__ void s105_k(const uint8_t* __restrict__ in, int pitch, float2* __restrict__ out, int h, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const short2 f = reinterpret_cast<const short2*>(in + (size_t)y * pitch)[x];
  out[(size_t)y * w + x] = make_float2(f.x / 32.f, f.y / 32.f);
}

// horizontal flow between the eyes (one vector per g x g cell) -> per-pixel disparity; NaN outside
// [lo, hi) or with vertical motion (the views are rectified)
__global__ void disparity_k(const uint8_t* __restrict__ in, int pitch, int g, float sign, float lo, float hi,
                            float* __restrict__ out, int h, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const short2 f = reinterpret_cast<const short2*>(in + (size_t)(y / g) * pitch)[x / g];
  const float d = sign * f.x / 32.f;
  out[(size_t)y * w + x] = (d >= lo && d < hi && fabsf(f.y / 32.f) <= 2.f) ? d : NAN;
}

// keep d(x) when the other view's disparity at x + sign * d(x) agrees within 1.5 px
__global__ void lr_check_k(const float* __restrict__ d, const float* __restrict__ other, float sign,
                           float* __restrict__ out, int h, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const size_t at = (size_t)y * w;
  const float v = d[at + x];
  float result = NAN;
  if (!isnan(v)) {
    const int ox = min(max((int)rintf(x + sign * v), 0), w - 1);
    if (fabsf(v - other[at + ox]) <= 1.5f) result = v;  // false when the other value is NaN
  }
  out[at + x] = result;
}

// median of the valid values in a 3x3 window; NaN when fewer than 5 are valid. A sorting network
// with constant indices, so that the window stays in registers.
__global__ void median3x3_k(const float* __restrict__ in, float* __restrict__ out, int h, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float v[9];
  int n = 0;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const float* line = in + (size_t)min(max(y + j - 1, 0), h - 1) * w;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float a = line[min(max(x + i - 1, 0), w - 1)];
      const bool ok = !isnan(a);
      n += ok;
      v[3 * j + i] = ok ? a : INFINITY;  // invalid values sort to the end
    }
  }
#pragma unroll
  for (int pass = 0; pass < 9; ++pass)  // odd-even transposition sort
#pragma unroll
    for (int i = pass & 1; i + 1 < 9; i += 2) {
      const float lo = fminf(v[i], v[i + 1]), hi = fmaxf(v[i], v[i + 1]);
      v[i] = lo;
      v[i + 1] = hi;
    }
  float median = NAN;
#pragma unroll
  for (int i = 0; i < 9; ++i)
    if (i == n / 2 && n >= 5) median = v[i];
  out[(size_t)y * w + x] = median;
}

inline dim3 grid(int w, int h) { return dim3((w + 31) / 32, (h + 7) / 8); }

}  // namespace

void gray_area(const uint8_t* bgr, int row, Taps x, int Kx, Taps y, int Ky, uint8_t* out, int h, int w,
               cudaStream_t s) {
  gray_area_k<<<grid(w, h), dim3(32, 8), 0, s>>>(bgr, row, x, Kx, y, Ky, out, h, w);
}
void s105_to_float2(const uint8_t* in, int pitch, float* out, int h, int w, cudaStream_t s) {
  s105_k<<<grid(w, h), dim3(32, 8), 0, s>>>(in, pitch, reinterpret_cast<float2*>(out), h, w);
}
void disparity_of_flow(const uint8_t* in, int pitch, int g, float sign, float lo, float hi, float* out, int h, int w,
                       cudaStream_t s) {
  disparity_k<<<grid(w, h), dim3(32, 8), 0, s>>>(in, pitch, g, sign, lo, hi, out, h, w);
}
void median3x3_valid(const float* in, float* out, int h, int w, cudaStream_t s) {
  median3x3_k<<<grid(w, h), dim3(32, 8), 0, s>>>(in, out, h, w);
}
void lr_check(const float* d, const float* other, float sign, float* out, int h, int w, cudaStream_t s) {
  lr_check_k<<<grid(w, h), dim3(32, 8), 0, s>>>(d, other, sign, out, h, w);
}

}  // namespace k
