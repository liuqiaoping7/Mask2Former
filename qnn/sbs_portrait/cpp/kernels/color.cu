// NV12 <-> packed BGR, BT.601 limited range (swscale's default, and what WebRTC receivers assume).
// Chroma: replicated on the way in, averaged over 2x2 on the way out. W and H are even.
#include "kernels.hpp"

namespace k {
namespace {

__device__ inline uint8_t u8(float v) { return (uint8_t)__float2uint_rn(fminf(fmaxf(v, 0.f), 255.f)); }

__global__ void nv12_to_bgr_k(const uint8_t* y, int y_pitch, const uint8_t* uv, int uv_pitch, uint8_t* bgr, int H,
                              int W) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || r >= H) return;
  float l = 1.164383f * (y[(size_t)r * y_pitch + x] - 16);
  const uint8_t* c = uv + (size_t)(r / 2) * uv_pitch + (x & ~1);
  float u = c[0] - 128.f, v = c[1] - 128.f;
  uint8_t* d = bgr + ((size_t)r * W + x) * 3;
  d[0] = u8(l + 2.017232f * u);
  d[1] = u8(l - 0.391762f * u - 0.812968f * v);
  d[2] = u8(l + 1.596027f * v);
}

// one thread per 2x2 block
__global__ void bgr_to_nv12_k(const uint8_t* bgr, int H, int W, uint8_t* y, int y_pitch, uint8_t* uv, int uv_pitch) {
  int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
  if (bx >= W / 2 || by >= H / 2) return;
  float sb = 0, sg = 0, sr = 0;
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
      int x = 2 * bx + i, r = 2 * by + j;
      const uint8_t* s = bgr + ((size_t)r * W + x) * 3;
      float b = s[0], g = s[1], rd = s[2];
      sb += b;
      sg += g;
      sr += rd;
      y[(size_t)r * y_pitch + x] = u8(16.f + 0.256788f * rd + 0.504129f * g + 0.097906f * b);
    }
  sb *= 0.25f;
  sg *= 0.25f;
  sr *= 0.25f;
  uint8_t* c = uv + (size_t)by * uv_pitch + 2 * bx;
  c[0] = u8(128.f - 0.148223f * sr - 0.290993f * sg + 0.439216f * sb);
  c[1] = u8(128.f + 0.439216f * sr - 0.367788f * sg - 0.071427f * sb);
}

}  // namespace

void nv12_to_bgr(const Nv12& in, uint8_t* bgr, int H, int W, cudaStream_t s) {
  dim3 block(32, 8), grid((W + 31) / 32, (H + 7) / 8);
  nv12_to_bgr_k<<<grid, block, 0, s>>>(in.y, in.y_pitch, in.uv, in.uv_pitch, bgr, H, W);
}

void bgr_to_nv12(const uint8_t* bgr, int H, int W, const Nv12& out, cudaStream_t s) {
  dim3 block(32, 8), grid((W / 2 + 31) / 32, (H / 2 + 7) / 8);
  bgr_to_nv12_k<<<grid, block, 0, s>>>(bgr, H, W, out.y, out.y_pitch, out.uv, out.uv_pitch);
}

}  // namespace k
