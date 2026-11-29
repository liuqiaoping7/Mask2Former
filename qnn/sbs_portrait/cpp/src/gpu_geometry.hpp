// GPU replacement of the CPU geometry stage (downscale + gray, SGBM disparity, DIS flows): a CUDA
// kernel for the gray images and the optical-flow engine (NVOFA, a fixed-function unit separate from
// the CUDA cores) for everything else. Disparity is the horizontal component of the flow between
// the two eyes, with the same left / right consistency check as the CPU path, followed by a 3x3
// median in place of SGBM's speckle filtering.
// Results are written to the device buffers the CPU path uploads to; they are close to, not equal
// to, the CPU ones. All calls must come from threads with the CUDA primary context.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include "gpu.hpp"
#include "segmenter.hpp"

class GpuGeometry {
 public:
  // eye size (W, H), work size (w, h); throws when the GPU or driver has no optical-flow engine.
  // min_disp / num_disp: valid disparity range (stereo only)
  GpuGeometry(int eyes, int W, int H, int w, int h, int min_disp, int num_disp);
  ~GpuGeometry();

  // frame: device BGR (H, eyes * W, 3), rows `row` bytes apart.
  // gray[e]: (h, w) u8. disp[e]: (h, w) float with NaN where invalid (stereo only).
  // flow[2e] / flow[2e + 1]: (h, w, 2) float, current->previous / previous->current.
  // Everything is queued on stream s. Returns false for the first frame after construction or
  // reset(), which has no flow.
  bool run(const uint8_t* frame, int row, uint8_t* const gray[2], float* const disp[2], float* const flow[4],
           cudaStream_t s);
  void reset() { have_prev_ = false; }

 private:
  struct Engines;
  int eyes_, w_, h_;
  float lo_, hi_;
  DevTaps tx_, ty_;
  std::unique_ptr<Engines> of_;
  Dev<float> raw_[2], checked_[2];  // disparity before / after the left-right check
  int cur_ = 0;
  bool have_prev_ = false;
};
