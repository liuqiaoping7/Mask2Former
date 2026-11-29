#include "capi.h"
#include <memory>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include "gpu.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "sink.hpp"

namespace {

// the compose kernel writes BGR into this buffer; it is converted to the caller's NV12 planes
struct Nv12Sink : FrameSink {
  Dev<uint8_t> bgr;
  k::Nv12 out{};
  int H = 0, W = 0;
  bool begin(uint8_t** dst, cudaStream_t) override {
    *dst = bgr.p;
    return true;
  }
  void end(const uint8_t* frame, cudaStream_t s) override { k::bgr_to_nv12(frame, H, W, out, s); }
};

k::Nv12 planes(const void* y, int y_pitch, const void* uv, int uv_pitch) {
  return {static_cast<uint8_t*>(const_cast<void*>(y)), y_pitch, static_cast<uint8_t*>(const_cast<void*>(uv)), uv_pitch};
}

}  // namespace

struct sbs_vbg {
  std::unique_ptr<Pipeline> pipe;
  int width = 0, height = 0;
  Nv12Sink sink;
};

namespace {

thread_local std::string g_error;

// the engines take seconds to load and about 1 GB of GPU memory: kept for the life of the process
Segmenter& segmenter(const std::string& assets) {
  static std::mutex m;
  // never destroyed: running TensorRT destructors at process exit, after CUDA has been torn down,
  // floods stderr with errors
  static auto& cache = *new std::map<std::string, std::unique_ptr<Segmenter>>;
  std::lock_guard<std::mutex> lock(m);
  auto& s = cache[assets];
  if (!s) s = std::make_unique<Segmenter>(Assets::load(assets), k::GLOBAL);
  return *s;
}

}  // namespace

sbs_vbg* sbs_vbg_create(const char* assets_path, int stereo, int width, int height, const uint8_t* first_frame,
                        const char* background_path) try {
  cv::Mat bg = cv::imread(background_path);
  if (bg.empty()) throw std::runtime_error(std::string("cannot read background ") + background_path);
  cv::Mat first(height, width, CV_8UC3, const_cast<uint8_t*>(first_frame));
  PipelineConfig cfg;
  cfg.stereo = stereo != 0;
  auto h = std::make_unique<sbs_vbg>();
  h->width = width;
  h->height = height;
  h->pipe = std::make_unique<Pipeline>(segmenter(assets_path), first, bg, nullptr, cfg);
  return h.release();
} catch (const std::exception& e) {
  g_error = e.what();
  return nullptr;
}

sbs_vbg* sbs_vbg_create_nv12(const char* assets_path, int stereo, int width, int height, const void* y, int y_pitch,
                             const void* uv, int uv_pitch, const char* background_path) try {
  if (width % 4 || height % 2) throw std::runtime_error("width must be a multiple of 4 and height even");
  const size_t bytes = (size_t)width * height * 3;
  Dev<uint8_t> bgr(bytes);
  cv::Mat first(height, width, CV_8UC3);
  k::nv12_to_bgr(planes(y, y_pitch, uv, uv_pitch), bgr.p, height, width, nullptr);
  CU(cudaMemcpy(first.data, bgr.p, bytes, cudaMemcpyDeviceToHost));
  sbs_vbg* h = sbs_vbg_create(assets_path, stereo, width, height, first.data, background_path);
  if (h) {
    h->sink.bgr.alloc(bytes);
    h->sink.H = height;
    h->sink.W = width;
  }
  return h;
} catch (const std::exception& e) {
  g_error = e.what();
  return nullptr;
}

int sbs_vbg_process_nv12(sbs_vbg* h, const void* y, int y_pitch, const void* uv, int uv_pitch, void* out_y,
                         int out_y_pitch, void* out_uv, int out_uv_pitch) try {
  if (!h->sink.bgr.p) throw std::runtime_error("handle was not created with sbs_vbg_create_nv12");
  h->sink.out = planes(out_y, out_y_pitch, out_uv, out_uv_pitch);
  h->pipe->process_nv12(planes(y, y_pitch, uv, uv_pitch), &h->sink);
  return 0;
} catch (const std::exception& e) {
  g_error = e.what();
  return -1;
}

const uint8_t* sbs_vbg_process(sbs_vbg* h, const uint8_t* frame) try {
  return h->pipe->process(cv::Mat(h->height, h->width, CV_8UC3, const_cast<uint8_t*>(frame)));
} catch (const std::exception& e) {
  g_error = e.what();
  return nullptr;
}

void sbs_vbg_reset(sbs_vbg* h) { h->pipe->reset(); }
void sbs_vbg_destroy(sbs_vbg* h) { delete h; }
const char* sbs_vbg_last_error(void) { return g_error.c_str(); }
