#include "capi.h"
#include <memory>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include "pipeline.hpp"

struct sbs_vbg {
  std::unique_ptr<Pipeline> pipe;
  int width = 0, height = 0;
};

namespace {

thread_local std::string g_error;

// the engines take seconds to load and about 1 GB of GPU memory: kept for the life of the process
Segmenter& segmenter(const std::string& assets) {
  static std::mutex m;
  static std::map<std::string, std::unique_ptr<Segmenter>> cache;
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

const uint8_t* sbs_vbg_process(sbs_vbg* h, const uint8_t* frame) try {
  return h->pipe->process(cv::Mat(h->height, h->width, CV_8UC3, const_cast<uint8_t*>(frame)));
} catch (const std::exception& e) {
  g_error = e.what();
  return nullptr;
}

void sbs_vbg_reset(sbs_vbg* h) { h->pipe->reset(); }
void sbs_vbg_destroy(sbs_vbg* h) { delete h; }
const char* sbs_vbg_last_error(void) { return g_error.c_str(); }
