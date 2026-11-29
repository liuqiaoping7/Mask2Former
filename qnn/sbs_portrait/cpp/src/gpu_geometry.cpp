#include "gpu_geometry.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <nvOpticalFlowCuda.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.hpp"

namespace {

// One NVOFA session in optical-flow mode with its buffers. grid: pixels per output vector.
// No temporal hints: consecutive calls work on unrelated image pairs.
class OpticalFlow {
 public:
  struct Buffer {
    NvOFGPUBufferHandle handle = nullptr;
    uint8_t* data = nullptr;
    int pitch = 0;
  };

  OpticalFlow(int w, int h, int grid) : w_(w), h_(h), grid_(grid) {
    // never unloaded, like the CUDA libraries
    static void* so = dlopen("libnvidia-opticalflow.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) throw std::runtime_error("no libnvidia-opticalflow.so.1");
    using Create = NV_OF_STATUS (*)(uint32_t, NV_OF_CUDA_API_FUNCTION_LIST*);
    auto create = reinterpret_cast<Create>(dlsym(so, "NvOFAPICreateInstanceCuda"));
    if (!create || create(NV_OF_API_VERSION, &api_) != NV_OF_SUCCESS)
      throw std::runtime_error("cannot initialise the optical flow API");
    int device = 0;
    CU(cudaGetDevice(&device));
    CU(cudaSetDevice(device));  // makes the primary context current
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) throw std::runtime_error("no current CUDA context");
    check(api_.nvCreateOpticalFlowCuda(context, &of_), "create");
    NV_OF_INIT_PARAMS init = {};
    init.width = w;
    init.height = h;
    init.outGridSize = static_cast<NV_OF_OUTPUT_VECTOR_GRID_SIZE>(grid);
    init.mode = NV_OF_MODE_OPTICALFLOW;
    init.perfLevel = NV_OF_PERF_LEVEL_MEDIUM;
    // grids finer than 4x4 need an RTX 30 / 40 series GPU or newer
    check(api_.nvOFInit(of_, &init), "init");
  }
  OpticalFlow(const OpticalFlow&) = delete;
  ~OpticalFlow() {
    for (const Buffer& b : buffers_) api_.nvOFDestroyGPUBufferCuda(b.handle);
    if (of_) api_.nvOFDestroy(of_);
  }

  Buffer input() { return create(w_, h_, NV_OF_BUFFER_USAGE_INPUT, NV_OF_BUFFER_FORMAT_GRAYSCALE8); }
  Buffer output() {  // S10.5 (x, y) per grid cell
    return create((w_ + grid_ - 1) / grid_, (h_ + grid_ - 1) / grid_, NV_OF_BUFFER_USAGE_OUTPUT,
                  NV_OF_BUFFER_FORMAT_SHORT2);
  }

  // a(x) ~ b(x + flow(x)), queued on s
  void run(const Buffer& a, const Buffer& b, const Buffer& flow, cudaStream_t s) {
    if (s != stream_) {
      check(api_.nvOFSetIOCudaStreams(of_, reinterpret_cast<CUstream>(s), reinterpret_cast<CUstream>(s)), "streams");
      stream_ = s;
    }
    NV_OF_EXECUTE_INPUT_PARAMS in = {};
    in.inputFrame = a.handle;
    in.referenceFrame = b.handle;
    in.disableTemporalHints = NV_OF_TRUE;
    NV_OF_EXECUTE_OUTPUT_PARAMS out = {};
    out.outputBuffer = flow.handle;
    check(api_.nvOFExecute(of_, &in, &out), "execute");
  }

 private:
  Buffer create(int w, int h, NV_OF_BUFFER_USAGE usage, NV_OF_BUFFER_FORMAT format) {
    NV_OF_BUFFER_DESCRIPTOR d = {};
    d.width = w;
    d.height = h;
    d.bufferUsage = usage;
    d.bufferFormat = format;
    Buffer b;
    check(api_.nvOFCreateGPUBufferCuda(of_, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &b.handle), "buffer");
    b.data = reinterpret_cast<uint8_t*>(api_.nvOFGPUBufferGetCUdeviceptr(b.handle));
    NV_OF_CUDA_BUFFER_STRIDE_INFO info = {};
    check(api_.nvOFGPUBufferGetStrideInfo(b.handle, &info), "stride");
    b.pitch = info.strideInfo[0].strideXInBytes;
    buffers_.push_back(b);
    return b;
  }

  void check(NV_OF_STATUS status, const char* what) {
    if (status == NV_OF_SUCCESS) return;
    char text[MIN_ERROR_STRING_SIZE] = {0};
    uint32_t size = sizeof text;
    if (of_) api_.nvOFGetLastError(of_, text, &size);
    throw std::runtime_error(std::string("optical flow engine: ") + what + " failed (" + std::to_string(status) + ") " +
                             text);
  }

  const int w_, h_, grid_;
  NV_OF_CUDA_API_FUNCTION_LIST api_ = {};
  NvOFHandle of_ = nullptr;
  cudaStream_t stream_ = nullptr;
  std::vector<Buffer> buffers_;
};

// Coarser vectors for the left-right pair: the engine's per-pixel disparities are noisy in
// weakly textured areas, 2x2 cells are smoother (and cheaper).
constexpr int kDisparityGrid = 2;

}  // namespace

struct GpuGeometry::Engines {
  OpticalFlow temporal;
  std::unique_ptr<OpticalFlow> stereo;
  OpticalFlow::Buffer gray[2][2];  // [eye][current / previous]
  OpticalFlow::Buffer flow[4];     // current->previous / previous->current per eye
  OpticalFlow::Buffer eye[2];      // current pair, inputs of the stereo session
  OpticalFlow::Buffer across[2];   // left->right, right->left

  Engines(int w, int h, int eyes) : temporal(w, h, 1) {
    for (int e = 0; e < eyes; ++e) {
      for (auto& b : gray[e]) b = temporal.input();
      flow[2 * e] = temporal.output();
      flow[2 * e + 1] = temporal.output();
    }
    if (eyes == 2) {
      stereo = std::make_unique<OpticalFlow>(w, h, kDisparityGrid);
      for (auto& b : eye) b = stereo->input();
      for (auto& b : across) b = stereo->output();
    }
  }
};

GpuGeometry::GpuGeometry(int eyes, int W, int H, int w, int h, int min_disp, int num_disp)
    : eyes_(eyes), w_(w), h_(h), lo_((float)min_disp), hi_((float)(min_disp + num_disp)),
      of_(std::make_unique<Engines>(w, h, eyes)) {
  upload_taps(area_taps(W, w), area_taps(H, h), tx_, ty_, false);
  if (eyes == 2)
    for (int e = 0; e < 2; ++e) {
      raw_[e].alloc((size_t)w * h);
      checked_[e].alloc((size_t)w * h);
    }
}

GpuGeometry::~GpuGeometry() = default;

bool GpuGeometry::run(const uint8_t* frame, int row, uint8_t* const gray[2], float* const disp[2],
                      float* const flow[4], cudaStream_t s) {
  Engines& of = *of_;
  const bool has_flow = have_prev_;
  const int cur = cur_, prev = 1 - cur_;
  auto to_engine = [&](const OpticalFlow::Buffer& b, const uint8_t* g) {
    CU(cudaMemcpy2DAsync(b.data, b.pitch, g, w_, w_, h_, cudaMemcpyDeviceToDevice, s));
  };
  for (int e = 0; e < eyes_; ++e) {
    k::gray_area(frame + (size_t)e * (row / eyes_), row, tx_.taps(), tx_.K, ty_.taps(), ty_.K, gray[e], h_, w_, s);
    to_engine(of.gray[e][cur], gray[e]);
  }
  if (has_flow)
    for (int e = 0; e < eyes_; ++e) {
      of.temporal.run(of.gray[e][cur], of.gray[e][prev], of.flow[2 * e], s);
      of.temporal.run(of.gray[e][prev], of.gray[e][cur], of.flow[2 * e + 1], s);
    }
  if (eyes_ == 2) {
    to_engine(of.eye[0], gray[0]);
    to_engine(of.eye[1], gray[1]);
    of.stereo->run(of.eye[0], of.eye[1], of.across[0], s);
    of.stereo->run(of.eye[1], of.eye[0], of.across[1], s);
  }
  if (has_flow)
    for (int i = 0; i < 2 * eyes_; ++i) k::s105_to_float2(of.flow[i].data, of.flow[i].pitch, flow[i], h_, w_, s);
  if (eyes_ == 2) {
    // L(x) ~ R(x - dL) and R(x) ~ L(x + dR): dL is minus the L->R flow, dR the R->L flow
    for (int e = 0; e < 2; ++e)
      k::disparity_of_flow(of.across[e].data, of.across[e].pitch, kDisparityGrid, e ? 1.f : -1.f, lo_, hi_, raw_[e], h_,
                           w_, s);
    k::lr_check(raw_[0], raw_[1], -1.f, checked_[0], h_, w_, s);
    k::lr_check(raw_[1], raw_[0], 1.f, checked_[1], h_, w_, s);
    for (int e = 0; e < 2; ++e) k::median3x3_valid(checked_[e], disp[e], h_, w_, s);
  }
  cur_ = prev;
  have_prev_ = true;
  return has_flow;
}
