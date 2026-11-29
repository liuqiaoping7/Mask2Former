/* C interface of the virtual-background pipeline (libsbs_vbg.so).
 * One thread per handle; the engines are loaded once per process and assets file and shared. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SBS_VBG_API __attribute__((visibility("default")))

typedef struct sbs_vbg sbs_vbg;

/* frames: packed BGR u8, (height, width, 3); width covers both views when stereo.
 * first_frame seeds the pipeline (for stereo also the background depth placement).
 * background_path: side-by-side image when stereo, single view when mono.
 * Returns NULL on error (see sbs_vbg_last_error). */
SBS_VBG_API sbs_vbg* sbs_vbg_create(const char* assets_path, int stereo, int width, int height,
                                    const uint8_t* first_frame, const char* background_path);
/* Returns the composited frame, same layout as the input, valid until the next call; NULL on error. */
SBS_VBG_API const uint8_t* sbs_vbg_process(sbs_vbg* h, const uint8_t* frame);
/* Device-memory variants for NVDEC output / NVENC input: NV12 (BT.601 limited) planes in CUDA
 * device memory of device 0's primary context. Frames stay on the GPU (only the CPU geometry
 * fallback downloads them). A handle from sbs_vbg_create_nv12 is processed with sbs_vbg_process_nv12 or _process. */
SBS_VBG_API sbs_vbg* sbs_vbg_create_nv12(const char* assets_path, int stereo, int width, int height, const void* y,
                                         int y_pitch, const void* uv, int uv_pitch, const char* background_path);
/* 0 on success; the composited frame is complete in the out planes on return. */
SBS_VBG_API int sbs_vbg_process_nv12(sbs_vbg* h, const void* y, int y_pitch, const void* uv, int uv_pitch,
                                     void* out_y, int out_y_pitch, void* out_uv, int out_uv_pitch);
SBS_VBG_API void sbs_vbg_reset(sbs_vbg* h);
SBS_VBG_API void sbs_vbg_destroy(sbs_vbg* h);
SBS_VBG_API const char* sbs_vbg_last_error(void);

#ifdef __cplusplus
}
#endif
