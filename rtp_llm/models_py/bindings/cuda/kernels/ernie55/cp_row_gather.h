#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace rtp_llm {

cudaError_t launch_ernie55_cp_row_gather(const void*  src,
                                         const void*  idx,
                                         void*        dst,
                                         int64_t      num_src_rows,
                                         int64_t      num_out_rows,
                                         int64_t      row_bytes,
                                         int64_t      idx_stride,
                                         bool         idx_is_int64,
                                         cudaStream_t stream);

}  // namespace rtp_llm
