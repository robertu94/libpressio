#ifndef LIBPRESSIO_CUDA_ERROR_H
#define LIBPRESSIO_CUDA_ERROR_H

#include <cuda_runtime.h>
#include <stdexcept>

namespace libpressio { namespace domains { namespace {

// Implementation-only: internal linkage, never installed as public API.
inline void check_cuda(cudaError_t status) {
    if(status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline cudaError_t cuda_copy_status(void* dst, void const* src, size_t bytes,
                      cudaMemcpyKind kind, cudaStream_t stream) {
    if(!bytes) return cudaSuccess;
    auto status = cudaMemcpyAsync(dst, src, bytes, kind, stream);
    if(status != cudaSuccess) return status;
    // Device copies remain stream-ordered. Host transfers must finish before
    // callers read host results or release temporary host source buffers.
    return kind != cudaMemcpyDeviceToDevice ? cudaStreamSynchronize(stream) : cudaSuccess;
}

inline void cuda_copy(void* dst, void const* src, size_t bytes,
                      cudaMemcpyKind kind, cudaStream_t stream) {
    check_cuda(cuda_copy_status(dst, src, bytes, kind, stream));
}

}}}
#endif
