#include <libpressio_ext/cpp/data.h>
#include "cuda_domain_send.h"
#include <cuda_runtime.h>
#include <libpressio_ext/cpp/cuda.h>
#include "../cuda_error.h"

namespace libpressio { namespace domains {
void pressio_domain_send_host_to_device::send(pressio_data& dst, pressio_data const& src) const {
    cuda_copy(dst.data(), src.data(), dst.size_in_bytes(), cudaMemcpyHostToDevice, cuda_stream(*dst.domain()));
}
void pressio_domain_send_device_to_host::send(pressio_data& dst, pressio_data const& src) const {
    cuda_copy(dst.data(), src.data(), dst.size_in_bytes(), cudaMemcpyDeviceToHost, cuda_stream(*src.domain()));
}
} }
