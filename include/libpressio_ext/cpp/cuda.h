#ifndef LIBPRESSIO_CPP_CUDA_H
#define LIBPRESSIO_CPP_CUDA_H

#include <cuda_runtime.h>
#include <libpressio_ext/cpp/domain.h>

namespace libpressio { namespace domains {

// Domain options store the stream handle by value in std::any. The stream is
// borrowed: the caller must keep it alive while using the domain for copies.
inline cudaStream_t cuda_stream(pressio_domain const& domain) {
    std::any value;
    auto options = domain.get_options();
    if(get(options, domain.get_name(), "pressio:cuda_stream", value) == domain_option_key_status::key_set)
        return std::any_cast<cudaStream_t>(value);
    return nullptr;
}

struct cuda_stream_options {
    cudaStream_t stream = nullptr;
    int set_stream_options(domain_options const& opts, std::string const& name) {
        std::any value;
        auto status = get(opts, name, "pressio:cuda_stream", value);
        if(status == domain_option_key_status::key_exists) return 1;
        if(status == domain_option_key_status::key_set) {
            auto handle = std::any_cast<cudaStream_t>(&value);
            if(!handle) return 1;
            stream = *handle;
        }
        return 0;
    }
    domain_options stream_options(std::string const& name) const {
        domain_options opts;
        set(opts, name, "pressio:cuda_stream", std::any(stream));
        return opts;
    }
    domain_options stream_documentation(std::string const& name) const {
        domain_options opts;
        set(opts, name, "pressio:cuda_stream", std::string("Borrowed cudaStream_t stored by value in std::any. Device copies are asynchronous; host transfers complete before returning. Caller must keep the stream and device buffers alive and synchronize before cross-stream or host access."));
        return opts;
    }
};

}}
#endif
