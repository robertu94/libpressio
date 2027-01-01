#ifndef LIBPRESSIO_CUDA_HELPERS_H
#define LIBPRESSIO_CUDA_HELPERS_H
#include "cuda_error.h"
#include <libpressio_ext/cpp/cuda.h>
#include <libpressio_ext/cpp/data.h>
#include <list>

namespace libpressio {
// EIP/cuSZ context allocation zero-fills scratch on the legacy default stream.
// Explicitly order that initialization before work on a nonblocking stream.
inline cudaError_t cuda_order_context_initialization(cudaStream_t stream) {
    cudaEvent_t ready = nullptr;
    auto status = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
    if(status != cudaSuccess) return status;
    status = cudaEventRecord(ready, nullptr);
    if(status == cudaSuccess) status = cudaStreamWaitEvent(stream, ready, 0);
    cudaEventDestroy(ready);
    return status;
}

// Retain internally staged device inputs until their last stream use completes.
// Reaping is nonblocking; only destruction waits for outstanding work.
struct cuda_pending_inputs {
    struct entry {
        cudaEvent_t event = nullptr;
        pressio_data data;
        explicit entry(pressio_data&& input): data(std::move(input)) {}
        ~entry() {
            if(event) {
                cudaEventSynchronize(event);
                cudaEventDestroy(event);
            }
        }
    };
    std::list<entry> pending;
    cuda_pending_inputs() = default;
    cuda_pending_inputs(cuda_pending_inputs const&) {} // Clones have no work in flight.
    cudaError_t reap() {
        for(auto it = pending.begin(); it != pending.end();) {
            auto status = cudaEventQuery(it->event);
            if(status == cudaSuccess) it = pending.erase(it);
            else if(status == cudaErrorNotReady) ++it;
            else return status;
        }
        return cudaSuccess;
    }
    cudaError_t retain(pressio_data&& input, cudaStream_t stream) {
        if(input.domain()->prefix() == "nonowning") return cudaSuccess; // Caller owns this input.
        try {
            pending.emplace_back(std::move(input));
        } catch(...) {
            // Allocation failure must not release an input still in use.
            cudaStreamSynchronize(stream);
            throw;
        }
        auto& item = pending.back();
        auto status = cudaEventCreateWithFlags(&item.event, cudaEventDisableTiming);
        if(status == cudaSuccess) status = cudaEventRecord(item.event, stream);
        if(status != cudaSuccess) {
            // If an event cannot be recorded, completion is necessary before
            // the staged allocation can be safely released on the error path.
            cudaStreamSynchronize(stream);
            pending.pop_back();
        }
        return status;
    }
};

// Copies preserve borrowed streams but never share ownership of private streams.
struct cuda_stream_helper {
    cudaStream_t stream = nullptr;
    bool borrowed = false;
    int device = -1;
    cuda_stream_helper() = default;
    cuda_stream_helper(cuda_stream_helper const& rhs):
        stream(rhs.borrowed ? rhs.stream : nullptr), borrowed(rhs.borrowed), device(rhs.device) {}
    cuda_stream_helper& operator=(cuda_stream_helper const&) = delete;
    ~cuda_stream_helper() { release(); }
    void release() {
        if(stream && !borrowed) {
            int previous = -1;
            cudaGetDevice(&previous);
            if(previous != device) cudaSetDevice(device);
            cudaStreamDestroy(stream);
            if(previous >= 0 && previous != device) cudaSetDevice(previous);
        }
        stream = nullptr;
    }
    cudaError_t reset(cudaStream_t value) {
        if(stream == value && stream) return cudaSuccess;
        int current;
        auto status = cudaGetDevice(&current);
        if(status != cudaSuccess) return status;
        release();
        stream = value;
        borrowed = true;
        device = current;
        return cudaSuccess;
    }
    cudaError_t ensure() {
        int current;
        auto status = cudaGetDevice(&current);
        if(status != cudaSuccess) return status;
        if(!borrowed && (!stream || current != device)) {
            release();
            status = cudaStreamCreate(&stream);
            if(status != cudaSuccess) return status;
            device = current;
        }
        return cudaSuccess;
    }
    cudaStream_t get() const { return stream; }
};

inline std::shared_ptr<domains::pressio_domain> cuda_domain(cudaStream_t stream) {
    auto domain = domain_plugins().build("cudamalloc");
    // This is the exact handle type accepted by the built-in CUDA domain.
    domain->set_options({{"pressio:cuda_stream", std::any(stream)}});
    return domain;
}
}
#endif
