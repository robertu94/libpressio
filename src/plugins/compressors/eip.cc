#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <cuda_runtime.h>
#if __has_include(<eip.h>)
#include <eip.h>
#elif __has_include(<cusz/include/eip.h>)
#include <cusz/include/eip.h>
#else
#error "EIP header eip.h not found"
#endif
#include "std_compat/memory.h"
#include "libpressio_ext/cpp/compressor.h"
#include "libpressio_ext/cpp/data.h"
#include "libpressio_ext/cpp/options.h"
#include "libpressio_ext/cpp/pressio.h"
#include "libpressio_ext/cpp/domain_manager.h"
#include "../cuda_helpers.h"

namespace libpressio { namespace compressors { namespace eip_ns {

class eip_compressor_plugin : public libpressio_compressor_plugin {
  using context = std::unique_ptr<eip_ctx, decltype(&eip_free)>;
  struct cache {
    context encoder{nullptr, eip_free}, decoder{nullptr, eip_free};
    std::vector<size_t> dims;
    eip_tile tile = EIP_TILE_1Ki;
    eip_header header{};
    int device = -1;
    cudaStream_t stream = nullptr;
    cache() = default;
    // Cloning copies options, never live contexts or GPU allocations.
    cache(cache const&) {}
    cache& operator=(cache const&) {
      encoder.reset(); decoder.reset(); dims.clear(); device = -1; stream = nullptr;
      return *this;
    }
  };
  cuda_stream_helper stream;
  cache cached;
  // Release staged inputs before destroying the contexts and stream.
  cuda_pending_inputs pending_inputs;

  int prepare_cache() {
    int device;
    if(int rc = check_cuda(cudaGetDevice(&device))) return rc;
    if(int rc = check_cuda(stream.ensure())) return rc;
    auto handle = stream.get();
    if(cached.device != device || cached.stream != handle) {
      cached = cache{};
      cached.device = device;
      cached.stream = handle;
    }
    return 0;
  }

  int check_eip(int status, const char* operation) {
    if(status == EIP_SUCCESS) return 0;
    return set_error(status, std::string(operation) + " failed (EIP error " + std::to_string(status) + ")");
  }

  int check_cuda(cudaError_t status) {
    if(status == cudaSuccess) return 0;
    return set_error(1, cudaGetErrorString(status));
  }

public:
  pressio_options get_options_impl() const override {
    pressio_options options;
    set(options, "pressio:abs", bound);
    set(options, "eip:preset", preset);
    set(options, "eip:tile", tile);
    set(options, "eip:decode", decode_mode);
    set_type(options, "eip:reset", pressio_option_int32_type);
    set(options, "pressio:cuda_stream", static_cast<void*>(const_cast<cudaStream_t*>(&stream.stream)));
    return options;
  }

  pressio_options get_configuration_impl() const override {
    pressio_options options;
    set(options, "pressio:thread_safe", pressio_thread_safety_multiple);
    set(options, "pressio:stability", "experimental");
    set(options, "eip:preset", std::vector<std::string>{"a", "b"});
    set(options, "eip:tile", std::vector<std::string>{"1Ki", "2Ki"});
    set(options, "eip:decode", std::vector<std::string>{"cpu", "gpu"});
    std::vector<pressio_configurable const*> children;
    std::vector<std::string> error_options{"pressio:abs"};
    set(options, "predictors:error_dependent", get_accumulate_configuration("predictors:error_dependent", children, error_options));
    set(options, "predictors:error_agnostic", get_accumulate_configuration("predictors:error_agnostic", children, {}));
    set(options, "predictors:runtime", get_accumulate_configuration("predictors:runtime", children, error_options));
    set(options, "pressio:highlevel", error_options);
    return options;
  }

  pressio_options get_documentation_impl() const override {
    pressio_options options;
    set(options, "pressio:description", "EIP GPU compression for single-precision data using the public EIP C API");
    set(options, "pressio:abs", "absolute error bound");
    set(options, "eip:preset", "encoder preset: a (v3+v1) or b (v7, default)");
    set(options, "eip:tile", "3D tile size: 1Ki or 2Ki; applies on the next compress");
    set(options, "eip:decode", "decompress path: cpu or gpu (default)");
    set(options, "eip:reset", "write-only trigger: set to 1 to reset the reused encoder");
    set(options, "pressio:cuda_stream", "Pointer to borrowed cudaStream_t. Device output is asynchronous; caller must synchronize before host/cross-stream access and keep inputs, outputs, stream and compressor alive until completion. Without this option, a private stream is reused.");
    return options;
  }

  int set_options_impl(pressio_options const& options) override {
    double candidate = bound;
    get(options, "pressio:abs", &candidate);
    if(!std::isfinite(candidate) || candidate <= 0)
      return set_error(1, "error bound must be finite and positive");
    auto next_preset = preset, next_tile = tile, next_decode = decode_mode;
    get(options, "eip:preset", &next_preset);
    get(options, "eip:tile", &next_tile);
    get(options, "eip:decode", &next_decode);
    if(next_preset != "a" && next_preset != "b") return set_error(3, "eip:preset must be a or b");
    if(next_tile != "1Ki" && next_tile != "2Ki") return set_error(3, "eip:tile must be 1Ki or 2Ki");
    if(next_decode != "cpu" && next_decode != "gpu") return set_error(3, "eip:decode must be cpu or gpu");
    bound = candidate;
    preset = next_preset;
    tile = next_tile;
    decode_mode = next_decode;
    void* value = nullptr;
    if(get(options, "pressio:cuda_stream", &value) == pressio_options_key_set) {
      if(!value) return set_error(1, "pressio:cuda_stream requires a pointer to cudaStream_t");
      if(!*static_cast<cudaStream_t*>(value)) return set_error(1, "EIP requires a non-default CUDA stream");
      cached = cache{};
      if(int rc = check_cuda(stream.reset(*static_cast<cudaStream_t*>(value)))) return rc;
    }
    int32_t do_reset = 0;
    if(get(options, "eip:reset", &do_reset) == pressio_options_key_set && do_reset && cached.encoder)
      return check_eip(eip_compress_reset(cached.encoder.get()), "eip_compress_reset");
    return 0;
  }

  int compress_impl(const pressio_data* real_input, pressio_data* output) override {
    try {
      if(real_input->dtype() != pressio_float_dtype) return set_error(1, "EIP supports only float data");
      if(real_input->num_elements() == 0) return set_error(1, "empty input");
      auto dims = real_input->normalized_dims(3, 1);
      for(auto dim : dims)
        if(dim > std::numeric_limits<uint32_t>::max()) return set_error(1, "EIP dimension exceeds uint32_t");
      if(int rc = prepare_cache()) return rc;
      auto input = domain_manager().make_readable(cuda_domain(stream.get()), *real_input);
      auto tile_variant = tile == "2Ki" ? EIP_TILE_2Ki : EIP_TILE_1Ki;
      if(!cached.encoder || cached.dims != dims || cached.tile != tile_variant) {
        cached.encoder.reset(eip_compress_init_float(dims[0], dims[1], dims[2], tile_variant, stream.get()));
        cached.dims = dims;
        cached.tile = tile_variant;
        if(int rc = check_cuda(cuda_order_context_initialization(stream.get()))) return rc;
      }
      auto& comp = cached.encoder;
      if(!comp) return check_eip(eip_last_error(), "eip_compress_init_float");
      if(int rc = check_eip(eip_set_preset(comp.get(), preset[0]), "eip_set_preset")) return rc;
      if(int rc = check_eip(eip_compress_reset(comp.get()), "eip_compress_reset")) {
        comp.reset();
        return rc;
      }
      eip_header header{};
      void* archive = nullptr;
      size_t bytes = 0;
      if(int rc = check_eip(eip_compress_process_float(comp.get(), bound,
          static_cast<float*>(input.data()), input.num_elements(), std::numeric_limits<size_t>::max(),
          &header, &archive, &bytes), "eip_compress_process_float")) return rc;
      // The archive belongs to comp. Copy it before the next reset/reuse.
      *output = pressio_data::owning(pressio_byte_dtype, {bytes});
      return check_cuda(domains::cuda_copy_status(output->data(), archive, bytes, cudaMemcpyDeviceToHost, stream.get()));
    } catch(std::exception const& ex) {
      cached.encoder.reset();
      return set_error(1, ex.what());
    }
  }

  int decompress_impl(const pressio_data* real_input, pressio_data* output) override {
    try {
      if(int rc = check_cuda(pending_inputs.reap())) return rc;
      if(output->dtype() != pressio_float_dtype) return set_error(1, "EIP supports only float data");
      if(real_input->size_in_bytes() < sizeof(eip_header)) return set_error(1, "truncated EIP header");
      // Stage only the header on the host, not the entire device archive.
      if(int rc = prepare_cache()) return rc;
      auto header_view = pressio_data::nonowning(pressio_byte_dtype, real_input->data(),
          {sizeof(eip_header)}, real_input->domain()->domain_id());
      header_view.domain()->set_options({{"pressio:cuda_stream", std::any(stream.get())}});
      auto header_input = domain_manager().make_readable(domain_plugins().build("malloc"), header_view);
      eip_header header{};
      memcpy(&header, header_input.data(), sizeof(header));
      auto dims = output->normalized_dims(3, 1);
      if(header.dtype != F4 || header.len.x != dims[0] || header.len.y != dims[1] || header.len.z != dims[2])
        return set_error(1, "output type or dimensions do not match EIP archive");
      if(header.entry[EIPHEADER_END] > real_input->size_in_bytes() || header.entry[EIPHEADER_END] < sizeof(header))
        return set_error(1, "invalid EIP archive size");
      // Reset does not update the header retained by EIP. Even a new error
      // bound or compressed length requires a new decoder with this C API.
      if(!cached.decoder || memcmp(&cached.header, &header, sizeof(header)) != 0) {
        cached.decoder.reset(eip_decompress_init_float(&header, stream.get()));
        cached.header = header;
        if(int rc = check_cuda(cuda_order_context_initialization(stream.get()))) return rc;
      }
      auto& comp = cached.decoder;
      if(!comp) return check_eip(eip_last_error(), "eip_decompress_init_float");
      if(int rc = check_eip(eip_decompress_reset(comp.get()), "eip_decompress_reset")) {
        comp.reset();
        return rc;
      }
      if(decode_mode == "cpu") {
        auto archive_view = pressio_data::nonowning(*real_input);
        archive_view.domain()->set_options({{"pressio:cuda_stream", std::any(stream.get())}});
        auto cpu_input = domain_manager().make_readable(domain_plugins().build("malloc"), archive_view);
        *output = domain_manager().make_writeable(domain_plugins().build("malloc"), std::move(*output));
        return check_eip(eip_decompress_process_float_cpu(comp.get(), cpu_input.data(),
            cpu_input.size_in_bytes(), static_cast<float*>(output->data())), "eip_decompress_process_float_cpu");
      }
      auto gpu_input = domain_manager().make_readable(cuda_domain(stream.get()), *real_input);
      *output = domain_manager().make_writeable(cuda_domain(stream.get()), std::move(*output));
      int status = eip_decompress_process_float(comp.get(), gpu_input.data(),
          gpu_input.size_in_bytes(), static_cast<float*>(output->data()));
      if(int rc = check_cuda(pending_inputs.retain(std::move(gpu_input), stream.get()))) return rc;
      output->domain()->set_options({{"pressio:cuda_stream", std::any(stream.get())}});
      if(int rc = check_eip(status, "eip_decompress_process_float")) return rc;
      return 0;
    } catch(std::exception const& ex) {
      cached.decoder.reset();
      return set_error(1, ex.what());
    }
  }

  int major_version() const override { return 0; }
  int minor_version() const override { return 0; }
  int patch_version() const override { return 2; }
  const char* version() const override { return "0.0.2"; }
  const char* prefix() const override { return "eip"; }
  pressio_options get_metrics_results_impl() const override { return {}; }
  std::shared_ptr<libpressio_compressor_plugin> clone() override {
    return compat::make_unique<eip_compressor_plugin>(*this);
  }

private:
  double bound = 1e-4;
  std::string preset = "b";
  std::string tile = "1Ki";
  // Preserve the stream-aware GPU output contract; CPU decoding is opt-in.
  std::string decode_mode = "gpu";
};

pressio_register registration(compressor_plugins(), "eip", []() {
  return compat::make_unique<eip_compressor_plugin>();
});

} } }
