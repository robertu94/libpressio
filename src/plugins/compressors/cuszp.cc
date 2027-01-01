#include <cuSZp.h>
#include "std_compat/memory.h"
#include "libpressio_ext/cpp/compressor.h"
#include "libpressio_ext/cpp/data.h"
#include "libpressio_ext/cpp/options.h"
#include "libpressio_ext/cpp/pressio.h"
#include "libpressio_ext/cpp/domain_manager.h"
#include "../cuda_helpers.h"

namespace libpressio { namespace compressors { namespace cuszp_ns {

cuszp_type_t to_cuszp_type(pressio_data const& d) {
    switch(d.dtype()) {
        case pressio_float_dtype:
            return CUSZP_TYPE_FLOAT;
        case pressio_double_dtype:
            return CUSZP_TYPE_DOUBLE;
        default:
            throw std::runtime_error("unsupported type for cuszp");
    }
}

static std::map<std::string, cuszp_mode_t> cuSZp_MODES {
    {"plain", CUSZP_MODE_PLAIN},
    {"outlier", CUSZP_MODE_OUTLIER},
};
compat::optional<std::string> maybe_mode_str(cuszp_mode_t mode) {
    auto it = std::find_if(std::begin(cuSZp_MODES), std::end(cuSZp_MODES), [mode](auto const& i){
        return i.second == mode;
    });
    if(it != std::end(cuSZp_MODES)) {
        return {it->first};
    } else {
        return compat::nullopt;
    }
}
class cuszp_compressor_plugin : public libpressio_compressor_plugin {
  int check_cuda(cudaError_t status) {
    return status == cudaSuccess ? 0 : set_error(1, cudaGetErrorString(status));
  }
public:
  struct pressio_options get_options_impl() const override
  {
    struct pressio_options options;
    set(options, "pressio:abs", errBound);
    set(options, "pressio:cuda_stream", static_cast<void*>(const_cast<cudaStream_t*>(&stream.stream)));
    set(options, "cuszp:mode", static_cast<int32_t>(mode));
    set(options, "cuszp:mode_str", maybe_mode_str(mode));
    return options;
  }

  struct pressio_options get_configuration_impl() const override
  {
    struct pressio_options options;
    set(options, "pressio:thread_safe", pressio_thread_safety_multiple);
    set(options, "pressio:stability", "experimental");
    std::vector<std::string> modes;
    std::transform(std::begin(cuSZp_MODES), std::end(cuSZp_MODES), std::back_inserter(modes),
                   [](auto const &i) { return i.first; });
    set(options, "cuszp:mode_str", modes);

    std::vector<std::string> invalidations {"pressio:abs", "cuszp:mode_str", "cuszp:mode"}; 
    std::vector<pressio_configurable const*> invalidation_children {}; 

    set(options, "pressio:highlevel", get_accumulate_configuration("pressio:highlevel", invalidation_children, std::vector<std::string>{"pressio:abs"}));



    set(options, "predictors:error_dependent", get_accumulate_configuration("predictors:error_dependent", invalidation_children, invalidations));
    set(options, "predictors:error_agnostic", get_accumulate_configuration("predictors:error_agnostic", invalidation_children, invalidations));
    set(options, "predictors:runtime", get_accumulate_configuration("predictors:runtime", invalidation_children, invalidations));

    return options;
  }

  struct pressio_options get_documentation_impl() const override
  {
    struct pressio_options options;
    set(options, "pressio:description", R"(cuSZp is an ultra-fast and user-friendly GPU error-bounded lossy compressor for floating-point data array (both single- and double-precision). In short, cuSZp has several key features:

    1. Fusing entire compression/decompression phase into one CUDA kernel function.
    2. Efficient latency control and memory access -- targeting ultra-fast end-to-end throughput.
    3. Two encoding modes (plain or outlier modes) supported, high compression ratio for different data patterns. 
    )");
    set(options, "cuszp:mode_str", R"(the mode of the compressor it can be:

    1. plain for a plain-fixed length encoding mode that does not treat outliers specially
    2. outlier for a mode that preserves outliers

    If your dataset is sparse (consisting lots of 0s) -- plain mode will be a good choice; if your dataset exhibits non-sparse and high smoothness -- outlier mode will be a good choice.
    )");
    set(options, "cuszp:mode", "low level option to specify an undocumented mode directly");
    set(options, "pressio:cuda_stream", "Pointer to borrowed cudaStream_t. Device output is asynchronous; caller must synchronize before host/cross-stream access and keep input, output, compressor and stream alive until completion. Private streams are reused when unset.");
    return options;
  }


  int set_options_impl(struct pressio_options const& options) override
  {
    get(options, "pressio:abs", &errBound);
    void* value = nullptr;
    if(get(options, "pressio:cuda_stream", &value) == pressio_options_key_set) {
        if(!value) return set_error(1, "pressio:cuda_stream requires a pointer to cudaStream_t");
        if(int rc = check_cuda(stream.reset(*static_cast<cudaStream_t*>(value)))) return rc;
    }
    std::string mode_str;
    int32_t tmp_mode = 0;
    if(get(options, "cuszp:mode_str", &mode_str) == pressio_options_key_set) {
        if(auto it = cuSZp_MODES.find(mode_str); it !=cuSZp_MODES.end()) {
            mode = it->second;
        } else {
            set_error(1, "unknown mode_str");
        }
    } else if (get(options, "cuszp:mode", &tmp_mode) == pressio_options_key_set) {
        mode = static_cast<cuszp_mode_t>(tmp_mode);
    }
    return 0;
  }

  int compress_impl(const pressio_data* real_input,
                    struct pressio_data* output) override
  {
      try {
          if(int rc = check_cuda(pending_inputs.reap())) return rc;
          if(int rc = check_cuda(stream.ensure())) return rc;
          auto handle = stream.get();
          auto input = domain_manager().make_readable(cuda_domain(handle), *real_input);
          *output = pressio_data::owning(pressio_byte_dtype, {pressio_dtype_size(input.dtype()) *input.num_elements()}, cuda_domain(handle));
          size_t comp_size = 0;
          cuSZp_compress(input.data(), static_cast<unsigned char *>(output->data()), input.num_elements(),
                         &comp_size, static_cast<float>(errBound), to_cuszp_type(input), mode, handle);
          // The cuSZp API returns comp_size on the host before returning.
          if(int rc = check_cuda(pending_inputs.retain(std::move(input), handle))) return rc;
          output->reshape({comp_size});
      } catch(std::runtime_error const& ex)  {
          return set_error(1, ex.what());
      }
      return 0;
  }

  int decompress_impl(const pressio_data* real_input,
                      struct pressio_data* real_output) override
  {
      try {
          if(int rc = check_cuda(pending_inputs.reap())) return rc;
          if(int rc = check_cuda(stream.ensure())) return rc;
          auto handle = stream.get();
          auto input = domain_manager().make_readable(cuda_domain(handle), *real_input);
          auto output = domain_manager().make_writeable(cuda_domain(handle), std::move(*real_output));
          if(int rc = check_cuda(cudaMemsetAsync(output.data(), 0, output.size_in_bytes(), handle))) return rc;
          cuSZp_decompress(output.data(), static_cast<unsigned char*>(input.data()), output.num_elements(),
                         input.size_in_bytes(), static_cast<float>(errBound), to_cuszp_type(output), mode, handle);
          if(int rc = check_cuda(pending_inputs.retain(std::move(input), handle))) return rc;
          output.domain()->set_options({{"pressio:cuda_stream", std::any(handle)}});
          *real_output = std::move(output);
      } catch (std::runtime_error const& ex) {
          return set_error(1, ex.what());
      }
      return 0;
  }

  int major_version() const override { return 0; }
  int minor_version() const override { return 0; }
  int patch_version() const override { return 1; }
  const char* version() const override { return "2.0.0"; }
  const char* prefix() const override { return "cuszp"; }

  pressio_options get_metrics_results_impl() const override {
    return {};
  }

  std::shared_ptr<libpressio_compressor_plugin> clone() override
  {
    return compat::make_unique<cuszp_compressor_plugin>(*this);
  }

  double errBound = 1e-4;
  cuda_stream_helper stream;
  cuda_pending_inputs pending_inputs;
  cuszp_mode_t mode = CUSZP_MODE_PLAIN;
};

pressio_register registration(compressor_plugins(), "cuszp", []() {
  return compat::make_unique<cuszp_compressor_plugin>();
});

} }
}
