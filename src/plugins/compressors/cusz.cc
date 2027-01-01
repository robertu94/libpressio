#define PSZ_USE_CUDA 1

#include <set>
#include <cmath>
#include <cstring>
#include <memory>
#include <type_traits>
#include "std_compat/memory.h"
#include "libpressio_ext/cpp/compressor.h"
#include "libpressio_ext/cpp/data.h"
#include "libpressio_ext/cpp/options.h"
#include "libpressio_ext/cpp/pressio.h"
#include "libpressio_ext/cpp/domain_manager.h"
#if __has_include(<cusz.h>)
#include <cusz.h>
#elif __has_include(<cusz/include/cusz.h>)
#include <cusz/include/cusz.h>
#else
#error "cuSZ header cusz.h not found"
#endif
#include <cusz/type.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cusz/cusz_version.h>
#include "../cuda_helpers.h"

namespace libpressio { namespace compressors { namespace cusz_ns {

    const std::map<std::string, decltype(Rel)> bounds {
        {"abs", Abs},
            {"rel", Rel},
    };
    const std::map<std::string, decltype(NVGPU)> devices {
        {"cuda",NVGPU},
    };
    const std::map<std::string, decltype(Abs)> cuszmode {
        {"abs", Abs},
            {"rel", Rel},
    };
    const std::map<std::string, decltype(Lorenzo)> predictors {
        {"lorenzo", Lorenzo},
            {"spline", SplineY25},
            {"spline_y24", SplineY24},
            {"lorenzo_zigzag", LorenzoZigZag},
    };

    struct stream_helper {
        stream_helper() {
            status = cudaStreamCreate(&stream);
        }
        ~stream_helper() {
            if(cleanup) {
                cudaStreamDestroy(stream);
            }
        }
        stream_helper(stream_helper const& rhs): cleanup(rhs.cleanup) {
            if(cleanup) status = cudaStreamCreate(&stream);
            else stream = rhs.stream;
        }
        stream_helper& operator=(stream_helper const& rhs) {
            if(this == &rhs) return *this;
            if(cleanup) cudaStreamDestroy(stream);
            cudaStreamCreate(&stream);
            cleanup = true;
            return *this;
        }
        stream_helper& operator=(stream_helper&& rhs) {
            if(this == &rhs) return *this;
            if(cleanup) cudaStreamDestroy(stream);
            cleanup = rhs.cleanup;
            rhs.cleanup=false;
            stream = rhs.stream;
            return *this;
        }
        void reset(cudaStream_t& new_stream) {
            if(stream == new_stream) return;
            if(cleanup) cudaStreamDestroy(stream);
            stream = new_stream;
            cleanup = false; // The caller owns an explicitly supplied stream.
        }
        stream_helper(stream_helper&& rhs): stream(rhs.stream), cleanup(rhs.cleanup) {
            rhs.cleanup=false;
        }
        cudaStream_t& operator* (){
            return stream;
        }
        cudaStream_t* get() const {
            return const_cast<cudaStream_t*>(&stream);
        }
        cudaStream_t stream = nullptr;
        cudaError_t status = cudaSuccess;
        bool cleanup = true;
    };

template <class T>
std::vector<std::string> to_keys(std::map<std::string, T> const& map) {
    std::set<std::string> s;
    for (auto const& i : map) {
        s.emplace(i.first);
    }
    return std::vector<std::string>(s.begin(), s.end());
}

class cusz_compressor_plugin : public libpressio_compressor_plugin {
  using context = std::unique_ptr<psz_ctx, decltype(&psz_free)>;
  struct cache {
    context encoder{nullptr, psz_free}, decoder{nullptr, psz_free};
    std::vector<size_t> dims;
    psz_dtype dtype = F4;
    bool three_stage = false;
    psz_header header{};
    int device = -1;
    cudaStream_t stream = nullptr;
    cache() = default;
    cache(cache const&) {} // Clones must not share mutable GPU state.
    cache& operator=(cache const&) {
      encoder.reset(); decoder.reset(); dims.clear(); device = -1; stream = nullptr;
      return *this;
    }
  };
public:
  struct pressio_options get_options_impl() const override
  {
    struct pressio_options options;
    if(eb_mode == "abs") {
      set(options, "pressio:abs", err_bnd);
    } else {
      set_type(options, "pressio:abs", pressio_option_double_type);
    }

    if(eb_mode == "rel") {
      set(options, "pressio:rel", err_bnd);
    } else {
      set_type(options, "pressio:rel", pressio_option_double_type);
    }

    set(options, "cusz:mode_str", eb_mode);
    set(options, "cusz:bound", err_bnd);
    set(options, "cusz:coarse_pardeg", coarse_pardeg);
    set(options, "cusz:booklen", booklen);
    set(options, "cusz:radius", radius);
    set(options, "cusz:max_outlier_percent", max_outlier_percent);
    set(options, "cusz:device", device);
    set(options, "cusz:predictor", predictor);
    set(options, "cusz:predictor_type", predictor_type);
    set(options, "cusz:histogram_type", histogram_type);
    set(options, "cusz:codec1_type", codec1_type);
    set(options, "cusz:codec2_type", codec2_type);
    set_type(options, "cusz:reset", pressio_option_int32_type);
    set(options, "pressio:cuda_stream", static_cast<void*>(stream.get()));
    set(options, "cusz:cuda_stream", static_cast<void*>(stream.get()));

    return options;
  }

  struct pressio_options get_configuration_impl() const override
  {
    struct pressio_options options;
    set(options, "cusz:mode_str", to_keys(bounds));
    set(options, "cusz:device", to_keys(devices));
    set(options, "cusz:predictor", to_keys(predictors));
    set(options, "cusz:predictor_type", std::vector<std::string>{"lrz", "lrz-zz", "spl-y25", "spl-y24"});
    set(options, "cusz:histogram_type", std::vector<std::string>{"generic", "sparse", "null"});
    set(options, "cusz:codec1_type", std::vector<std::string>{"hf-rev2", "hfr-v2", "hfr-v4", "hfr-pbkc", "hfr-pbkgo", "lc-tcms", "lc-drh", "lc-bitr", "lc-rtr", "fzg"});
    set(options, "cusz:codec2_type", std::vector<std::string>{"none", "lc-bitr", "lc-rtr"});
    set(options, "pressio:thread_safe", pressio_thread_safety_multiple);
    set(options, "pressio:stability", "experimental");
    
    std::vector<pressio_configurable const*> invalidation_children {}; 
    set(options, "pressio:highlevel", get_accumulate_configuration("pressio:highlevel", invalidation_children, std::vector<std::string>{"pressio:abs", "pressio:rel"}));
    std::vector<std::string> error_invalidations {"cusz:mode_str", "cusz:bound",  "cusz:radius", "cusz:max_outlier_percent", "cusz:predictor", "pressio:abs", "pressio:rel"}; 
    std::vector<std::string> invalidations {"cusz:mode_str", "cusz:bound", "cusz:coarse_pardeg", "cusz:booklen", "cusz:radius", "cusz:max_outlier_percent", "cusz:predictor", "pressio:abs", "pressio:rel"}; 
    std::vector<std::string> runtime_invalidations {"cusz:mode_str", "cusz:bound", "cusz:coarse_pardeg", "cusz:booklen", "cusz:radius", "cusz:max_outlier_percent", "cusz:device", "cusz:predictor", "pressio:abs", "pressio:rel"}; 
    
    set(options, "predictors:error_dependent", get_accumulate_configuration("predictors:error_dependent", invalidation_children, error_invalidations));
    set(options, "predictors:error_agnostic", get_accumulate_configuration("predictors:error_agnostic", invalidation_children, invalidations));
    set(options, "predictors:runtime", get_accumulate_configuration("predictors:runtime", invalidation_children, runtime_invalidations));

    return options;
  }

  struct pressio_options get_documentation_impl() const override
  {
    struct pressio_options options;
    set(options, "pressio:description", R"(A GPU based implementation of SZ for Nvidia GPUs)");
    set(options, "cusz:mode_str", "error bound mode");
    set(options, "cusz:bound", "bound of the error bound");
    set(options, "cusz:coarse_pardeg", "paralellism degree for the huffman encoding stage");
    set(options, "cusz:booklen", "huffman encoding booklength");
    set(options, "cusz:radius", "quantizer radius");
    set(options, "cusz:max_outlier_percent", "max outlier percent");
    set(options, "cusz:device", "execucution device");
    set(options, "cusz:predictor", "predictor style");
    set(options, "cusz:predictor_type", "predictor style (alias of cusz:predictor using cuSZ names)");
    set(options, "cusz:histogram_type", "pipeline histogram stage");
    set(options, "cusz:codec1_type", "first compression codec");
    set(options, "cusz:codec2_type", "second compression codec");
    set(options, "cusz:reset", "write-only trigger: set to 1 to reset reused encoder and decoder contexts");
    set(options, "cusz:cuda_stream", "Pointer to borrowed cudaStream_t. Caller must keep device buffers, compressor and stream alive until completion and synchronize before host/cross-stream access.");
    set(options, "pressio:cuda_stream", "Pointer to borrowed cudaStream_t. Caller must keep device buffers, compressor and stream alive until completion and synchronize before host/cross-stream access.");
    return options;
  }


  int set_options_impl(struct pressio_options const& options) override
  {
    if(get(options, "pressio:abs", &err_bnd) == pressio_options_key_set) {
      eb_mode = "abs";
    }
    if(get(options, "pressio:rel", &err_bnd) == pressio_options_key_set) {
      eb_mode = "rel";
    }
    get(options, "cusz:mode_str", &eb_mode);
    get(options, "cusz:bound", &err_bnd);
    get(options, "cusz:coarse_pardeg", &coarse_pardeg);
    get(options, "cusz:booklen", &booklen);
    get(options, "cusz:radius", &radius);
    get(options, "cusz:max_outlier_percent", &max_outlier_percent);
    get(options, "cusz:device", &device);
    if(get(options, "cusz:predictor", &predictor) == pressio_options_key_set) {
      if(predictor == "lorenzo") predictor_type = "lrz";
      else if(predictor == "lorenzo_zigzag") predictor_type = "lrz-zz";
      else if(predictor == "spline") predictor_type = "spl-y25";
      else if(predictor == "spline_y24") predictor_type = "spl-y24";
      else return set_error(1, "unsupported predictor: " + predictor);
    }
    if(get(options, "cusz:predictor_type", &predictor_type) == pressio_options_key_set) {
      if(predictor_type == "lrz") predictor = "lorenzo";
      else if(predictor_type == "lrz-zz") predictor = "lorenzo_zigzag";
      else if(predictor_type == "spl-y25") predictor = "spline";
      else if(predictor_type == "spl-y24") predictor = "spline_y24";
      else return set_error(1, "unsupported predictor_type: " + predictor_type);
    }
    get(options, "cusz:histogram_type", &histogram_type);
    get(options, "cusz:codec1_type", &codec1_type);
    get(options, "cusz:codec2_type", &codec2_type);
  
    // arbitrary stream
    void* void_stream;
    if(get(options, "pressio:cuda_stream", &void_stream) == pressio_options_key_set) {
        if(!void_stream) return set_error(1, "pressio:cuda_stream requires a pointer to cudaStream_t");
        cudaStream_t* cuda_stream = static_cast<cudaStream_t*>(void_stream);
        stream.reset(*cuda_stream);
    }
    if(get(options, "cusz:cuda_stream", &void_stream) == pressio_options_key_set) {
        if(!void_stream) return set_error(1, "cusz:cuda_stream requires a pointer to cudaStream_t");
        cudaStream_t* cuda_stream = static_cast<cudaStream_t*>(void_stream);
        stream.reset(*cuda_stream);
    }

    int32_t do_reset = 0;
    if(get(options, "cusz:reset", &do_reset) == pressio_options_key_set && do_reset) {
      if(cached.encoder) {
        int status = psz_compress_reset(cached.encoder.get());
        if(status != PSZ_SUCCESS) return set_error(status, psz_error_string(status));
      }
      if(cached.decoder) {
        int status = psz_decompress_reset(cached.decoder.get());
        if(status != PSZ_SUCCESS) return set_error(status, psz_error_string(status));
      }
    }
    return 0;
  }

  int compress_impl(const pressio_data* input,
                    struct pressio_data* output) override {
    try{
      switch(input->dtype()) {
        case pressio_float_dtype:
          return compress_typed<float>(input, output);
        case pressio_double_dtype:
          return compress_typed<double>(input, output);
        default:
          return set_error(1, "unsupported dtype");
      }
    } catch (std::exception const&ex) {
      cached.encoder.reset();
      return set_error(2, ex.what());
    }
  }

  int decompress_impl(const pressio_data* input,
                      struct pressio_data* output) override
  {
    try{
      switch(output->dtype()) {
        case pressio_float_dtype:
          return decompress_typed<float>(input, output);
        case pressio_double_dtype:
          return decompress_typed<double>(input, output);
        default:
          return set_error(1, "unsupported dtype");
      }
    } catch (std::exception const&ex) {
      cached.decoder.reset();
      return set_error(2, ex.what());
    }
  }

  psz_predictor to_cusz_predictor_type(std::string const& s) {
      try {
        return predictors.at(s);
      } catch(std::out_of_range const& ex) {
        throw std::domain_error("unsupported predictor_type: " + s);
      }
  }

  int cuda_error(cudaError_t ec) {
    return set_error(12, cudaGetErrorString(ec));
  }

  psz_hist to_psz_hist(std::string const& s) {
    if(s == "generic") return HistGeneric;
    if(s == "sparse") return HistSp;
    if(s == "null") return HistNull;
    throw std::domain_error("unsupported histogram_type: " + s);
  }

  psz_codec to_psz_codec1(std::string const& s) {
    if(s == "hf-rev2") return HF_r2;
    if(s == "hfr-v2") return HFR;
    if(s == "hfr-v4") return HFR_V4;
    if(s == "hfr-pbkc") return HFR_PBKC;
    if(s == "hfr-pbkgo") return HFR_PBKGO;
    if(s == "lc-tcms") return LC_TCMS;
    if(s == "lc-drh") return LC_DRH;
    if(s == "lc-bitr") return LC_BITR;
    if(s == "lc-rtr") return LC_RTR;
    if(s == "fzg") return FZG;
    throw std::domain_error("unsupported codec type: " + s);
  }

  psz_codec to_psz_codec2(std::string const& s) {
    if(s == "none") return CodecNull;
    if(s == "lc-bitr") return LC_BITR;
    if(s == "lc-rtr") return LC_RTR;
    throw std::domain_error("unsupported second codec type: " + s);
  }

#define lp_check_cuda_error(call) { \
    cudaError ec = (call); \
    if(ec != cudaSuccess) \
      return cuda_error(ec);\
    } \
   \

  psz_dtype to_cuszdtype(pressio_dtype t) {
      switch(t) {
          case pressio_float_dtype:
              return F4;
          case pressio_double_dtype:
              return F8;
          case pressio_int8_dtype:
              return I1;
          case pressio_int16_dtype:
              return I2;
          case pressio_int32_dtype:
              return I4;
          case pressio_int64_dtype:
              return I8;
          case pressio_uint8_dtype:
              return U1;
          case pressio_uint16_dtype:
              return U2;
          case pressio_uint32_dtype:
              return U4;
          case pressio_uint64_dtype:
              return U8;
          default:
              throw std::runtime_error("failed to convert type");
      }
  }

  auto to_cuszmode(std::string const& mode) {
      try {
        return cuszmode.at(mode);
      } catch(std::out_of_range const& ex) {
        throw std::runtime_error("unsupported mode " + mode);
      }
  }
  auto to_device(std::string const& s) {
      try {
        return devices.at(s);
      } catch(std::out_of_range const& ex) {
        throw std::runtime_error("unsupported device " + s);
      }
  }
  bool isDevicePtr(void* ptr) const {
    cudaPointerAttributes attrs;
    cudaPointerGetAttributes(&attrs, ptr);
    return (attrs.type == cudaMemoryTypeDevice);
  }

  template<class T>
  int compress_typed(pressio_data const* real_input, pressio_data* output) {
    if(real_input->num_elements() == 0) return set_error(1, "empty input");
    if(!std::isfinite(err_bnd) || err_bnd <= 0) return set_error(1, "error bound must be finite and positive");
    if(device != "cuda") return set_error(1, "only the cuda device is supported");
    if(radius != 512 || booklen != 0 || coarse_pardeg != 0 || max_outlier_percent != 10.0f)
      return set_error(1, "this cuSZ API does not support custom radius, booklen, coarse_pardeg, or max_outlier_percent");
    to_cuszmode(eb_mode); // Validate before allocating a context.
    lp_check_cuda_error(prepare_cache());
    pressio_data input = domain_manager().make_readable(cuda_domain(*stream.get()), *real_input);
    auto const dims = input.normalized_dims(3, 1);
    T* d_uncomp = (T*)input.data();

    psz_header header{};
    psz_len3 uncomp_len = psz_len3{dims[0], dims[1], dims[2]};
    auto pred = to_cusz_predictor_type(predictor);
    psz_ppl pipeline{pred, to_psz_hist(histogram_type), to_psz_codec1(codec1_type), to_psz_codec2(codec2_type)};
    if(pred == LorenzoZigZag) pipeline = psz_ppl{pred, HistNull, FZG, pipeline.codec2};
    bool three_stage = pipeline.codec2 != CodecNull;
    if(!cached.encoder || cached.dims != dims || cached.dtype != to_cuszdtype(input.dtype()) || cached.three_stage != three_stage) {
      cached.encoder.reset(three_stage
          ? psz_compress_init_3stage(to_cuszdtype(input.dtype()), uncomp_len, *stream.get())
          : psz_compress_init(to_cuszdtype(input.dtype()), uncomp_len, *stream.get()));
      cached.dims = dims;
      cached.dtype = to_cuszdtype(input.dtype());
      cached.three_stage = three_stage;
      lp_check_cuda_error(cuda_order_context_initialization(*stream.get()));
    }
    auto& comp = cached.encoder;
    if(!comp) return set_error(1, psz_error_string(psz_last_error()));
    int reset_status = psz_compress_reset(comp.get());
    if(reset_status != PSZ_SUCCESS) {
      comp.reset();
      return set_error(reset_status, psz_error_string(reset_status));
    }
    double abs_bound = err_bnd;
    if(eb_mode == "rel") {
      psz_data_summary summary;
      if constexpr(std::is_same<T, float>::value)
        summary = psz_compress_extrema_float(comp.get(), d_uncomp);
      else
        summary = psz_compress_extrema_double(comp.get(), d_uncomp);
      if(psz_last_error() != PSZ_SUCCESS) return set_error(1, psz_error_string(psz_last_error()));
      abs_bound *= summary.rng;
      // A constant field still needs a positive quantization step.
      if(summary.rng == 0) abs_bound = err_bnd;
    }
    int status;
    if constexpr(std::is_same<T, float>::value)
      status = psz_compress_process_float(comp.get(), pipeline, abs_bound, d_uncomp);
    else
      status = psz_compress_process_double(comp.get(), pipeline, abs_bound, d_uncomp);
    if(status != PSZ_SUCCESS) return set_error(status, psz_error_string(status));
    uint8_t* ptr_compressed = nullptr;
    size_t compressed_len = 0;
    status = psz_compress_archive(comp.get(), &header, &ptr_compressed, &compressed_len);
    if(status != PSZ_SUCCESS) return set_error(status, psz_error_string(status));
    // cuSZ writes the archive header on the legacy default stream, even when
    // its context uses a borrowed nonblocking stream. Order that write before
    // copying the archive; synchronizing only our stream cannot cover it.
    lp_check_cuda_error(cuda_order_context_initialization(*stream.get()));
    // The archive is context-owned: copy it, never adopt or free its pointer.
    *output = pressio_data::owning(pressio_byte_dtype, {compressed_len});
    lp_check_cuda_error(domains::cuda_copy_status(output->data(), ptr_compressed, compressed_len, cudaMemcpyDeviceToHost, *stream.get()));

    return 0;
  }

  template<class T>
  int decompress_typed(pressio_data const* real_input, pressio_data* output) {
    lp_check_cuda_error(pending_inputs.reap());
    lp_check_cuda_error(prepare_cache());
    auto archive_view = pressio_data::nonowning(*real_input);
    archive_view.domain()->set_options({{"pressio:cuda_stream", std::any(*stream.get())}});
    pressio_data cpu_input = domain_manager().make_readable(domain_plugins().build("malloc"), archive_view);
    if(cpu_input.size_in_bytes() < sizeof(psz_header)) return set_error(1, "truncated cuSZ header");
    psz_header header{};
    memcpy(&header, cpu_input.data(), sizeof(header));
    auto comp_len = pszheader_compressed_bytes(&header);
    auto dims = output->normalized_dims(3, 1);
    if(header.dtype != to_cuszdtype(output->dtype()) || header.len.x != dims[0] ||
        header.len.y != dims[1] || header.len.z != dims[2])
      return set_error(1, "output type or dimensions do not match cuSZ archive");
    if(comp_len < sizeof(header) || comp_len > cpu_input.size_in_bytes())
      return set_error(1, "invalid cuSZ archive size");
    *output = domain_manager().make_writeable(cuda_domain(*stream.get()), std::move(*output));
    T* d_decomp = static_cast<T*>(output->data());
    pressio_data gpu_input = domain_manager().make_readable(cuda_domain(*stream.get()), *real_input);
    uint8_t* ptr_compressed = (uint8_t*)gpu_input.data();

    lp_check_cuda_error(prepare_cache());
    // The public reset API leaves the context's header unchanged. Reuse only
    // when every header field (including bounds, lengths and pipeline) matches.
    if(!cached.decoder || memcmp(&cached.header, &header, sizeof(header)) != 0) {
      cached.decoder.reset(psz_decompress_init(&header, *stream.get()));
      memcpy(&cached.header, &header, sizeof(header));
      lp_check_cuda_error(cuda_order_context_initialization(*stream.get()));
    }
    auto& comp = cached.decoder;
    if(!comp) return set_error(1, psz_error_string(psz_last_error()));
    int reset_status = psz_decompress_reset(comp.get());
    if(reset_status != PSZ_SUCCESS) {
      comp.reset();
      return set_error(reset_status, psz_error_string(reset_status));
    }
    int status;
    if constexpr(std::is_same<T, float>::value)
      status = psz_decompress_process_float(comp.get(), ptr_compressed, comp_len, d_decomp);
    else
      status = psz_decompress_process_double(comp.get(), ptr_compressed, comp_len, d_decomp);
    lp_check_cuda_error(pending_inputs.retain(std::move(gpu_input), *stream.get()));
    output->domain()->set_options({{"pressio:cuda_stream", std::any(*stream.get())}});
    if(status != PSZ_SUCCESS) return set_error(status, psz_error_string(status));
    return 0;
  }


  int major_version() const override { return CUSZ_MAJOR_VERSION; }
  int minor_version() const override { return CUSZ_MINOR_VERSION; }
  int patch_version() const override { return CUSZ_PATCH_VERSION; }
  const char* version() const override { return "0.0.1"; }
  const char* prefix() const override { return "cusz"; }

  pressio_options get_metrics_results_impl() const override {
    pressio_options metrics;
    return metrics;
  }

  std::shared_ptr<libpressio_compressor_plugin> clone() override
  {
    return compat::make_unique<cusz_compressor_plugin>(*this);
  }

  stream_helper stream; 
  // Destroy contexts before their stream (reverse member destruction order).
  cache cached;
  cuda_pending_inputs pending_inputs;

  cudaError_t prepare_cache() {
    if(stream.status != cudaSuccess) return stream.status;
    int device;
    auto status = cudaGetDevice(&device);
    if(status != cudaSuccess) return status;
    if(cached.device != device || cached.stream != *stream.get()) {
      cached = cache{};
      cached.device = device;
      cached.stream = *stream.get();
    }
    return cudaSuccess;
  }

  double err_bnd = 1e-5;
  std::string eb_mode = "abs";
  std::string predictor = "lorenzo";
  std::string predictor_type = "lrz";
  std::string histogram_type = "generic";
  std::string codec1_type = "hfr-pbkc";
  std::string codec2_type = "none";
  std::string device = "cuda";
  float max_outlier_percent = 10.0;
  int32_t radius = 512;
  int32_t booklen = 0;
  int32_t coarse_pardeg  = 0;

};

pressio_register registration(compressor_plugins(), "cusz", []() {
  return compat::make_unique<cusz_compressor_plugin>();
});

} }
}
