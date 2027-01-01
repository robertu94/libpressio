#include <libpressio_ext/cpp/compressor.h>
#include <libpressio_ext/cpp/pressio.h>
#include <libpressio_ext/cpp/domain_manager.h>
#include <std_compat/memory.h>
#include <sstream>
#include <cmath>

namespace libpressio { namespace compressors { namespace log_transform_ns {

struct log_encoder {
  template <class T>
  typename std::enable_if<!std::is_same<T, bool>::value,pressio_data>::type
  operator()(T const* begin, T const* end) {
    pressio_data d = pressio_data::owning(pressio_dtype_from_type<T>(), {static_cast<size_t>(end - begin)});
    T* ptr = static_cast<T*>(d.data());

    const size_t len = end-begin;
    for (size_t i = 0; i < len; ++i) {
      ptr[i] = log(begin[i]);
    }

    return d;
  }
  pressio_data
  operator()(bool const* , bool const* ) {
      throw std::runtime_error("unsupported dtype bool");
  }
};

struct log_decoder {
  template <class T>
  typename std::enable_if<!std::is_same<T, bool>::value,pressio_data>::type
  operator()(T const* begin, T const* end) {
    pressio_data d = pressio_data::owning(pressio_dtype_from_type<T>(), {static_cast<size_t>(end - begin)});
    T* ptr = static_cast<T*>(d.data());

    const size_t len = end-begin;
    for (size_t i = 0; i < len; ++i) {
      ptr[i] = exp(begin[i]);
    }

    return d;
  }
  pressio_data
  operator()(bool const* , bool const* ) {
      throw std::runtime_error("unsupported dtype bool");
  }
};



class log_transform: public libpressio_compressor_plugin {
  pressio_options get_options_impl() const override {
    pressio_options opts;
    set_meta(opts, "log_transform:compressor", meta_id, meta);
    return opts;
  }
  pressio_options get_documentation_impl() const override {
    pressio_options opts;
    set_meta_docs(opts, "log_transform:compressor", "compressor to apply after encoding", meta);
    set(opts, "pressio:description", R"(log_transform

applies a log transform to prior to compression and experimental transform post decompression.

y[0] = log(x[0]);

)");

    return opts;
  }
  pressio_options get_configuration_impl() const override {
    pressio_options opts;
    set_meta_configuration(opts, "log_transform:compressor", compressor_plugins(), meta);
    set(opts, "pressio:thread_safe", get_threadsafe(*meta));
    set(opts, "pressio:stability", "experimental");
    
        //TODO fix the list of options for each command
        std::vector<std::string> invalidations {}; 
        std::vector<pressio_configurable const*> invalidation_children {&*meta}; 
        
        set(opts, "predictors:error_dependent", get_accumulate_configuration("predictors:error_dependent", invalidation_children, invalidations));
        set(opts, "predictors:error_agnostic", get_accumulate_configuration("predictors:error_agnostic", invalidation_children, invalidations));
        set(opts, "predictors:runtime", get_accumulate_configuration("predictors:runtime", invalidation_children, invalidations));
        set(opts, "pressio:highlevel", get_accumulate_configuration("pressio:highlevel", invalidation_children, std::vector<std::string>{"log_transform:compressor"}));

    return opts;
  }
  int set_options_impl(const pressio_options &options) override {
    get_meta(options, "log_transform:compressor", compressor_plugins(), meta_id, meta);
    return 0;
  }
  int compress_impl(const pressio_data *real_input, struct pressio_data *output) override {
    pressio_data input = domain_manager().make_readable(domain_plugins().build("malloc"), *real_input);
    auto log_encoded = pressio_data_for_each<pressio_data>(input, log_encoder{});
    return meta->compress(&log_encoded, output);
  }
  int decompress_impl(const pressio_data *input, struct pressio_data *output) override {
    int ret = meta->decompress(input, output);
    *output = domain_manager().make_readable(domain_plugins().build("malloc"), std::move(*output));
    *output = pressio_data_for_each<pressio_data>(*output, log_decoder{});
    return ret;
  }
  void set_name_impl(std::string const& new_name) override {
    if(new_name != "") {
    meta->set_name(new_name + "/" + meta->prefix());
    } else {
    meta->set_name(new_name);
    }
  }
  std::vector<std::string> children_impl() const final {
      return { meta->get_name() };
  }
  const char* prefix() const override { return "log_transform"; }
  const char* version() const override { 
    const static std::string version_str = [this]{
      std::stringstream ss;
      ss << major_version() << '.' << minor_version() << '.' << patch_version();
      return ss.str();
    }();
    return version_str.c_str();
  }
  virtual std::shared_ptr<libpressio_compressor_plugin> clone() override {
    return compat::make_unique<log_transform>(*this);
  }

  std::string meta_id = "noop";
  pressio_compressor meta = compressor_plugins().build("noop");
};

pressio_register registration(
    compressor_plugins(),
    "log_transform",
    []{
      return compat::make_unique<log_transform>();
    }
    );
} }}
