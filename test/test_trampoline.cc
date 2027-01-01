#include <gtest/gtest.h>
#include "libpressio.h"
#include "libpressio_ext/cpp/options.h"

namespace {
struct state {
  int compressions = 0;
};

pressio_options* configuration(void const*) {
  auto* options = new pressio_options;
  options->set("trampoline_test:configuration", 42);
  return options;
}
pressio_options* documentation(void const*) {
  auto* options = new pressio_options;
  options->set("trampoline_test:documentation", "callback documentation");
  return options;
}
pressio_options* options(void const*) { return new pressio_options; }
int set_options(void*, pressio_options const*) { return 0; }
int compress(void* auxiliary, pressio_data const*, pressio_data*) {
  ++static_cast<state*>(auxiliary)->compressions;
  return 0;
}
int compress_many(void* auxiliary, pressio_data const* const*, size_t,
                  pressio_data**, size_t) {
  ++static_cast<state*>(auxiliary)->compressions;
  return 0;
}
pressio_options* results(void const* auxiliary) {
  auto* result = new pressio_options;
  result->set("trampoline_test:compressions", static_cast<state const*>(auxiliary)->compressions);
  return result;
}
int error_code(void const*) { return 0; }
char const* error_msg(void const*) { return ""; }
void* clone(void const* auxiliary) { return new state(*static_cast<state const*>(auxiliary)); }
void release(void* auxiliary) { delete static_cast<state*>(auxiliary); }

bool register_compressor(pressio* library, state* auxiliary) {
  return pressio_register_compressor(library, auxiliary, configuration, documentation,
      options, set_options, set_options, compress, compress, compress_many, compress_many,
      1, 2, 3, 4, "1.2.3", "trampoline_test", results, error_code, error_msg, clone, release);
}

TEST(Trampoline, CompressorCallbacksAndCloning) {
  auto* library = pressio_instance();
  static state prototype;
  ASSERT_TRUE(register_compressor(library, &prototype));
  EXPECT_FALSE(register_compressor(library, &prototype));
  auto* compressor = pressio_get_compressor(library, "trampoline_test");
  ASSERT_NE(compressor, nullptr);
  auto* config = pressio_compressor_get_configuration(compressor);
  int value = 0;
  EXPECT_EQ(config->get("trampoline_test:configuration", &value), pressio_options_key_set);
  EXPECT_EQ(value, 42);
  pressio_options_free(config);
  auto* docs = pressio_compressor_get_documentation(compressor);
  std::string text;
  EXPECT_EQ(docs->get("trampoline_test:documentation", &text), pressio_options_key_set);
  EXPECT_EQ(text, "callback documentation");
  pressio_options_free(docs);
  auto* input = pressio_data_new_empty(pressio_byte_dtype, 0, nullptr);
  auto* output = pressio_data_new_empty(pressio_byte_dtype, 0, nullptr);
  EXPECT_EQ(pressio_compressor_compress(compressor, input, output), 0);
  auto* copy = pressio_compressor_clone(compressor);
  ASSERT_NE(copy, nullptr);
  EXPECT_EQ(pressio_compressor_compress(copy, input, output), 0);
  auto* metrics = pressio_compressor_get_metrics_results(compressor);
  EXPECT_EQ(metrics->get("trampoline_test:compressions", &value), pressio_options_key_set);
  EXPECT_EQ(value, 1);
  pressio_options_free(metrics);
  metrics = pressio_compressor_get_metrics_results(copy);
  EXPECT_EQ(metrics->get("trampoline_test:compressions", &value), pressio_options_key_set);
  EXPECT_EQ(value, 2);
  pressio_options_free(metrics);
  pressio_data_free(input);
  pressio_data_free(output);
  pressio_compressor_release(copy);
  pressio_compressor_release(compressor);
  pressio_release(library);
}

int begin(void*) { return 0; }
int end_options(void*, pressio_options const*) { return 0; }
int end_check(void*, pressio_options const*, int) { return 0; }
int begin_data(void* auxiliary, pressio_data const*, pressio_data const*) {
  ++static_cast<state*>(auxiliary)->compressions;
  return 0;
}
int end_data(void*, pressio_data const*, pressio_data const*, int) { return 0; }
int begin_many(void*, pressio_data const* const*, size_t,
               pressio_data const* const*, size_t) { return 0; }
int end_many(void*, pressio_data const* const*, size_t,
             pressio_data const* const*, size_t, int) { return 0; }
int segment(void*, pressio_data const*, char const*) { return 0; }

bool register_metric(pressio* library, state* auxiliary) {
  return pressio_register_metric(library, auxiliary, configuration, documentation,
      options, set_options, set_options, end_check, begin, end_options,
      begin, end_options, begin, end_options, set_options, end_check,
      begin_data, end_data, begin_data, end_data, begin_many, end_many,
      begin_many, end_many, segment, "trampoline_metric_test", results,
      error_code, error_msg, clone, release);
}

TEST(Trampoline, MetricCallbacks) {
  auto* library = pressio_instance();
  static state prototype;
  ASSERT_TRUE(register_metric(library, &prototype));
  EXPECT_FALSE(register_metric(library, &prototype));
  char const* names[] = {"trampoline_metric_test"};
  auto* metric = pressio_new_metrics(library, names, 1);
  ASSERT_NE(metric, nullptr);
  auto* compressor = pressio_get_compressor(library, "noop");
  ASSERT_NE(compressor, nullptr);
  pressio_compressor_set_metrics(compressor, metric);
  auto* input = pressio_data_new_empty(pressio_byte_dtype, 0, nullptr);
  auto* output = pressio_data_new_empty(pressio_byte_dtype, 0, nullptr);
  EXPECT_EQ(pressio_compressor_compress(compressor, input, output), 0);
  auto* metrics = pressio_compressor_get_metrics_results(compressor);
  int value = 0;
  EXPECT_EQ(metrics->get("trampoline_test:compressions", &value), pressio_options_key_set);
  EXPECT_EQ(value, 1);
  pressio_options_free(metrics);
  pressio_data_free(input);
  pressio_data_free(output);
  pressio_metrics_free(metric);
  pressio_compressor_release(compressor);
  pressio_release(library);
}
}
