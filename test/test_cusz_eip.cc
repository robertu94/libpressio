#include <algorithm>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include "libpressio_ext/cpp/compressor.h"
#include "libpressio_ext/cpp/data.h"
#include "libpressio_ext/cpp/domain_manager.h"
#include "libpressio_ext/cpp/pressio.h"
#include "libpressio_ext/cpp/cuda.h"

namespace {

template<class T>
void roundtrip(const char* id, std::vector<size_t> const& dims, bool relative = false, bool device_archive = false,
    pressio_options const& extra_options = {}) {
  pressio library;
  auto compressor = library.get_compressor(id);
  if(!compressor) GTEST_SKIP() << id << " is not enabled";
  double const bound = 1e-3;
  ASSERT_EQ(compressor->set_options({{relative ? "pressio:rel" : "pressio:abs", bound}}), 0);
  ASSERT_EQ(compressor->set_options(extra_options), 0) << compressor->error_msg();
  size_t n = 1;
  for(auto dim : dims) n *= dim;
  std::vector<T> values(n);
  for(size_t i = 0; i < n; ++i) values[i] = T(3 * std::sin(i * 0.01) + 0.01 * (i % 7));
  auto input = pressio_data::nonowning(libpressio::pressio_dtype_from_type<T>(), values.data(), dims);
  pressio_data archive;
  ASSERT_EQ(compressor->compress(&input, &archive), 0) << compressor->error_msg();
  // Exercise context ownership: decode with a new instance after
  // another compression, not with buffers left over from the first operation.
  auto decoder = compressor->clone(); // Clone with a populated encoder cache.
  ASSERT_TRUE(decoder);
  ASSERT_EQ(compressor->set_options({{std::string(id) + ":reset", int32_t{1}}}), 0) << compressor->error_msg();
  pressio_data second_archive;
  ASSERT_EQ(compressor->compress(&input, &second_archive), 0) << compressor->error_msg();
  if(device_archive)
    archive = domain_manager().make_readable(libpressio::domain_plugins().build("cudamalloc"), archive);
  auto output = pressio_data::empty(libpressio::pressio_dtype_from_type<T>(), dims);
  ASSERT_EQ(decoder->decompress(&archive, &output), 0) << decoder->error_msg();
  ASSERT_EQ(decoder->decompress(&archive, &output), 0) << decoder->error_msg();
  auto host = domain_manager().make_readable(libpressio::domain_plugins().build("malloc"), output);
  auto decoded = static_cast<T*>(host.data());
  auto extrema = std::minmax_element(values.begin(), values.end());
  double const tolerance = bound * (relative ? double(*extrema.second - *extrema.first) : 1.0);
  for(size_t i = 0; i < n; ++i) ASSERT_LE(std::abs(double(decoded[i]) - values[i]), tolerance * 1.01 + 1e-6) << i;
  auto short_archive = pressio_data::nonowning(pressio_byte_dtype, archive.data(), {8}, archive.domain()->domain_id());
  EXPECT_NE(decoder->decompress(&short_archive, &output), 0);
}

class CuszEip : public ::testing::Test {
  void SetUp() override {
    int count = 0;
    if(cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "requires a CUDA GPU";
  }
};

TEST_F(CuszEip, EipFloat) {
  for(auto const& dims : std::vector<std::vector<size_t>>{{1000}, {150, 200}, {16, 24, 40}})
    roundtrip<float>("eip", dims);
}

TEST_F(CuszEip, EipFloatDeviceArchive) {
  roundtrip<float>("eip", {128, 64, 16}, false, true);
}

TEST_F(CuszEip, CuszFloat) { roundtrip<float>("cusz", {128, 64, 16}); }
TEST_F(CuszEip, CuszDouble) { roundtrip<double>("cusz", {128, 64, 16}); }
TEST_F(CuszEip, CuszRelative) { roundtrip<float>("cusz", {128, 64, 16}, true); }

TEST_F(CuszEip, EipPresetsTilesAndCpuDecode) {
  for(auto preset : {"a", "b"}) {
    SCOPED_TRACE(preset);
    roundtrip<float>("eip", {4096}, false, true,
        {{"eip:preset", preset}, {"eip:decode", "cpu"}});
  }
  for(auto tile : {"1Ki", "2Ki"}) {
    SCOPED_TRACE(tile);
    for(auto decode : {"cpu", "gpu"}) {
      SCOPED_TRACE(decode);
      roundtrip<float>("eip", {16, 24, 40}, false, false,
          {{"eip:tile", tile}, {"eip:decode", decode}});
    }
  }
}

TEST_F(CuszEip, CuszPipelineAndPredictorAlias) {
  roundtrip<float>("cusz", {128, 64, 16}, false, true,
      {{"cusz:predictor_type", "lrz"}, {"cusz:histogram_type", "generic"},
       {"cusz:codec1_type", "hf-rev2"}, {"cusz:codec2_type", "none"}});
  pressio library;
  auto compressor = library.get_compressor("cusz");
  if(!compressor) GTEST_SKIP() << "cusz is not enabled";
  ASSERT_EQ(compressor->set_options({{"cusz:predictor_type", "spl-y24"}}), 0);
  std::string predictor;
  ASSERT_EQ(compressor->get_options().get("cusz:predictor", &predictor), pressio_options_key_set);
  EXPECT_EQ(predictor, "spline_y24");
  ASSERT_EQ(compressor->set_options({{"cusz:predictor", "lorenzo"}}), 0);
  ASSERT_EQ(compressor->get_options().get("cusz:predictor_type", &predictor), pressio_options_key_set);
  EXPECT_EQ(predictor, "lrz");
}

TEST_F(CuszEip, ReuseWithChangingDataShapeTypeAndBound) {
  pressio library;
  for(auto id : {"eip", "cusz"}) {
    auto encoder = library.get_compressor(id);
    auto decoder = library.get_compressor(id);
    if(!encoder || !decoder) continue;
    ASSERT_TRUE(encoder);
    ASSERT_TRUE(decoder);
    for(size_t n : {4096, 4096, 8192, 4096}) {
      for(double bound : {1e-3, 1e-2}) {
        ASSERT_EQ(encoder->set_options({{"pressio:abs", bound}}), 0);
        for(auto dtype : {pressio_float_dtype, pressio_double_dtype}) {
          if(std::string(id) == "eip" && dtype == pressio_double_dtype) continue;
          std::vector<double> values(n);
          for(size_t i = 0; i < n; ++i) values[i] = std::sin(i * bound) + (i % 7) * bound;
          auto original = pressio_data::nonowning(pressio_double_dtype, values.data(), {n});
          auto input = original.cast(dtype);
          pressio_data archive;
          ASSERT_EQ(encoder->compress(&input, &archive), 0) << encoder->error_msg();
          auto output = pressio_data::empty(dtype, {n});
          for(int repeat = 0; repeat < 2; ++repeat) {
            ASSERT_EQ(decoder->decompress(&archive, &output), 0) << decoder->error_msg();
            auto host = domain_manager().make_readable(libpressio::domain_plugins().build("malloc"), output).cast(pressio_double_dtype);
            auto decoded = static_cast<double*>(host.data());
            for(size_t i = 0; i < n; ++i) ASSERT_LE(std::abs(decoded[i] - values[i]), bound * 1.01 + 1e-6);
          }
        }
      }
    }
  }
}

TEST_F(CuszEip, EipRejectsUnsupportedTypeAndBound) {
  pressio library;
  auto compressor = library.get_compressor("eip");
  ASSERT_TRUE(compressor);
  EXPECT_NE(compressor->set_options({{"pressio:abs", -1.0}}), 0);
  auto input = pressio_data::owning(pressio_double_dtype, {1024});
  pressio_data archive;
  EXPECT_NE(compressor->compress(&input, &archive), 0);
}

TEST_F(CuszEip, BorrowedNonblockingStream) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  {
    pressio library;
    for(auto id : {"eip", "cusz", "cuszp"}) {
      SCOPED_TRACE(id);
      auto compressor = library.get_compressor(id);
      if(!compressor) continue;
      ASSERT_EQ(compressor->set_options({{"pressio:abs", 1e-3},
          {"pressio:cuda_stream", static_cast<void*>(&stream)}}), 0);
      auto domain = libpressio::domain_plugins().build("cudamalloc");
      ASSERT_EQ(domain->set_options({{"pressio:cuda_stream", std::any(stream)}}), 0);
      auto input = pressio_data::owning(pressio_float_dtype, {4096}, domain);
      pressio_data archive;
      auto output = pressio_data::empty(pressio_float_dtype, {4096});
      for(int repeat = 0; repeat < 2; ++repeat) {
        SCOPED_TRACE(repeat);
        ASSERT_EQ(cudaMemsetAsync(input.data(), 0, input.size_in_bytes(), stream), cudaSuccess);
        ASSERT_EQ(compressor->compress(&input, &archive), 0) << compressor->error_msg();
        auto device_archive = domain_manager().make_readable(domain, archive);
        ASSERT_EQ(compressor->decompress(&device_archive, &output), 0) << compressor->error_msg();
        EXPECT_EQ(libpressio::domains::cuda_stream(*output.domain()), stream);
        auto before_chain = pressio_data::owning(pressio_float_dtype, {4096}, domain);
        ASSERT_EQ(cudaMemcpyAsync(before_chain.data(), output.data(), output.size_in_bytes(),
            cudaMemcpyDeviceToDevice, stream), cudaSuccess);
        // Consume the queued device result on the same stream, without a
        // caller-side completion barrier between decompression/compression.
        pressio_data chained_archive;
        ASSERT_EQ(compressor->compress(&output, &chained_archive), 0) << compressor->error_msg();
        auto host = domain_manager().make_readable(libpressio::domain_plugins().build("malloc"), output);
        auto snapshot = domain_manager().make_readable(libpressio::domain_plugins().build("malloc"), before_chain);
        for(size_t i = 0; i < snapshot.num_elements(); ++i)
          ASSERT_NEAR(static_cast<float*>(snapshot.data())[i], 0, 1.01e-3) << "before chaining at " << i;
        for(size_t i = 0; i < host.num_elements(); ++i)
          ASSERT_NEAR(static_cast<float*>(host.data())[i], 0, 1.01e-3) << "after chaining at " << i;
      }
      auto clone = compressor->clone();
      ASSERT_EQ(clone->decompress(&archive, &output), 0) << clone->error_msg();
      // The caller, not the decoder, supplies the completion boundary.
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      cudaStream_t default_stream = nullptr;
      if(std::string(id) == "eip") {
        EXPECT_NE(compressor->set_options({{"pressio:cuda_stream", static_cast<void*>(&default_stream)}}), 0);
        continue; // EIP's C API explicitly rejects the default stream.
      }
      ASSERT_EQ(compressor->set_options({{"pressio:cuda_stream", static_cast<void*>(&default_stream)}}), 0);
      ASSERT_EQ(compressor->decompress(&archive, &output), 0) << compressor->error_msg();
      ASSERT_EQ(cudaStreamSynchronize(default_stream), cudaSuccess);
    }
  }
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess); // Plugins must not destroy borrowed streams.
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
