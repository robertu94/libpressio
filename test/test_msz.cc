#include <gtest/gtest.h>
#include <libpressio_ext/cpp/libpressio.h>
#include <api/MSz.h>
#include <cstdlib>
#include <cstring>

using namespace libpressio;

TEST(Msz, NoEditsRestoresFloatDtype) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    float values[] = {0, 1, 2, 3, 4, 5, 6, 7};
    auto input = pressio_data::copy(pressio_float_dtype, values, {2, 2, 2});
    auto encoded = pressio_data::empty(pressio_byte_dtype, {});
    auto output = pressio_data::owning(pressio_float_dtype, {2, 2, 2});
    ASSERT_EQ(compressor->compress(&input, &encoded), 0) << compressor->error_msg();
    ASSERT_EQ(compressor->decompress(&encoded, &output), 0) << compressor->error_msg();
    EXPECT_EQ(output.dtype(), pressio_float_dtype);
    ASSERT_EQ(output.size_in_bytes(), sizeof(values));
    EXPECT_EQ(std::memcmp(output.data(), values, sizeof(values)), 0);
}

TEST(Msz, NonemptyEditsUseCorrectPayloadOffset) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    double values[] = {0, 1, 2, 3, 4, 5, 6, 7};
    MSz_edit_t edit{1, 0.25};
    char* edits = nullptr;
    size_t edits_size = 0;
    ASSERT_EQ(MSz_compress_edits_zstd(1, &edit, &edits, edits_size), MSZ_ERR_NO_ERROR);
    uint64_t header[] = {sizeof(values), edits_size};
    auto encoded = pressio_data::owning(pressio_byte_dtype,
        {sizeof(header) + sizeof(values) + edits_size});
    auto ptr = static_cast<char*>(encoded.data());
    std::memcpy(ptr, header, sizeof(header));
    std::memcpy(ptr + sizeof(header), values, sizeof(values));
    std::memcpy(ptr + sizeof(header) + sizeof(values), edits, edits_size);
    std::free(edits);
    auto output = pressio_data::owning(pressio_double_dtype, {2, 2, 2});
    ASSERT_EQ(compressor->decompress(&encoded, &output), 0) << compressor->error_msg();
    values[1] += 0.25;
    EXPECT_EQ(std::memcmp(output.data(), values, sizeof(values)), 0);
}

TEST(Msz, RejectsIncompletePathPreservation) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    pressio_options options;
    options.set("msz:preservation_options", uint32_t(MSZ_PRESERVE_MIN | MSZ_PRESERVE_PATH));
    EXPECT_NE(compressor->set_options(options), 0);
}

TEST(Msz, AdvertisedOpenmpOptionIsAccepted) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    pressio_options options;
    options.set("msz:accelerator_str", "openmp");
    ASSERT_EQ(compressor->set_options(options), 0);
    int32_t accelerator = -1;
    ASSERT_EQ(compressor->get_options().get("msz:accelerator", &accelerator), pressio_options_key_set);
    EXPECT_EQ(accelerator, MSZ_ACCELERATOR_OMP);
}

TEST(Msz, RejectsTruncatedHeader) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    auto encoded = pressio_data::owning(pressio_byte_dtype, {1});
    auto output = pressio_data::owning(pressio_double_dtype, {2, 2, 2});
    EXPECT_NE(compressor->decompress(&encoded, &output), 0);
}

TEST(Msz, RejectsInvalidPayloadLengths) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    uint64_t header[] = {1000, 0};
    auto encoded = pressio_data::copy(pressio_byte_dtype, header, {sizeof(header)});
    auto output = pressio_data::owning(pressio_double_dtype, {2, 2, 2});
    EXPECT_NE(compressor->decompress(&encoded, &output), 0);
}

TEST(Msz, PropagatesEditDecompressionFailure) {
    pressio library;
    auto compressor = library.get_compressor("msz");
    ASSERT_TRUE(compressor);
    double values[] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint64_t header[] = {sizeof(values), 8};
    auto encoded = pressio_data::owning(pressio_byte_dtype, {sizeof(header) + sizeof(values) + 8});
    std::memset(encoded.data(), 0, encoded.size_in_bytes());
    std::memcpy(encoded.data(), header, sizeof(header));
    std::memcpy(static_cast<char*>(encoded.data()) + sizeof(header), values, sizeof(values));
    auto output = pressio_data::owning(pressio_double_dtype, {2, 2, 2});
    EXPECT_NE(compressor->decompress(&encoded, &output), 0);
}
