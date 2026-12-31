#include "datasets/generators.h"
#include <gtest/gtest.h>

using namespace pressio_test_datasets;

// References were recorded from the original standalone generators, before
// adapting their entry points for this target. Relative tolerances accommodate
// differences in libm; table corrections are exactly representable floats.
TEST(DatasetGenerators, IsabelCloudReferences) {
  EXPECT_NEAR(isabel_cloud(0, 0, 0), 9.06475535e-8f, 1e-12f);
  EXPECT_NEAR(isabel_cloud(154, 172, 7), 0.000655351265f, 1e-8f);
  EXPECT_NEAR(isabel_cloud(129, 144, 21), 0.000453612447f, 1e-8f);
  EXPECT_NEAR(isabel_cloud(175, 191, 31), 1.06959887e-5f, 1e-9f);
  EXPECT_NEAR(isabel_cloud(499, 499, 99), 5.29830623e-17f, 1e-20f);
}

TEST(DatasetGenerators, Nyx100kbBaselineAndCorrections) {
  EXPECT_FLOAT_EQ(nyx_density_100kb(0, 0, 0), 0.97478f);
  EXPECT_FLOAT_EQ(nyx_density_100kb(511, 511, 511), 0.97478f);
  // First/last sorted records exercise both ends of the embedded search.
  EXPECT_FLOAT_EQ(nyx_density_100kb(241, 7, 0), 345.25f);
  EXPECT_FLOAT_EQ(nyx_density_100kb(83, 288, 511), 216.5f);
  EXPECT_FLOAT_EQ(nyx_density_100kb(324, 191, 168), 10512.0f);
  EXPECT_FLOAT_EQ(nyx_density_100kb(354, 154, 206), 57952.0f);
}

TEST(DatasetGenerators, MirandaInterfaceAndMapEdges) {
  EXPECT_FLOAT_EQ(miranda_density(0, 0, 0), 1.0f);
  EXPECT_FLOAT_EQ(miranda_density(383, 383, 255), 3.0f);
  EXPECT_NEAR(miranda_density(0, 0, 128), 1.00916433f, 1e-5f);
  EXPECT_NEAR(miranda_density(383, 0, 128), 1.08708930f, 1e-5f);
  EXPECT_NEAR(miranda_density(0, 383, 128), 1.00270152f, 1e-5f);
  EXPECT_NEAR(miranda_density(176, 176, 128), 1.09920382f, 1e-5f);
  EXPECT_NEAR(miranda_density(191, 192, 142), 1.05201173f, 1e-5f);
}
