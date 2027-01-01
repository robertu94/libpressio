#include <gtest/gtest.h>
#include "pressio.h"

int main(int argc, char* argv[]) {
  // Static builds need an explicit reference to retain the plugin registrations.
  pressio_register_all();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
