#ifndef LIBPRESSIO_TEST_DATASET_GENERATORS_H
#define LIBPRESSIO_TEST_DATASET_GENERATORS_H

// Deterministic float32 approximations, evaluated without runtime files.
// Coordinates are native voxel indices, with x fastest when filling a volume.
// Callers must stay inside the documented domains. See ../../docs/dataset-approximation-integration.md for details.
namespace pressio_test_datasets {

// Isabel CLOUDf48: 0 <= x,y < 500; 0 <= z < 100.
float isabel_cloud(float x, float y, float z);

// Nyx baryon density: 0 <= x,y,z < 512. A Gaussian baseline with
// embedded corrections at integer voxels, from the 100 kB model.
float nyx_density_100kb(int x, int y, int z);

// Miranda early-time density: 0 <= x,y < 384; 0 <= z < 256.
// The source snapshot is float64; this approximation returns float32.
float miranda_density(int x, int y, int z);

} // namespace pressio_test_datasets

#endif
