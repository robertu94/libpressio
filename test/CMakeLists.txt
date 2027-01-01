find_package(GTest)
if(NOT GTEST_FOUND)
    message(INFO "Google Test Not Found, installing from source")
configure_file(GTestCMakeLists.txt.in googletest-download/CMakeLists.txt)

execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/googletest-download
)
if(result)
  message(FATAL_ERROR "CMake step for googletest failed: ${result}")
endif()

execute_process(COMMAND ${CMAKE_COMMAND} --build .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/googletest-download
)
if(result)
  message(FATAL_ERROR "Build step for googletest failed: ${result}")
endif()

# Prevent overriding the parent project's compiler/linker
# settings on Windows
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

# Add googletest directly to our build. This defines
# the gtest and gtest_main targets.
add_subdirectory(${CMAKE_CURRENT_BINARY_DIR}/googletest-src
  ${CMAKE_CURRENT_BINARY_DIR}/googletest-build
  EXCLUDE_FROM_ALL)
else()
    message(INFO "Google Test Found!")
endif()
# Installed GoogleTest exports namespaced targets; the bundled fallback uses bare names.
foreach(component gtest gtest_main gmock)
  if(TARGET GTest::${component} AND NOT TARGET ${component})
    add_library(${component} ALIAS GTest::${component})
  endif()
endforeach()
include(GoogleTest)

function(add_gtest)
  get_filename_component(test_name ${ARGV0} NAME_WE)
  add_executable(${test_name} ${ARGV} test_main.cc)
  target_link_libraries(${test_name} PRIVATE libpressio GTest::gtest GTest::gmock)
  gtest_discover_tests(${test_name})
endfunction()

add_gtest(test_pressio_data.cc)
target_include_directories(test_pressio_data PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_gtest(test_pressio_options.cc)
add_gtest(test_io.cc)
add_gtest(test_highlevel.cc)
add_gtest(test_trampoline.cc test_compressor_header.c test_metrics_header.c)
add_gtest(test_dist_qoi.cc)

if(LIBPRESSIO_HAS_CUDA)
  find_package(CUDAToolkit REQUIRED)
    add_gtest(test_domain.cc)
    target_link_libraries(test_domain PRIVATE CUDA::cudart)
endif()

if(LIBPRESSIO_HAS_CUSZ OR LIBPRESSIO_HAS_EIP)
  add_gtest(test_cusz_eip.cc)
  target_link_libraries(test_cusz_eip PRIVATE CUDA::cudart)
endif()

if(LIBPRESSIO_HAS_SZGPU)
  add_gtest(test_szgpu_plugin.cc)
  target_link_libraries(test_szgpu_plugin PRIVATE szgpu::szgpu)
endif()

add_executable(test_compressor_integration
  test_compressor_integration.cc
  test_dataset_generators.cc
  mpi_test_main.cc
  datasets/isabel.cc
  datasets/nyx_100kb.cc
  datasets/miranda.cc
)
target_link_libraries(test_compressor_integration PRIVATE libpressio GTest::gtest GTest::gmock ${CMAKE_DL_LIBS})
if(LIBPRESSIO_HAS_MPI)
  target_link_libraries(test_compressor_integration PRIVATE MPI::MPI_CXX)
endif()
gtest_discover_tests(test_compressor_integration)

if(LIBPRESSIO_HAS_HDF AND LIBPRESSIO_HAS_MPI)
  add_gtest(test_hdf5.cc)
  if(LIBPRESSIO_HAS_MPI)
    target_link_libraries(test_hdf5 PRIVATE MPI::MPI_CXX)
  endif()
endif()

if(LIBPRESSIO_HAS_SZ)
  add_gtest(test_sz_plugin.cc)
  target_include_directories(test_sz_plugin PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/../include)
  target_link_libraries(test_sz_plugin PRIVATE SZ)

  add_executable(sz_basic sz_basic.c make_input_data.cc)
  target_link_libraries(sz_basic PRIVATE libpressio SZ)
  add_test(sz_basic_test sz_basic)

  add_executable(sz_cpp sz_cpp.cc make_input_data.cc)
  target_link_libraries(sz_cpp PRIVATE libpressio  SZ)
  add_test(sz_cpp_test sz_cpp)

  if(${LIBPRESSIO_BUILD_MODE} STREQUAL FULL)
  add_executable(metrics metrics.c make_input_data.cc)
  target_link_libraries(metrics PRIVATE libpressio  SZ)
  add_test(metrics_test metrics)
  endif()

  add_executable(test_external_helper test_external_helper.cc)
  add_executable(test_external_helper_multi_file test_external_helper_multi_file.cc)
  add_executable(test_external test_external.cc make_input_data.cc)
  add_executable(test_external_multi_file test_external_multi_file.cc)
  target_link_libraries(test_external PRIVATE libpressio SZ)
  target_link_libraries(test_external_multi_file PRIVATE libpressio SZ)
  target_link_libraries(test_external_helper PRIVATE libpressio SZ)
  target_link_libraries(test_external_helper_multi_file PRIVATE libpressio SZ)
  add_test(test_external test_external ${CMAKE_CURRENT_BINARY_DIR}/test_external_helper)
  add_test(test_external_multi_file test_external_multi_file
    ${CMAKE_CURRENT_BINARY_DIR}/test_external_helper_multi_file)

  add_gtest(test_register_metrics.cc make_input_data.cc)
  target_link_libraries(test_register_metrics PRIVATE SZ)
  add_gtest(test_metrics_options.cc make_input_data.cc)
  target_link_libraries(test_metrics_options PRIVATE SZ)
  add_gtest(test_register_compressor.cc make_input_data.cc)
  target_link_libraries(test_register_compressor PRIVATE SZ)
endif()

# the CMakeLists file in the sub directory is only for spack
# build here to ensure things work
add_executable(pressio_smoke_tests smoke_test/smoke_test.cc)
target_link_libraries(pressio_smoke_tests libpressio)
install(TARGETS pressio_smoke_tests)

if(LIBPRESSIO_HAS_LIBDISTRIBUTED AND LIBPRESSIO_HAS_MPI)
  find_package(MPI)
  add_gtest(test_distributed.cc)
  target_link_libraries(test_distributed PRIVATE MPI::MPI_CXX LibDistributed::libdistributed)
endif()

if(BUILD_PYTHON_WRAPPER)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(test_python_numpy_conversions
    ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/from_numpy.py
    ${CMAKE_BINARY_DIR}/tools/swig
  )
  add_test(test_python_compat
    ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_python_compat.py
    ${CMAKE_BINARY_DIR}/tools/swig
    ${PROJECT_SOURCE_DIR}/tools/swig
  )
endif()

if(BUILD_PYTHON_WRAPPER AND LIBPRESSIO_HAS_SZ AND ${LIBPRESSIO_BUILD_MODE} STREQUAL FULL)
  find_package(Python3)
  add_test(test_python_wrapper 
    ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_python.py
    ${CMAKE_BINARY_DIR}/tools/swig
  )
  add_test(test_python_io_wrapper 
    ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_pythonio.py
    ${CMAKE_BINARY_DIR}/tools/swig
  )
  if(LIBPRESSIO_HAS_ZFP AND LIPBRESSIO_HAS_CUDA)
      add_test(test_python_cupy_conversions
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/test_cupy.py
        ${CMAKE_BINARY_DIR}/tools/swig
      )
  endif()
endif()

if(LIBPRESSIO_HAS_JSON AND LIBPRESSIO_HAS_HDF)
  add_gtest(test_hdffilter.cc)
  target_link_libraries(test_hdffilter PRIVATE hdf5::hdf5 libpressio_hdf5_filter)

  add_executable(test_pressio_external_compressor_helper test_external_compressor_helper.cc)
  target_link_libraries(test_pressio_external_compressor_helper PRIVATE libpressio)
endif()

if(LIBPRESSIO_HAS_SZ AND LIBPRESSIO_HAS_FPZIP AND LIBPRESSIO_BUILD_MODE STREQUAL "FULL")
  add_executable(test_roibin test_roibin.cc)
  target_link_libraries(test_roibin libpressio)
endif()

if(LIBPRESSIO_HAS_MSz)
  add_gtest(test_msz.cc)
  target_link_libraries(test_msz PRIVATE MSz::MSz)
endif()

if(LIBPRESSIO_HAS_FZGPUMODULES)
  add_executable(test_fzgm test_fzgm.cc)
  target_link_libraries(test_fzgm PRIVATE libpressio GTest::gtest_main)
  gtest_discover_tests(test_fzgm)

  if(BUILD_PYTHON_WRAPPER)
    find_package(Python3)
    add_test(test_fzgm_python_wrapper
      ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/test_fzgm_python.py
      ${CMAKE_BINARY_DIR}/tools/swig
    )
    add_test(test_fzgm_config_python
      ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/test_fzgm_config_python.py
      ${CMAKE_BINARY_DIR}/tools/swig
    )
    add_test(test_fzgm_archive_python
      ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/test_fzgm_archive_python.py
      ${CMAKE_BINARY_DIR}/tools/swig
    )
  endif()
endif()
