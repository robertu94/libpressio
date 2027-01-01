/*!\file 
 * \brief Metrics facilities to introspect compressor functions, input, and output
 */

#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef PRESSIO_METRICS
#define PRESSIO_METRICS

/** \file */

struct pressio;
struct pressio_data;
struct pressio_metrics;
struct pressio_options;


/**
 * frees a metrics structure
 * \param[in] metrics the metrics structure to free
 */
void pressio_metrics_free(struct pressio_metrics* metrics);

/**
 * Gets the results from a metrics structure
 * \param[in] metrics the metrics structure to get results from
 * \returns a new pressio_options structure the metrics structure to get results from
 */
struct pressio_options* pressio_metrics_get_results(struct pressio_metrics const* metrics);

/**
 * Gets the options for a metrics structure
 * \param[in] metrics the metrics structure to get options for
 * \returns a new pressio_options structure with the options for the metrics
 */
struct pressio_options* pressio_metrics_get_options(struct pressio_metrics const* metrics);

/**
 * Gets the configuration for a metrics structure
 * \param[in] metrics the metrics structure to get configuration for
 * \returns a new pressio_options structure with the configuration for the metrics
 */
struct pressio_options* pressio_metrics_get_configuration(struct pressio_metrics const* metrics);

/**
 * Gets the documentation for a metrics structure
 * \param[in] metrics the metrics structure to get documentation for
 * \returns a new pressio_options structure with the documentation for the metrics
 */
struct pressio_options* pressio_metrics_get_documentation(struct pressio_metrics const* metrics);

/**
 * Gets the options for a metrics structure
 * \param[in] metrics the metrics structure to get options for
 * \param[in] options the to set
 * \returns 0 if successful, positive values on errors, negative values on warnings
 */
int pressio_metrics_set_options(struct pressio_metrics const* metrics, struct pressio_options const* options);

/**
 * Clones a pressio_metrics object and its configuration
 * \param[in] metrics the metrics object to clone
 * \returns a new reference to a pressio metrics object
 */
struct pressio_metrics* pressio_metrics_clone(struct pressio_metrics* metrics);


/**
 * Assign a new name to a metrics object. Names are used to prefix options in
 * meta-metrics.
 *
 * Sub-metrics are renamed either by their sub-metric prefix or by the
 * `$prefix:name` configuration option.
 *
 * For example, if `foo:names = ['one', 'two', 'three']`, the resulting names
 * become `$new_name/one`, `$new_name/two`, and `$new_name/three`. Otherwise,
 * the sub-metrics keep their prefixes and become `$new_name/abc`,
 * `$new_name/def`, and `$new_name/ghi`.
 *
 * \param[in] metrics the metrics object whose name will be updated
 * \param[in] new_name the name to set
 */
void pressio_metrics_set_name(struct pressio_metrics* metrics, const char* new_name);

/**
 * Get the name of a metrics
 * \param[in] metrics the metrics to get the name of
 * \returns a string with the metrics name. The string becomes invalid if
 *          the name is set_name is called.
 */
const char* pressio_metrics_get_name(struct pressio_metrics const* metrics);

/**
 * Evaluate a metric that operates on a data buffer and return a corresponding options structure
 *
 * If the metric does not support being called on data buffers, the returned object is undefined.
 *
 * \param[in] metrics the metrics object to invoke
 * \param[in] uncompressed the data before compression, if nullptr, begin/end_compress_impl will not be called
 * \param[in] compressed the data after compression, if nullptr, the metrics object MAY choose not to compute some or all metrics, but SHOULD compute as many as possible
 * \param[in] decompressed  the data after decompression, if nullptr, begin/end_decompress_impl will not be called
 *
 * \returns a new pressio_options as if pressio_metrics_get_results was called.
 */
struct pressio_options* pressio_metrics_evaluate(
    struct pressio_metrics* metrics,
    struct pressio_data const* uncompressed,
    struct pressio_data const* compressed,
    struct pressio_data const* decompressed
    );


/**
 * \param[in] metrics the metrics to query
 * \returns last error code for the metrics
 */
int pressio_metrics_error_code(struct pressio_metrics const* metrics);

/**
 * \param[in] metrics the metrics to query
 * \returns last error message for the metrics
 */
const char* pressio_metrics_error_msg(struct pressio_metrics const* metrics);

bool pressio_register_metric(
    struct pressio* library,
    void* auxiliary,
    struct pressio_options* (*get_configuration_impl_trampoline)(void const *),
    struct pressio_options* (*get_documentation_impl_trampoline)(void const *),
    struct pressio_options* (*get_options_trampoline)(void const *),
    int (*set_options_trampoline)(void*, struct pressio_options const *),
    int (*begin_check_options_impl_trampoline)(void*, struct pressio_options const *),
    int (*end_check_options_impl_trampoline)(void*, struct pressio_options const *, int),
    int (*begin_get_documentation_impl_trampoline)(void*),
    int (*end_get_documentation_impl_trampoline)(void*, struct pressio_options const *),
    int (*begin_get_configuration_impl_trampoline)(void*),
    int (*end_get_configuration_impl_trampoline)(void*, struct pressio_options const *),
    int (*begin_get_options_impl_trampoline)(void*),
    int (*end_get_options_impl_trampoline)(void*, struct pressio_options const *),
    int (*begin_set_options_impl_trampoline)(void*, struct pressio_options const *),
    int (*end_set_options_impl_trampoline)(void*, struct pressio_options const *, int),
    int (*begin_compress_impl_trampoline)(void*, struct pressio_data const *, struct pressio_data const *),
    int (*end_compress_impl_trampoline)(void*, struct pressio_data const *, struct pressio_data const *, int),
    int (*begin_decompress_impl_trampoline)(void*, struct pressio_data const *, struct pressio_data const *),
    int (*end_decompress_impl_trampoline)(void*, struct pressio_data const *, struct pressio_data const *, int),
    int (*begin_compress_many_impl_trampoline)(void*, struct pressio_data const * const *, size_t, struct pressio_data const * const *, size_t),
    int (*end_compress_many_impl_trampoline)(void*, struct pressio_data const * const *, size_t, struct pressio_data const * const *, size_t, int),
    int (*begin_decompress_many_impl_trampoline)(void*, struct pressio_data const * const *, size_t, struct pressio_data const * const *, size_t),
    int (*end_decompress_many_impl_trampoline)(void*, struct pressio_data const * const *, size_t, struct pressio_data const * const *, size_t, int),
    int (*view_segment_impl_trampoline)(void*, struct pressio_data const *, const char *),
    const char* prefix_trampoline,
    struct pressio_options* (*get_metrics_results_trampoline)(void const *),
    int (*error_code_trampoline)(void const *),
    const char* (*error_msg_trampoline)(void const *),
    void* (*clone_trampoline)(void const *),
    void (*release_trampoline)(void*)
);

#endif

#ifdef __cplusplus
}
#endif
