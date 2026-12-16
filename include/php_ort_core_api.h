/*
 * Cross-module ONNX Runtime core API.
 *
 * This header describes the versioned C ABI that satellite extensions
 * (vision / speech / text and any third-party module) use to talk to the
 * onnxruntime core without linking it at build time.  The core publishes a
 * table through the exported entry point; a satellite resolves that symbol
 * at runtime (dlsym / GetProcAddress), checks `abi_version` and `struct_size`,
 * and calls the function pointers.
 *
 * Rules that keep the ABI stable:
 *   - Handles are opaque.  Nothing outside the core may dereference them.
 *   - Allocation and freeing stay on the same side: the core allocates an
 *     output handle and its own error string; the core frees them through the
 *     release pointers below.
 *   - No C++ object, exception, Zend class entry or zval layout crosses this
 *     boundary.  Session resolution takes a `zval *` as a `void *`; everything
 *     else is plain C scalars, raw bytes and borrowed buffers.
 *   - A call never throws across modules: failures return a non-zero code and
 *     an allocated human-readable message in `*err`.
 *
 * The table is extended by appending fields after `struct_size`.  v1 keeps
 * the original layout; later versions may add new function pointers at the
 * end.  A satellite must only touch fields up to `struct_size`.
 */

#ifndef PHP_ORT_CORE_API_H
#define PHP_ORT_CORE_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  ifdef PHP_ORT_BUILDING_CORE
#    define PHP_ORT_EXPORT __declspec(dllexport)
#  else
#    define PHP_ORT_EXPORT __declspec(dllimport)
#  endif
#else
#  define PHP_ORT_EXPORT __attribute__((visibility("default")))
#endif

/* Current ABI revision.  Bump when the v1 table changes incompatibly. */
#define PHP_ORT_CORE_ABI_VERSION 1u

/* Success return code.  Any non-zero value is a failure; `*err` is set. */
#define PHP_ORT_OK 0

/* Caps bits returned in the table. */
/* Numeric tensors can be passed as raw byte buffers through `run`. */
#define PHP_ORT_CAP_BUFFER_IO 1u

/*
 * Element type constants.  These mirror the ONNX
 * `ONNXTensorElementDataType` numeric values so a satellite extension does
 * not have to include the ORT header.  Only the subset core supports is
 * listed; unknown / unsupported values are rejected on the core side.
 */
#define PHP_ORT_TENSOR_UNDEFINED 0
#define PHP_ORT_TENSOR_FLOAT      1
#define PHP_ORT_TENSOR_UINT8      2
#define PHP_ORT_TENSOR_INT8       3
#define PHP_ORT_TENSOR_UINT16     4
#define PHP_ORT_TENSOR_INT16      5
#define PHP_ORT_TENSOR_INT32      6
#define PHP_ORT_TENSOR_INT64      7
#define PHP_ORT_TENSOR_BOOL       9
#define PHP_ORT_TENSOR_DOUBLE     11

/* Buffer layout for `tensor_from_buffer`. */
#define PHP_ORT_LAYOUT_NONE 0
#define PHP_ORT_LAYOUT_HWC  1
#define PHP_ORT_LAYOUT_CHW  2

/* Opaque handles.  Never dereferenced outside the core module. */
typedef struct php_ort_session_tag *php_ort_session_t;
typedef struct php_ort_tensor_tag *php_ort_tensor_t;
typedef struct php_ort_iobinding_tag *php_ort_iobinding_t;
typedef struct php_ort_devicetensor_tag *php_ort_devicetensor_t;

/*
 * One input tensor descriptor for a `run` call.
 *
 * The core deep-copies `data`; the caller may release it as soon as `run`
 * returns.  `shape` is row-major and owned by the caller for the call
 * duration.  `dtype` is the ONNX Runtime `ONNXTensorElementDataType` value.
 */
typedef struct {
    const void *data;
    size_t data_size;
    const int64_t *shape;
    size_t rank;
    int32_t dtype;
} php_ort_tensor_desc_t;

/*
 * Options for `tensor_from_buffer`.  The struct is versioned: callers only
 * fill/read fields up to their compile-time `struct_size`; trailing unknown
 * fields are ignored.  A `struct_size` smaller than this v1 layout, or an
 * `abi_version` other than PHP_ORT_CORE_ABI_VERSION, is rejected.
 *
 * `mean` / `std` are borrowed for the call only: core copies or consumes them
 * before returning and does not keep the pointers.  When normalization is
 * requested, `scale` and every `mean` entry must be finite, and every `std`
 * entry must be finite and strictly greater than zero; NaN/Inf and a zero or
 * negative divisor are rejected.
 *
 * `shape` describes the target Tensor layout; `layout` describes the source
 * buffer layout and the re-order core performs.  `channels` must match the
 * channel axis derived from `shape` and the mean/std broadcast width.
 */
typedef struct {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t layout;       /* PHP_ORT_LAYOUT_* */
    int32_t source_type;  /* PHP_ORT_TENSOR_* */
    int32_t target_type;  /* PHP_ORT_TENSOR_* */
    double scale;
    const double *mean;
    const double *std;
    size_t channels;
} php_ort_tensor_options_v1;

typedef struct php_ort_core_api_v1 {
    /* Size of this struct in bytes.  Satellite compares it against its own
     * compile-time sizeof to guard against a mixed-version core/module. */
    uint32_t struct_size;

    /* PHP_ORT_CORE_ABI_VERSION this table implements. */
    uint32_t abi_version;

    /* Bitmask of PHP_ORT_CAP_* features supported by this core build. */
    uint32_t caps;

    /*
     * Resolve a PHP `OnnxRuntime\Session` zval to an opaque session handle.
     * The returned handle is borrowed: it is valid only while the Session
     * object stays alive in the current request.  Do not store it across
     * calls.  Returns NULL and sets `*err` when the zval is not an
     * initialized Session.
     */
    php_ort_session_t (*session_from_zval)(void *session_zval, char **err);

    /* Model input / output count. */
    size_t (*input_count)(php_ort_session_t session, char **err);
    size_t (*output_count)(php_ort_session_t session, char **err);

    /*
     * Input / output metadata, indexed by model order.  The returned name and
     * shape pointers are borrowed from the session and valid for the call.
     */
    const char *(*input_name)(php_ort_session_t session, size_t index,
                              char **err);
    const char *(*output_name)(php_ort_session_t session, size_t index,
                               char **err);
    int32_t (*input_dtype)(php_ort_session_t session, size_t index,
                           char **err);
    int32_t (*output_dtype)(php_ort_session_t session, size_t index,
                            char **err);
    const int64_t *(*input_shape)(php_ort_session_t session, size_t index,
                                  size_t *out_rank, char **err);
    const int64_t *(*output_shape)(php_ort_session_t session, size_t index,
                                   size_t *out_rank, char **err);

    /*
     * Run one synchronous inference.  `inputs` are in model input order.
     * On success `*outputs` holds `*output_count` core-owned tensor handles;
     * release them with `outputs_release` (or `tensor_release` per handle).
     * Numeric payloads are copied into core-owned tensors; string tensors are
     * not accepted through this v1 raw-buffer boundary.
     */
    int (*run)(php_ort_session_t session,
               const php_ort_tensor_desc_t *inputs, size_t input_count,
               php_ort_tensor_t **outputs, size_t *output_count, char **err);

    /*
     * Output tensor accessors.  Borrowed pointers are valid until the handle
     * is released.
     *
     * `tensor_bytes` returns a host, CPU-addressible pointer only.  It must
     * never be used to read a DeviceTensor / GPU-NPU memory; device payloads
     * go through the device group copy-out.  The returned pointer satisfies
     * the natural alignment of the tensor's dtype.  String tensors have no
     * byte payload and are rejected here.
     */
    int32_t (*tensor_dtype)(php_ort_tensor_t tensor, char **err);
    const int64_t *(*tensor_shape)(php_ort_tensor_t tensor, size_t *out_rank,
                                   char **err);
    int (*tensor_is_string)(php_ort_tensor_t tensor, int *out_flag, char **err);
    const void *(*tensor_bytes)(php_ort_tensor_t tensor, size_t *out_size,
                               char **err);

    /* Release one output tensor. */
    void (*tensor_release)(php_ort_tensor_t tensor);
    /*
     * Release the whole output array: every tensor then the array itself.
     * Only accepts the output set produced by a core ABI `run` / `session_run`
     * / binding getter.  Do not call it on an input handle array or on an
     * array the caller constructed.
     */
    void (*outputs_release)(php_ort_tensor_t *outputs, size_t count);

    /* Free an error string produced by any table function. */
    void (*err_release)(char *err);

    /*
     * IoBinding group (appended after the v1 base layout).  The binding
     * handle is borrowed for the current request; it is valid only while the
     * PHP IoBinding object stays alive.  Input/buffer descriptors are
     * deep-copied by the binding, like the Session::run path.
     */
    php_ort_iobinding_t (*iobinding_from_zval)(void *binding_zval, char **err);
    int (*binding_bind_input)(php_ort_iobinding_t binding, const char *name,
                              const php_ort_tensor_desc_t *input, char **err);
    int (*binding_bind_output)(php_ort_iobinding_t binding, const char *name,
                              char **err);
    int (*binding_bind_output_buffer)(php_ort_iobinding_t binding,
                                      const char *name,
                                      const php_ort_tensor_desc_t *buffer,
                                      char **err);
    int (*binding_get_outputs)(php_ort_iobinding_t binding,
                              php_ort_tensor_t **outputs, size_t *output_count,
                              char **err);

    /*
     * DeviceTensor group (appended after the v1 base layout).  The device
     * tensor has no host pointer: `devt_copy_to` is the only way to read its
     * payload, and it returns an owned CPU Tensor handle.  The handle is
     * borrowed for the current request.
     */
    php_ort_devicetensor_t (*devicetensor_from_zval)(void *tensor_zval,
                                                     char **err);
    int32_t (*devt_dtype)(php_ort_devicetensor_t tensor, char **err);
    const int64_t *(*devt_shape)(php_ort_devicetensor_t tensor, size_t *out_rank,
                                 char **err);
    const char *(*devt_memory_type)(php_ort_devicetensor_t tensor, char **err);
    int (*devt_copy_from)(php_ort_devicetensor_t tensor,
                          const php_ort_tensor_desc_t *source, char **err);
    int (*devt_copy_to)(php_ort_devicetensor_t tensor,
                        php_ort_tensor_t *out, char **err);
    int (*devt_copy_from_device)(php_ort_devicetensor_t tensor,
                                 php_ort_devicetensor_t source, char **err);

    /*
     * Build an owned Tensor handle from a raw native buffer (appended after the
     * v1 base layout).  Core deep-copies the payload; the caller keeps
     * ownership of `data` and may release it as soon as the call returns.
     * `data_size` must match the byte count the source layout and
     * `source_type` imply.  `*out_tensor` is initialized to NULL on entry; on
     * failure no partially initialized handle is returned.  The returned
     * handle is released with `tensor_release`.
     */
    int (*tensor_from_buffer)(
        const void *data, size_t data_size,
        const int64_t *shape, size_t rank,
        const php_ort_tensor_options_v1 *options,
        php_ort_tensor_t *out_tensor, char **err);

    /*
     * Run one synchronous inference from owned Tensor handles (appended after
     * the v1 base layout).  `inputs` are matched by model input order (name
     * matching is not part of v1).  Core does not take ownership of the input
     * handles; they must stay valid for the call duration.  On entry
     * `*outputs` / `*output_count` are initialized to empty; on failure no
     * partial outputs are returned and any tensors created internally are
     * rolled back.  The output array is released with `outputs_release`.
     */
    int (*session_run)(php_ort_session_t session,
                       const php_ort_tensor_t *inputs, size_t input_count,
                       php_ort_tensor_t **outputs, size_t *output_count,
                       char **err);
} php_ort_core_api_v1;

/*
 * Exported entry point.  Returns the stable v1 table for the process
 * lifetime.  A satellite resolves this symbol by name and reads the table
 * through the returned pointer; it does not link against the core module.
 */
PHP_ORT_EXPORT const php_ort_core_api_v1 *php_ort_get_core_api_v1(void);

#ifdef __cplusplus
}
#endif

#endif  /* PHP_ORT_CORE_API_H */
