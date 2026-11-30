#ifndef PHP_ORT_ZVAL_CONVERTER_H
#define PHP_ORT_ZVAL_CONVERTER_H

#include <optional>

extern "C" {
#include "php.h"
}

#include "onnx_tensor.h"

namespace php_ort {

struct ConvertOptions {
    /** Explicit ONNX element type; overrides PHP type inference. */
    std::optional<ONNXTensorElementDataType> dtype;
};

/** Guard against pathological recursion on hostile arrays. */
constexpr size_t kMaxArrayDepth = 64;

/**
 * Converts a PHP value into a tensor.
 *
 * Supported PHP inputs:
 *   - int / bool / string scalars (rank 0)
 *   - lists of scalars, nested to any depth up to kMaxArrayDepth
 *
 * The function never stores a pointer into the PHP value: everything is
 * copied into `tensor`.  On failure it throws ConversionError and leaves
 * `tensor` in an unspecified but destructible state.
 */
void zvalToTensor(zval *value, Tensor &tensor, const ConvertOptions &options);

/**
 * Converts a flat PHP list into a rank-1 tensor.
 *
 * This is the bulk path for numeric vectors: the shape is `[count]`, nested
 * arrays are rejected, and callers reshape afterwards when another layout is
 * needed.  Element errors are reported as `values[n]`.
 */
void zvalListToTensor(zval *value, Tensor &tensor,
                      const ConvertOptions &options);

/**
 * Converts a single PHP scalar into a one-element (rank-0) tensor.
 *
 * Used by bulk constructors such as `Tensor::fill()`, which only need one
 * element's dtype and bytes and then replicate them natively.
 */
void zvalScalarToTensor(zval *value, Tensor &tensor,
                        const ConvertOptions &options);

}  // namespace php_ort

#endif  // PHP_ORT_ZVAL_CONVERTER_H
