#include "zval_converter.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace php_ort {
namespace {

struct ScalarFlags {
    bool has_int = false;
    bool has_double = false;
    bool has_bool = false;
    bool has_string = false;
};

bool isListArray(zend_array *ht) {
#if PHP_VERSION_ID >= 80100
    return zend_array_is_list(ht);
#else
    // zend_array_is_list() was added in PHP 8.1.  Keep the same contract on
    // PHP 8.0: every key must be the next zero-based integer.
    zend_ulong expected = 0;
    zend_ulong index;
    zend_string *key;
    zval *value;
    ZEND_HASH_FOREACH_KEY_VAL(ht, index, key, value) {
        if (key != nullptr || index != expected) {
            return false;
        }
        ++expected;
    } ZEND_HASH_FOREACH_END();
    return true;
#endif
}

std::string shapeToString(const std::vector<int64_t> &shape) {
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            result += ", ";
        }
        result += std::to_string(shape[i]);
    }
    result += "]";
    return result;
}

/**
 * Error site for one element.  The readable path (`value`, `value[0][1]`,
 * `values[3]`) is assembled only when an error is actually raised: `trail`
 * holds the ancestor indices of a single walker (one reused vector) and
 * `leaf` is the element's own index, or SIZE_MAX for a node-level error.
 *
 * Building the path string for every element of every pass was, measured on
 * 512x512 float32, the dominant cost of the old `fromArray()` walk.
 */
struct ElementRef {
    const char *base = "value";
    const std::vector<size_t> *trail = nullptr;
    size_t leaf = SIZE_MAX;

    explicit ElementRef(const std::vector<size_t> &ancestors)
        : trail(&ancestors) {}
    ElementRef(const std::vector<size_t> &ancestors, size_t element_index)
        : trail(&ancestors), leaf(element_index) {}
    explicit ElementRef(const char *base_name) : base(base_name) {}
    ElementRef(const char *base_name, size_t element_index)
        : base(base_name), leaf(element_index) {}

    std::string describe() const {
        std::string out(base);
        if (trail != nullptr) {
            for (size_t ancestor : *trail) {
                out += "[";
                out += std::to_string(ancestor);
                out += "]";
            }
        }
        if (leaf != SIZE_MAX) {
            out += "[";
            out += std::to_string(leaf);
            out += "]";
        }
        return out;
    }

    [[noreturn]] void raise(const std::string &message) const {
        throw ConversionError(describe() + ": " + message);
    }
};

/** Readable, round-trippable enough for error messages. */
std::string formatDouble(double value) {
    char buffer[32];
    snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string(buffer);
}

void recordScalarType(zval *value, ScalarFlags &flags,
                      const ElementRef &ref) {
    ZVAL_DEREF(value);
    switch (Z_TYPE_P(value)) {
        case IS_LONG:
            flags.has_int = true;
            return;
        case IS_DOUBLE:
            flags.has_double = true;
            return;
        case IS_TRUE:
        case IS_FALSE:
            flags.has_bool = true;
            return;
        case IS_STRING:
            flags.has_string = true;
            return;
        default:
            ref.raise(std::string("unsupported PHP type \"") +
                      zend_zval_type_name(value) +
                      "\" in tensor data (expected int, float, bool, string or "
                      "array)");
    }
}

/**
 * First pass: validates the nested array and derives its shape.
 *
 * A shape is returned for every subtree so that siblings can be compared;
 * irregular sub-arrays are rejected instead of being padded.
 */
std::vector<int64_t> inspectValue(zval *value, size_t depth,
                                  ScalarFlags &flags,
                                  std::vector<size_t> &trail) {
    ZVAL_DEREF(value);

    if (Z_TYPE_P(value) != IS_ARRAY) {
        recordScalarType(value, flags, ElementRef(trail));
        return std::vector<int64_t>();
    }

    if (depth >= kMaxArrayDepth) {
        ElementRef(trail).raise("array nesting exceeds " +
                                std::to_string(kMaxArrayDepth) + " levels");
    }

    zend_array *ht = Z_ARRVAL_P(value);
    if (!isListArray(ht)) {
        ElementRef(trail).raise(
            "expected a list with sequential integer keys starting at 0; "
            "associative or sparse arrays are not supported");
    }

    size_t count = zend_hash_num_elements(ht);
    std::vector<int64_t> child_shape;
    bool children_are_arrays = false;
    size_t index = 0;
    zval *item;

    ZEND_HASH_FOREACH_VAL(ht, item) {
        ZVAL_DEREF(item);
        bool is_array = Z_TYPE_P(item) == IS_ARRAY;
        ElementRef site(trail, index);

        if (index == 0) {
            children_are_arrays = is_array;
        } else if (children_are_arrays != is_array) {
            site.raise("nested array mixes sub-arrays and scalar values");
        }

        if (is_array) {
            trail.push_back(index);
            std::vector<int64_t> sub =
                inspectValue(item, depth + 1, flags, trail);
            trail.pop_back();
            if (index == 0) {
                child_shape = std::move(sub);
            } else if (sub != child_shape) {
                site.raise("irregular nested array; expected shape " +
                           shapeToString(child_shape) + ", got " +
                           shapeToString(sub));
            }
        } else {
            recordScalarType(item, flags, site);
        }
        ++index;
    }
    ZEND_HASH_FOREACH_END();

    std::vector<int64_t> shape;
    shape.reserve(child_shape.size() + 1);
    shape.push_back(static_cast<int64_t>(count));
    shape.insert(shape.end(), child_shape.begin(), child_shape.end());
    return shape;
}

ONNXTensorElementDataType inferElementType(const ScalarFlags &flags) {
    if (flags.has_string &&
        (flags.has_int || flags.has_double || flags.has_bool)) {
        throw ConversionError(
            "cannot infer a single tensor dtype: array mixes string and "
            "numeric/bool values; pass an explicit dtype");
    }
    if (flags.has_string) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING;
    }
    if (flags.has_bool && (flags.has_int || flags.has_double)) {
        throw ConversionError(
            "cannot infer a single tensor dtype: array mixes bool and "
            "numeric values; pass an explicit dtype");
    }
    if (flags.has_bool) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    }
    if (flags.has_double) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
    }
    if (flags.has_int) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    }
    // Empty array: no element to inspect.  FLOAT is the ONNX default choice
    // for an empty tensor; callers that need another type pass a dtype.
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

template <typename T>
void appendRaw(Tensor &tensor, T value) {
    size_t offset = tensor.data.size();
    tensor.data.resize(offset + sizeof(T));
    std::memcpy(tensor.data.data() + offset, &value, sizeof(T));
}

void checkIntRange(int64_t value, ONNXTensorElementDataType type,
                   const ElementRef &ref) {
    int64_t lo = 0;
    int64_t hi = 0;
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
            lo = std::numeric_limits<int8_t>::min();
            hi = std::numeric_limits<int8_t>::max();
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            lo = 0;
            hi = std::numeric_limits<uint8_t>::max();
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
            lo = std::numeric_limits<int16_t>::min();
            hi = std::numeric_limits<int16_t>::max();
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            lo = std::numeric_limits<int32_t>::min();
            hi = std::numeric_limits<int32_t>::max();
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return;
        default:
            ref.raise("internal error: non-integer dtype");
    }
    if (value < lo || value > hi) {
        ref.raise("value " + std::to_string(value) + " is out of range for " +
                  elementTypeName(type));
    }
}

double requireDouble(zval *value, const ElementRef &ref) {
    ZVAL_DEREF(value);
    switch (Z_TYPE_P(value)) {
        case IS_LONG:
            return static_cast<double>(Z_LVAL_P(value));
        case IS_DOUBLE:
            return Z_DVAL_P(value);
        case IS_TRUE:
            return 1.0;
        case IS_FALSE:
            return 0.0;
        default:
            ref.raise(std::string("cannot convert ") +
                      zend_zval_type_name(value) +
                      " to a floating point tensor element");
    }
}

int64_t requireInteger(zval *value, const ElementRef &ref) {
    ZVAL_DEREF(value);
    switch (Z_TYPE_P(value)) {
        case IS_LONG:
            return static_cast<int64_t>(Z_LVAL_P(value));
        case IS_TRUE:
            return 1;
        case IS_FALSE:
            return 0;
        case IS_DOUBLE: {
            double d = Z_DVAL_P(value);
            if (!std::isfinite(d)) {
                ref.raise("non-finite float cannot be converted to an integer "
                          "tensor");
            }
            if (std::floor(d) != d) {
                ref.raise("value " + formatDouble(d) +
                          " is not an integer and would lose precision when "
                          "converted to an integer tensor");
            }
            if (d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
                ref.raise("value " + formatDouble(d) + " is out of int64 range");
            }
            return static_cast<int64_t>(d);
        }
        default:
            ref.raise(std::string("cannot convert ") +
                      zend_zval_type_name(value) +
                      " to an integer tensor element");
    }
}

void appendScalar(zval *value, Tensor &tensor, const ElementRef &ref) {
    ZVAL_DEREF(value);

    switch (tensor.type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
            // Policy: float tensors may lose precision (normal for ML models),
            // but a finite double must never silently overflow to infinity.
            double d = requireDouble(value, ref);
            float f = static_cast<float>(d);
            if (std::isfinite(d) && !std::isfinite(f)) {
                ref.raise("value " + formatDouble(d) + " overflows float32");
            }
            appendRaw(tensor, f);
            return;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: {
            // Integer -> double beyond 2^53 loses precision; accepted by
            // policy, never an overflow for a 64-bit PHP int.
            appendRaw(tensor, requireDouble(value, ref));
            return;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
            int64_t v = requireInteger(value, ref);
            checkIntRange(v, tensor.type, ref);
            switch (tensor.type) {
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
                    appendRaw(tensor, static_cast<int8_t>(v));
                    return;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
                    appendRaw(tensor, static_cast<uint8_t>(v));
                    return;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
                    appendRaw(tensor, static_cast<int16_t>(v));
                    return;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                    appendRaw(tensor, static_cast<int32_t>(v));
                    return;
                default:
                    appendRaw(tensor, v);
                    return;
            }
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: {
            bool b = false;
            switch (Z_TYPE_P(value)) {
                case IS_TRUE:
                    b = true;
                    break;
                case IS_FALSE:
                    b = false;
                    break;
                case IS_LONG: {
                    zend_long v = Z_LVAL_P(value);
                    if (v != 0 && v != 1) {
                        ref.raise("value " + std::to_string(v) +
                                  " cannot be converted to bool without loss; "
                                  "only 0 and 1 are accepted");
                    }
                    b = v == 1;
                    break;
                }
                case IS_DOUBLE: {
                    double d = Z_DVAL_P(value);
                    if (d != 0.0 && d != 1.0) {
                        ref.raise("value " + formatDouble(d) +
                                  " cannot be converted to bool without loss; "
                                  "only 0.0 and 1.0 are accepted");
                    }
                    b = d == 1.0;
                    break;
                }
                default:
                    ref.raise(std::string("cannot convert ") +
                              zend_zval_type_name(value) +
                              " to a bool tensor element");
            }
            appendRaw(tensor, static_cast<uint8_t>(b ? 1 : 0));
            return;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: {
            if (Z_TYPE_P(value) != IS_STRING) {
                ref.raise(std::string("cannot convert ") +
                          zend_zval_type_name(value) +
                          " to a string tensor element; values must already be "
                          "PHP strings");
            }
            tensor.strings.emplace_back(Z_STRVAL_P(value), Z_STRLEN_P(value));
            return;
        }
        default:
            ref.raise("unsupported tensor element type");
    }
}

/**
 * Error site for one element of a *leaf* list, where the only index still
 * missing from the path is the element's own.
 *
 * `trail` is used when the walker already pushed every ancestor index (the
 * `fromArray()` path); `base` + `index` is used for flat lists (`values[n]`).
 * As with ElementRef, the string is assembled only when an error is raised.
 */
struct LeafScope {
    const std::vector<size_t> *trail = nullptr;
    const char *base = "value";

    ElementRef ref(size_t index) const {
        return trail != nullptr ? ElementRef(*trail, index)
                                : ElementRef(base, index);
    }

    [[noreturn]] void raise(size_t index, const std::string &message) const {
        throw ConversionError(ref(index).describe() + ": " + message);
    }
};

/** Integer leaf writer shared by every integer dtype. */
template <typename T, bool CHECK_RANGE>
void writeIntegerLeaf(zend_array *ht, uint8_t *out,
                      ONNXTensorElementDataType type, int64_t lo, int64_t hi,
                      const LeafScope &scope) {
    size_t index = 0;
    zval *item;
    ZEND_HASH_FOREACH_VAL(ht, item) {
        ZVAL_DEREF(item);
        int64_t v;
        if (Z_TYPE_P(item) == IS_LONG) {
            v = static_cast<int64_t>(Z_LVAL_P(item));
        } else {
            v = requireInteger(item, scope.ref(index));
        }
        if constexpr (CHECK_RANGE) {
            if (v < lo || v > hi) {
                scope.raise(index, "value " + std::to_string(v) +
                                       " is out of range for " +
                                       elementTypeName(type));
            }
        }
        T converted = static_cast<T>(v);
        std::memcpy(out + index * sizeof(T), &converted, sizeof(T));
        ++index;
    } ZEND_HASH_FOREACH_END();
}

/**
 * Leaf writer: writes the payload straight into `tensor` with one type
 * dispatch per list instead of one per element.
 *
 * The list may be *packed* or a hash table that is still a list — a plain
 * `array_is_list()` guarantee, not a packed-layout one: an array that once
 * held a string key keeps its hash representation after the key is removed.
 * `ZEND_HASH_FOREACH_VAL` walks both layouts in insertion order, which for a
 * list is exactly key order 0..n-1, so this writer never assumes packed
 * storage.
 *
 * Semantics are identical to `appendScalar()`; the slow branches (bool,
 * string, mixed PHP types) fall back to the same helpers, so error messages
 * and range/overflow checks stay byte-for-byte the same.
 */
void appendLeaf(zend_array *ht, size_t count, Tensor &tensor,
                const LeafScope &scope) {
    ONNXTensorElementDataType type = tensor.type;
    size_t index = 0;
    zval *item;

    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
        tensor.strings.reserve(tensor.strings.size() + count);
        ZEND_HASH_FOREACH_VAL(ht, item) {
            ZVAL_DEREF(item);
            if (Z_TYPE_P(item) != IS_STRING) {
                scope.raise(index, std::string("cannot convert ") +
                                       zend_zval_type_name(item) +
                                       " to a string tensor element; values "
                                       "must already be PHP strings");
            }
            tensor.strings.emplace_back(Z_STRVAL_P(item), Z_STRLEN_P(item));
            ++index;
        }
        ZEND_HASH_FOREACH_END();
        return;
    }

    size_t element_size = elementByteSize(type);
    if (count != 0 &&
        element_size > std::numeric_limits<size_t>::max() / count) {
        throw ConversionError("tensor payload size overflows size_t");
    }
    size_t offset = tensor.data.size();
    tensor.data.resize(offset + count * element_size);
    uint8_t *out = tensor.data.data() + offset;

    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
            ZEND_HASH_FOREACH_VAL(ht, item) {
                ZVAL_DEREF(item);
                double d;
                if (Z_TYPE_P(item) == IS_DOUBLE) {
                    d = Z_DVAL_P(item);
                } else if (Z_TYPE_P(item) == IS_LONG) {
                    d = static_cast<double>(Z_LVAL_P(item));
                } else {
                    d = requireDouble(item, scope.ref(index));
                }
                float f = static_cast<float>(d);
                if (std::isfinite(d) && !std::isfinite(f)) {
                    scope.raise(index, "value " + formatDouble(d) +
                                           " overflows float32");
                }
                /* memcpy instead of a store through float*: the payload is
                 * uint8_t storage, and a typed store would violate strict
                 * aliasing (compilers may reorder or widen it). */
                std::memcpy(out + index * sizeof(float), &f, sizeof(float));
                ++index;
            }
            ZEND_HASH_FOREACH_END();
            return;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: {
            ZEND_HASH_FOREACH_VAL(ht, item) {
                ZVAL_DEREF(item);
                double d;
                if (Z_TYPE_P(item) == IS_DOUBLE) {
                    d = Z_DVAL_P(item);
                } else if (Z_TYPE_P(item) == IS_LONG) {
                    d = static_cast<double>(Z_LVAL_P(item));
                } else {
                    d = requireDouble(item, scope.ref(index));
                }
                std::memcpy(out + index * sizeof(double), &d, sizeof(double));
                ++index;
            }
            ZEND_HASH_FOREACH_END();
            return;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
            writeIntegerLeaf<int8_t, true>(
                ht, out, type, std::numeric_limits<int8_t>::min(),
                std::numeric_limits<int8_t>::max(), scope);
            return;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            writeIntegerLeaf<uint8_t, true>(
                ht, out, type, 0, std::numeric_limits<uint8_t>::max(),
                scope);
            return;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
            writeIntegerLeaf<int16_t, true>(
                ht, out, type, std::numeric_limits<int16_t>::min(),
                std::numeric_limits<int16_t>::max(), scope);
            return;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            writeIntegerLeaf<int32_t, true>(
                ht, out, type, std::numeric_limits<int32_t>::min(),
                std::numeric_limits<int32_t>::max(), scope);
            return;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            writeIntegerLeaf<int64_t, false>(ht, out, type, 0, 0, scope);
            return;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: {
            uint8_t *dst = out;
            ZEND_HASH_FOREACH_VAL(ht, item) {
                ZVAL_DEREF(item);
                uint8_t b;
                switch (Z_TYPE_P(item)) {
                    case IS_TRUE:
                        b = 1;
                        break;
                    case IS_FALSE:
                        b = 0;
                        break;
                    case IS_LONG: {
                        zend_long v = Z_LVAL_P(item);
                        if (v != 0 && v != 1) {
                            scope.raise(index, "value " + std::to_string(v) +
                                                   " cannot be converted to "
                                                   "bool without loss; only 0 "
                                                   "and 1 are accepted");
                        }
                        b = v == 1 ? 1 : 0;
                        break;
                    }
                    case IS_DOUBLE: {
                        double d = Z_DVAL_P(item);
                        if (d != 0.0 && d != 1.0) {
                            scope.raise(index,
                                        "value " + formatDouble(d) +
                                            " cannot be converted to bool "
                                            "without loss; only 0.0 and 1.0 "
                                            "are accepted");
                        }
                        b = d == 1.0 ? 1 : 0;
                        break;
                    }
                    default:
                        scope.raise(index, std::string("cannot convert ") +
                                               zend_zval_type_name(item) +
                                               " to a bool tensor element");
                }
                dst[index] = b;
                ++index;
            }
            ZEND_HASH_FOREACH_END();
            return;
        }
        default:
            throw ConversionError("unsupported tensor element type");
    }
}

/** Second pass: copies values in row-major order after the shape is known. */
void flattenValue(zval *value, size_t depth, Tensor &tensor,
                  const std::vector<int64_t> &shape,
                  std::vector<size_t> &trail) {
    ZVAL_DEREF(value);

    if (depth == shape.size()) {
        appendScalar(value, tensor, ElementRef(trail));
        return;
    }

    if (Z_TYPE_P(value) != IS_ARRAY) {
        ElementRef(trail).raise("expected a nested array for dimension " +
                                std::to_string(depth) + ", got " +
                                zend_zval_type_name(value));
    }

    zend_array *ht = Z_ARRVAL_P(value);
    size_t count = zend_hash_num_elements(ht);
    size_t expected = static_cast<size_t>(shape[depth]);
    if (count != expected) {
        ElementRef(trail).raise("expected " + std::to_string(expected) +
                                " elements at dimension " +
                                std::to_string(depth) + ", got " +
                                std::to_string(count));
    }

    /* Leaf list: both passes already proved this is a list and matched the
     * dimension, so the whole level is written in one typed pass.  The writer
     * accepts hash-represented lists too, so no packed-layout check here. */
    if (depth + 1 == shape.size()) {
        LeafScope scope;
        scope.trail = &trail;
        appendLeaf(ht, count, tensor, scope);
        return;
    }

    size_t index = 0;
    zval *item;
    ZEND_HASH_FOREACH_VAL(ht, item) {
        trail.push_back(index);
        flattenValue(item, depth + 1, tensor, shape, trail);
        trail.pop_back();
        ++index;
    } ZEND_HASH_FOREACH_END();
}

}  // namespace

void zvalToTensor(zval *value, Tensor &tensor, const ConvertOptions &options) {
    if (value == nullptr) {
        throw ConversionError("value: expected a PHP value, got null pointer");
    }

    ScalarFlags flags;
    std::vector<size_t> trail;
    std::vector<int64_t> shape = inspectValue(value, 0, flags, trail);

    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (options.dtype.has_value()) {
        type = *options.dtype;
    } else {
        type = inferElementType(flags);
    }

    if (!isSupportedElementsType(type)) {
        throw ConversionError(std::string("dtype \"") + elementTypeName(type) +
                              "\" is not supported by this extension build");
    }

    Tensor result;
    result.type = type;
    result.shape = std::move(shape);

    size_t reserved = result.elementCount();
    if (!result.isStringTensor()) {
        size_t element_size = elementByteSize(type);
        if (reserved != 0 &&
            element_size > std::numeric_limits<size_t>::max() / reserved) {
            throw ConversionError("tensor payload size overflows size_t");
        }
        result.data.reserve(reserved * element_size);
    } else {
        result.strings.reserve(reserved);
    }

    flattenValue(value, 0, result, result.shape, trail);
    result.validate();

    tensor = std::move(result);
}

/**
 * Converts a flat PHP list into a rank-1 tensor.
 *
 * No shape inference, no recursion and no per-element path string: the shape
 * is `[count]` and element errors are reported as `values[n]`.  Callers that
 * need another layout call `Tensor::reshape()` afterwards, which only rewrites
 * the shape metadata as long as the element count matches.
 */
void zvalListToTensor(zval *value, Tensor &tensor, const ConvertOptions &options) {
    if (value == nullptr) {
        throw ConversionError(
            "values: expected a flat list of scalars, got a null pointer");
    }
    ZVAL_DEREF(value);
    if (Z_TYPE_P(value) != IS_ARRAY) {
        throw ConversionError(std::string("values: expected a flat list of "
                                          "scalars, got ") +
                              zend_zval_type_name(value));
    }

    zend_array *ht = Z_ARRVAL_P(value);
    if (!isListArray(ht)) {
        throw ConversionError(
            "values: expected a list with sequential integer keys starting at "
            "0; sparse or associative arrays are not supported");
    }

    size_t count = zend_hash_num_elements(ht);
    zval *item;

    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (options.dtype.has_value()) {
        type = *options.dtype;
    } else {
        ScalarFlags flags;
        size_t index = 0;
        ZEND_HASH_FOREACH_VAL(ht, item) {
            ZVAL_DEREF(item);
            if (Z_TYPE_P(item) == IS_ARRAY) {
                throw ConversionError(
                    "values[" + std::to_string(index) +
                    "]: nested arrays are not allowed; pass a flat list, or "
                    "use fromArray()");
            }
            recordScalarType(item, flags, ElementRef("values", index));
            ++index;
        }
        ZEND_HASH_FOREACH_END();
        type = inferElementType(flags);
    }

    if (!isSupportedElementsType(type)) {
        throw ConversionError(std::string("dtype \"") + elementTypeName(type) +
                              "\" is not supported by this extension build");
    }

    Tensor result;
    result.type = type;
    result.shape.push_back(static_cast<int64_t>(count));

    if (!result.isStringTensor()) {
        size_t element_size = elementByteSize(type);
        if (count != 0 &&
            element_size > std::numeric_limits<size_t>::max() / count) {
            throw ConversionError("tensor payload size overflows size_t");
        }
        result.data.reserve(count * element_size);
    } else {
        result.strings.reserve(count);
    }

    /* With an explicit dtype the inference pass above did not run, so nested
     * arrays have to be rejected here; the leaf writer below cannot see
     * them. */
    if (options.dtype.has_value()) {
        size_t index = 0;
        zval *item;
        ZEND_HASH_FOREACH_VAL(ht, item) {
            ZVAL_DEREF(item);
            if (Z_TYPE_P(item) == IS_ARRAY) {
                throw ConversionError(
                    "values[" + std::to_string(index) +
                    "]: nested arrays are not allowed; pass a flat list, or "
                    "use fromArray()");
            }
            ++index;
        }
        ZEND_HASH_FOREACH_END();
    }

    LeafScope scope;
    scope.base = "values";
    appendLeaf(ht, count, result, scope);

    result.validate();
    tensor = std::move(result);
}

void zvalScalarToTensor(zval *value, Tensor &tensor,
                        const ConvertOptions &options) {
    if (value == nullptr) {
        throw ConversionError("value: expected a PHP value, got null pointer");
    }
    ZVAL_DEREF(value);
    if (Z_TYPE_P(value) == IS_ARRAY) {
        throw ConversionError("value: expected a scalar, got an array");
    }

    ScalarFlags flags;
    recordScalarType(value, flags, ElementRef("value"));

    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (options.dtype.has_value()) {
        type = *options.dtype;
    } else {
        type = inferElementType(flags);
    }
    if (!isSupportedElementsType(type)) {
        throw ConversionError(std::string("dtype \"") + elementTypeName(type) +
                              "\" is not supported by this extension build");
    }

    Tensor result;
    result.type = type;
    if (result.isStringTensor()) {
        result.strings.reserve(1);
    } else {
        result.data.reserve(elementByteSize(type));
    }
    appendScalar(value, result, ElementRef("value"));
    result.validate();

    tensor = std::move(result);
}

}  // namespace php_ort
