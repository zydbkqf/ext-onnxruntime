/*
 * Cross-module core API bridge.
 *
 * This file sits beside the existing Session/Tensor implementation and only
 * delegates to it.  It owns the opaque handles exposed through the v1 C
 * table in php_ort_core_api.h; the core's Zend-facing objects are untouched.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#define PHP_ORT_BUILDING_CORE 1
#include "../include/php_ort_core_api.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "php.h"
}

// PHP defines snprintf as a macro; ORT's C++ headers use std::snprintf.
#pragma push_macro("snprintf")
#undef snprintf
#include "core_api.h"
#include "onnx_tensor.h"
#include "io_binding.h"
#include "device_tensor.h"
#pragma pop_macro("snprintf")

namespace php_ort {
namespace {

struct CoreTensor {
    Tensor tensor;
};

php_ort_tensor_t wrapTensor(Tensor &&tensor) {
    return reinterpret_cast<php_ort_tensor_t>(new CoreTensor{std::move(tensor)});
}

int setErr(char **err, const std::string &message) {
    if (err != nullptr) {
        delete[] *err;
        *err = new char[message.size() + 1];
        std::memcpy(*err, message.c_str(), message.size() + 1);
    }
    return -1;
}

SessionState *stateOf(php_ort_session_t session) {
    return reinterpret_cast<SessionState *>(session);
}

CoreTensor *tensorOf(php_ort_tensor_t tensor) {
    return reinterpret_cast<CoreTensor *>(tensor);
}

SessionState *checkedSession(php_ort_session_t session, char **err) {
    if (session == nullptr) {
        setErr(err, "null session handle");
        return nullptr;
    }
    return stateOf(session);
}

CoreTensor *checkedTensor(php_ort_tensor_t tensor, char **err) {
    if (tensor == nullptr) {
        setErr(err, "null tensor handle");
        return nullptr;
    }
    return tensorOf(tensor);
}

IoBindingState *checkedBinding(php_ort_iobinding_t binding, char **err) {
    if (binding == nullptr) {
        setErr(err, "null I/O binding handle");
        return nullptr;
    }
    return reinterpret_cast<IoBindingState *>(binding);
}

DeviceTensor *checkedDevt(php_ort_devicetensor_t tensor, char **err) {
    if (tensor == nullptr) {
        setErr(err, "null device tensor handle");
        return nullptr;
    }
    return reinterpret_cast<DeviceTensor *>(tensor);
}

Tensor tensorFromDesc(const php_ort_tensor_desc_t &desc) {
    Tensor tensor;
    tensor.type = static_cast<ONNXTensorElementDataType>(desc.dtype);
    tensor.shape.assign(desc.shape, desc.shape + desc.rank);

    if (tensor.isStringTensor()) {
        throw ConversionError(
            "string tensors are not accepted through the core raw-buffer boundary");
    }
    if (desc.data != nullptr && desc.data_size != 0) {
        const auto *begin = static_cast<const uint8_t *>(desc.data);
        tensor.data.assign(begin, begin + desc.data_size);
    }
    tensor.validate();
    return tensor;
}

BufferOptions optionsFromAbi(const php_ort_tensor_options_v1 *opts) {
    BufferOptions out;
    if (opts == nullptr) {
        return out;
    }
    out.hwc = (opts->layout == PHP_ORT_LAYOUT_HWC);
    out.source_type = static_cast<ONNXTensorElementDataType>(opts->source_type);
    out.target_type = static_cast<ONNXTensorElementDataType>(opts->target_type);
    out.scale = opts->scale;
    if (opts->mean != nullptr && opts->channels > 0) {
        out.mean.assign(opts->mean, opts->mean + opts->channels);
    }
    if (opts->std != nullptr && opts->channels > 0) {
        out.std.assign(opts->std, opts->std + opts->channels);
    }
    return out;
}

int wrapOutputs(std::vector<Tensor> results, php_ort_tensor_t **outputs,
                size_t *output_count) {
    auto *handles = new php_ort_tensor_t[results.size()];
    for (size_t i = 0; i < results.size(); ++i) {
        handles[i] = wrapTensor(std::move(results[i]));
    }
    *outputs = handles;
    *output_count = results.size();
    return PHP_ORT_OK;
}

}  // namespace

/* -------------------------------------------------------------------------- */
/* Session resolution and metadata                                             */
/* -------------------------------------------------------------------------- */

php_ort_session_t api_session_from_zval(void *session_zval, char **err) {
    try {
        SessionState *state = resolveSessionFromZval(static_cast<zval *>(session_zval));
        return reinterpret_cast<php_ort_session_t>(state);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return nullptr;
    } catch (...) {
        setErr(err, "unknown session resolution error");
        return nullptr;
    }
}

size_t api_input_count(php_ort_session_t session, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return 0;
    }
    try {
        return state->inputs().size();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return 0;
    } catch (...) {
        setErr(err, "unknown input count error");
        return 0;
    }
}

size_t api_output_count(php_ort_session_t session, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return 0;
    }
    try {
        return state->outputs().size();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return 0;
    } catch (...) {
        setErr(err, "unknown output count error");
        return 0;
    }
}

const char *api_input_name(php_ort_session_t session, size_t index, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return nullptr;
    }
    try {
        const auto &inputs = state->inputs();
        if (index >= inputs.size()) {
            throw ConversionError("input index out of range");
        }
        return inputs[index].name.c_str();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return nullptr;
    } catch (...) {
        setErr(err, "unknown input name error");
        return nullptr;
    }
}

const char *api_output_name(php_ort_session_t session, size_t index, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return nullptr;
    }
    try {
        const auto &outputs = state->outputs();
        if (index >= outputs.size()) {
            throw ConversionError("output index out of range");
        }
        return outputs[index].name.c_str();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return nullptr;
    } catch (...) {
        setErr(err, "unknown output name error");
        return nullptr;
    }
}

int32_t api_input_dtype(php_ort_session_t session, size_t index, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return 0;
    }
    try {
        const auto &inputs = state->inputs();
        if (index >= inputs.size()) {
            throw ConversionError("input index out of range");
        }
        return static_cast<int32_t>(inputs[index].type);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return 0;
    } catch (...) {
        setErr(err, "unknown input dtype error");
        return 0;
    }
}

int32_t api_output_dtype(php_ort_session_t session, size_t index, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return 0;
    }
    try {
        const auto &outputs = state->outputs();
        if (index >= outputs.size()) {
            throw ConversionError("output index out of range");
        }
        return static_cast<int32_t>(outputs[index].type);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return 0;
    } catch (...) {
        setErr(err, "unknown output dtype error");
        return 0;
    }
}

const int64_t *api_input_shape(php_ort_session_t session, size_t index,
                               size_t *out_rank, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        *out_rank = 0;
        return nullptr;
    }
    try {
        const auto &inputs = state->inputs();
        if (index >= inputs.size()) {
            throw ConversionError("input index out of range");
        }
        *out_rank = inputs[index].shape.size();
        return inputs[index].shape.data();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        *out_rank = 0;
        return nullptr;
    } catch (...) {
        setErr(err, "unknown input shape error");
        *out_rank = 0;
        return nullptr;
    }
}

const int64_t *api_output_shape(php_ort_session_t session, size_t index,
                               size_t *out_rank, char **err) {
    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        *out_rank = 0;
        return nullptr;
    }
    try {
        const auto &outputs = state->outputs();
        if (index >= outputs.size()) {
            throw ConversionError("output index out of range");
        }
        *out_rank = outputs[index].shape.size();
        return outputs[index].shape.data();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        *out_rank = 0;
        return nullptr;
    } catch (...) {
        setErr(err, "unknown output shape error");
        *out_rank = 0;
        return nullptr;
    }
}

/* -------------------------------------------------------------------------- */
/* Inference                                                                  */
/* -------------------------------------------------------------------------- */

int api_run(php_ort_session_t session, const php_ort_tensor_desc_t *inputs,
            size_t input_count, php_ort_tensor_t **outputs, size_t *output_count,
            char **err) {
    if (outputs == nullptr || output_count == nullptr) {
        return setErr(err, "run: output arguments are null");
    }
    if (input_count > 0 && inputs == nullptr) {
        return setErr(err, "run: null input descriptors");
    }
    *outputs = nullptr;
    *output_count = 0;

    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return -1;
    }

    try {
        std::vector<Tensor> owned;
        owned.reserve(input_count);
        std::vector<const Tensor *> refs;
        refs.reserve(input_count);

        for (size_t i = 0; i < input_count; ++i) {
            owned.emplace_back(tensorFromDesc(inputs[i]));
            refs.push_back(&owned.back());
        }

        std::vector<Tensor> results = state->run(refs);
        return wrapOutputs(std::move(results), outputs, output_count);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown inference error");
        return -1;
    }
}

int api_tensor_from_buffer(const void *data, size_t data_size,
                           const int64_t *shape, size_t rank,
                           const php_ort_tensor_options_v1 *options,
                           php_ort_tensor_t *out_tensor, char **err) {
    if (out_tensor == nullptr) {
        return setErr(err, "tensor_from_buffer: out_tensor slot is null");
    }
    *out_tensor = nullptr;
    if (data == nullptr && data_size != 0) {
        return setErr(err, "tensor_from_buffer: null tensor data");
    }
    if (shape == nullptr && rank != 0) {
        return setErr(err, "tensor_from_buffer: null shape");
    }
    if (options != nullptr) {
        if (options->struct_size < sizeof(*options)) {
            return setErr(err,
                "tensor_from_buffer: options struct is smaller than the v1 "
                "layout");
        }
        if (options->abi_version != PHP_ORT_CORE_ABI_VERSION) {
            return setErr(err,
                "tensor_from_buffer: unsupported options ABI version");
        }
    }
    try {
        std::vector<int64_t> shape_vec(shape, shape + rank);
        BufferOptions opts = optionsFromAbi(options);
        Tensor tensor = tensorFromBuffer(data, data_size, shape_vec, opts);
        *out_tensor = wrapTensor(std::move(tensor));
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown tensor build error");
        return -1;
    }
}

int api_session_run(php_ort_session_t session,
                    const php_ort_tensor_t *inputs, size_t input_count,
                    php_ort_tensor_t **outputs, size_t *output_count,
                    char **err) {
    if (outputs == nullptr || output_count == nullptr) {
        return setErr(err, "session_run: output arguments are null");
    }
    if (input_count > 0 && inputs == nullptr) {
        return setErr(err, "session_run: null input handles");
    }
    *outputs = nullptr;
    *output_count = 0;

    SessionState *state = checkedSession(session, err);
    if (state == nullptr) {
        return -1;
    }

    try {
        std::vector<const Tensor *> refs;
        refs.reserve(input_count);
        for (size_t i = 0; i < input_count; ++i) {
            CoreTensor *handle = checkedTensor(inputs[i], err);
            if (handle == nullptr) {
                return -1;  /* outputs remain empty; inputs stay caller-owned */
            }
            refs.push_back(&handle->tensor);
        }

        std::vector<Tensor> results = state->run(refs);
        return wrapOutputs(std::move(results), outputs, output_count);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown inference error");
        return -1;
    }
}

/* -------------------------------------------------------------------------- */
/* Output tensor accessors                                                     */
/* -------------------------------------------------------------------------- */

int32_t api_tensor_dtype(php_ort_tensor_t tensor, char **err) {
    CoreTensor *handle = checkedTensor(tensor, err);
    if (handle == nullptr) {
        return 0;
    }
    try {
        return static_cast<int32_t>(handle->tensor.type);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return 0;
    } catch (...) {
        setErr(err, "unknown tensor dtype error");
        return 0;
    }
}

const int64_t *api_tensor_shape(php_ort_tensor_t tensor, size_t *out_rank,
                               char **err) {
    CoreTensor *handle = checkedTensor(tensor, err);
    if (handle == nullptr) {
        *out_rank = 0;
        return nullptr;
    }
    try {
        const Tensor &t = handle->tensor;
        *out_rank = t.shape.size();
        return t.shape.data();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        *out_rank = 0;
        return nullptr;
    } catch (...) {
        setErr(err, "unknown tensor shape error");
        *out_rank = 0;
        return nullptr;
    }
}

int api_tensor_is_string(php_ort_tensor_t tensor, int *out_flag, char **err) {
    CoreTensor *handle = checkedTensor(tensor, err);
    if (handle == nullptr) {
        *out_flag = 0;
        return -1;
    }
    try {
        *out_flag = handle->tensor.isStringTensor() ? 1 : 0;
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown tensor type error");
        return -1;
    }
}

const void *api_tensor_bytes(php_ort_tensor_t tensor, size_t *out_size,
                            char **err) {
    CoreTensor *handle = checkedTensor(tensor, err);
    if (handle == nullptr) {
        *out_size = 0;
        return nullptr;
    }
    try {
        const Tensor &t = handle->tensor;
        if (t.isStringTensor()) {
            throw ConversionError("tensor bytes are not available for string tensors");
        }
        *out_size = t.dataSize();
        return t.dataPointer();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        *out_size = 0;
        return nullptr;
    } catch (...) {
        setErr(err, "unknown tensor bytes error");
        *out_size = 0;
        return nullptr;
    }
}

void api_tensor_release(php_ort_tensor_t tensor) {
    if (tensor == nullptr) {
        return;
    }
    delete tensorOf(tensor);
}

void api_outputs_release(php_ort_tensor_t *outputs, size_t count) {
    if (outputs == nullptr) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        api_tensor_release(outputs[i]);
    }
    delete[] outputs;
}

void api_err_release(char *err) {
    delete[] err;
}

/* -------------------------------------------------------------------------- */
/* IoBinding                                                                   */
/* -------------------------------------------------------------------------- */

php_ort_iobinding_t api_iobinding_from_zval(void *binding_zval, char **err) {
    try {
        IoBindingState *state =
            resolveIoBindingFromZval(static_cast<zval *>(binding_zval));
        return reinterpret_cast<php_ort_iobinding_t>(state);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return nullptr;
    } catch (...) {
        setErr(err, "unknown I/O binding resolution error");
        return nullptr;
    }
}

int api_binding_bind_input(php_ort_iobinding_t binding, const char *name,
                           const php_ort_tensor_desc_t *input, char **err) {
    IoBindingState *b = checkedBinding(binding, err);
    if (b == nullptr) {
        return -1;
    }
    if (name == nullptr) {
        return setErr(err, "bind input: null name");
    }
    if (input == nullptr) {
        return setErr(err, "bind input: null descriptor");
    }
    try {
        Tensor tensor = tensorFromDesc(*input);
        b->bindInput(std::string(name), tensor);
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown bind input error");
        return -1;
    }
}

int api_binding_bind_output(php_ort_iobinding_t binding, const char *name,
                            char **err) {
    IoBindingState *b = checkedBinding(binding, err);
    if (b == nullptr) {
        return -1;
    }
    if (name == nullptr) {
        return setErr(err, "bind output: null name");
    }
    try {
        b->bindOutput(std::string(name));
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown bind output error");
        return -1;
    }
}

int api_binding_bind_output_buffer(php_ort_iobinding_t binding, const char *name,
                                   const php_ort_tensor_desc_t *buffer,
                                   char **err) {
    IoBindingState *b = checkedBinding(binding, err);
    if (b == nullptr) {
        return -1;
    }
    if (name == nullptr) {
        return setErr(err, "bind output buffer: null name");
    }
    if (buffer == nullptr) {
        return setErr(err, "bind output buffer: null descriptor");
    }
    try {
        Tensor tensor = tensorFromDesc(*buffer);
        b->bindOutputBuffer(std::string(name), tensor);
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown bind output buffer error");
        return -1;
    }
}

int api_binding_get_outputs(php_ort_iobinding_t binding,
                            php_ort_tensor_t **outputs, size_t *output_count,
                            char **err) {
    if (outputs == nullptr || output_count == nullptr) {
        return setErr(err, "get outputs: null arguments");
    }
    *outputs = nullptr;
    *output_count = 0;

    IoBindingState *b = checkedBinding(binding, err);
    if (b == nullptr) {
        return -1;
    }
    try {
        std::vector<Tensor> outs = b->outputs();
        return wrapOutputs(std::move(outs), outputs, output_count);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown binding outputs error");
        return -1;
    }
}

/* -------------------------------------------------------------------------- */
/* DeviceTensor                                                                */
/* -------------------------------------------------------------------------- */

php_ort_devicetensor_t api_devicetensor_from_zval(void *tensor_zval, char **err) {
    try {
        DeviceTensor *tensor =
            resolveDeviceTensorFromZval(static_cast<zval *>(tensor_zval));
        return reinterpret_cast<php_ort_devicetensor_t>(tensor);
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return nullptr;
    } catch (...) {
        setErr(err, "unknown device tensor resolution error");
        return nullptr;
    }
}

int32_t api_devt_dtype(php_ort_devicetensor_t tensor, char **err) {
    DeviceTensor *d = checkedDevt(tensor, err);
    if (d == nullptr) {
        return 0;
    }
    try {
        return static_cast<int32_t>(d->type());
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return 0;
    } catch (...) {
        setErr(err, "unknown device tensor dtype error");
        return 0;
    }
}

const int64_t *api_devt_shape(php_ort_devicetensor_t tensor, size_t *out_rank,
                             char **err) {
    DeviceTensor *d = checkedDevt(tensor, err);
    if (d == nullptr) {
        *out_rank = 0;
        return nullptr;
    }
    try {
        *out_rank = d->shape().size();
        return d->shape().data();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        *out_rank = 0;
        return nullptr;
    } catch (...) {
        setErr(err, "unknown device tensor shape error");
        *out_rank = 0;
        return nullptr;
    }
}

const char *api_devt_memory_type(php_ort_devicetensor_t tensor, char **err) {
    DeviceTensor *d = checkedDevt(tensor, err);
    if (d == nullptr) {
        return nullptr;
    }
    try {
        return d->memoryType().c_str();
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return nullptr;
    } catch (...) {
        setErr(err, "unknown device tensor memory type error");
        return nullptr;
    }
}

int api_devt_copy_from(php_ort_devicetensor_t tensor,
                       const php_ort_tensor_desc_t *source, char **err) {
    DeviceTensor *d = checkedDevt(tensor, err);
    if (d == nullptr) {
        return -1;
    }
    if (source == nullptr) {
        return setErr(err, "device copy from: null source descriptor");
    }
    try {
        Tensor source_tensor = tensorFromDesc(*source);
        d->copyFrom(source_tensor);
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown device copy from error");
        return -1;
    }
}

int api_devt_copy_to(php_ort_devicetensor_t tensor, php_ort_tensor_t *out,
                    char **err) {
    DeviceTensor *d = checkedDevt(tensor, err);
    if (d == nullptr) {
        return -1;
    }
    if (out == nullptr) {
        return setErr(err, "device copy to: null output slot");
    }
    try {
        Tensor result = d->copyTo();
        *out = wrapTensor(std::move(result));
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown device copy to error");
        return -1;
    }
}

int api_devt_copy_from_device(php_ort_devicetensor_t tensor,
                              php_ort_devicetensor_t source, char **err) {
    DeviceTensor *d = checkedDevt(tensor, err);
    if (d == nullptr) {
        return -1;
    }
    DeviceTensor *src = checkedDevt(source, err);
    if (src == nullptr) {
        return -1;
    }
    try {
        d->copyFromDevice(*src);
        return PHP_ORT_OK;
    } catch (const std::exception &e) {
        setErr(err, e.what());
        return -1;
    } catch (...) {
        setErr(err, "unknown device copy from device error");
        return -1;
    }
}

/* -------------------------------------------------------------------------- */
/* Table publication                                                           */
/* -------------------------------------------------------------------------- */

static php_ort_core_api_v1 core_table = {
    sizeof(php_ort_core_api_v1),
    PHP_ORT_CORE_ABI_VERSION,
    PHP_ORT_CAP_BUFFER_IO,

    api_session_from_zval,
    api_input_count,
    api_output_count,
    api_input_name,
    api_output_name,
    api_input_dtype,
    api_output_dtype,
    api_input_shape,
    api_output_shape,

    api_run,

    api_tensor_dtype,
    api_tensor_shape,
    api_tensor_is_string,
    api_tensor_bytes,

    api_tensor_release,
    api_outputs_release,

    api_err_release,

    api_iobinding_from_zval,
    api_binding_bind_input,
    api_binding_bind_output,
    api_binding_bind_output_buffer,
    api_binding_get_outputs,

    api_devicetensor_from_zval,
    api_devt_dtype,
    api_devt_shape,
    api_devt_memory_type,
    api_devt_copy_from,
    api_devt_copy_to,
    api_devt_copy_from_device,

    api_tensor_from_buffer,
    api_session_run,
};

void registerCoreApi() {
    /* The table is static storage; this hook exists for future per-module
     * setup (e.g. recording the module handle for satellite symbol lookup). */
}

}  // namespace php_ort

/* C-linkage entry point: satellites resolve this plain symbol by name with
 * dlsym / GetProcAddress, so it must not be C++ mangled. */
extern "C" PHP_ORT_EXPORT
const php_ort_core_api_v1 *php_ort_get_core_api_v1(void) {
    return &php_ort::core_table;
}
