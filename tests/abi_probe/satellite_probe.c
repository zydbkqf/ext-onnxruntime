/*
 * Minimal satellite-side probe for the ext-onnxruntime core ABI.
 *
 * This stands in for the future ext-vision extension: it resolves the core
 * module the same way a second PHP extension would, through three tiers, and
 * validates the versioned table without calling any inference function.
 *
 * Tiers:
 *   1. module registry: locate the loaded "onnxruntime" module entry and dlsym
 *      its captured dlopen handle.
 *   2. global symbol: dlsym(RTLD_DEFAULT) when the core entry is absent or its
 *      handle was not captured.
 *   3. degrade: core is unavailable; record a clear state instead of crashing.
 *
 * The probe exposes one function, satellite_probe_report(), returning the tier
 * that resolved the core and the per-group pointer/version checks.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "php.h"
#include "zend_modules.h"
#include "zend_hash.h"
#include "dlfcn.h"
#include <math.h>
#include <string.h>

#include "php_ort_core_api.h"

#define SATELLITE_CORE_MODULE "onnxruntime"
#define SATELLITE_ENTRY       "php_ort_get_core_api_v1"

typedef enum {
    SATELLITE_CORE_UNAVAILABLE = 0,  /* tier 3: degraded */
    SATELLITE_CORE_MODULE_HANDLE = 1, /* tier 1: registry + handle */
    SATELLITE_CORE_GLOBAL_DLSYM = 2   /* tier 2: dlsym RTLD_DEFAULT */
} satellite_core_tier;

typedef struct {
    satellite_core_tier tier;
    const php_ort_core_api_v1 *api;
    int struct_size_ok;
    int abi_ok;
    int base_pointers_ok;
    int binding_pointers_ok;
    int device_pointers_ok;
    char message[256];
} satellite_probe_result;

static satellite_probe_result g_probe;

typedef const php_ort_core_api_v1 *(*satellite_entry_fn)(void);

/* Resolve the core entry pointer, recording which tier succeeded. */
static void *resolve_core_entry(satellite_core_tier *out_tier) {
    *out_tier = SATELLITE_CORE_UNAVAILABLE;

    /* Tier 1: loaded module registry -> captured dlopen handle. */
    zend_module_entry *core = (zend_module_entry *)zend_hash_str_find_ptr(
        &module_registry, SATELLITE_CORE_MODULE,
        sizeof(SATELLITE_CORE_MODULE) - 1);
    if (core != NULL && core->handle != NULL) {
        void *sym = dlsym(core->handle, SATELLITE_ENTRY);
        if (sym != NULL) {
            *out_tier = SATELLITE_CORE_MODULE_HANDLE;
            return sym;
        }
    }

    /* Tier 2: global symbol fallback. */
    void *sym = dlsym(RTLD_DEFAULT, SATELLITE_ENTRY);
    if (sym != NULL) {
        *out_tier = SATELLITE_CORE_GLOBAL_DLSYM;
        return sym;
    }

    return NULL;
}

static void validate_core_api(const php_ort_core_api_v1 *api) {
    g_probe.struct_size_ok = (api->struct_size == sizeof(php_ort_core_api_v1));
    g_probe.abi_ok = (api->abi_version == PHP_ORT_CORE_ABI_VERSION);

    g_probe.base_pointers_ok =
        api->session_from_zval != NULL &&
        api->run != NULL &&
        api->tensor_release != NULL &&
        api->outputs_release != NULL &&
        api->err_release != NULL &&
        api->tensor_from_buffer != NULL &&
        api->session_run != NULL;

    g_probe.binding_pointers_ok =
        api->iobinding_from_zval != NULL &&
        api->binding_bind_input != NULL &&
        api->binding_bind_output != NULL &&
        api->binding_bind_output_buffer != NULL &&
        api->binding_get_outputs != NULL;

    g_probe.device_pointers_ok =
        api->devicetensor_from_zval != NULL &&
        api->devt_dtype != NULL &&
        api->devt_shape != NULL &&
        api->devt_memory_type != NULL &&
        api->devt_copy_from != NULL &&
        api->devt_copy_to != NULL &&
        api->devt_copy_from_device != NULL;
}

PHP_MINIT_FUNCTION(satellite_probe) {
    g_probe.tier = SATELLITE_CORE_UNAVAILABLE;
    g_probe.api = NULL;
    g_probe.struct_size_ok = 0;
    g_probe.abi_ok = 0;
    g_probe.base_pointers_ok = 0;
    g_probe.binding_pointers_ok = 0;
    g_probe.device_pointers_ok = 0;
    g_probe.message[0] = '\0';

    satellite_core_tier tier;
    void *sym = resolve_core_entry(&tier);
    g_probe.tier = tier;

    if (sym == NULL) {
        snprintf(g_probe.message, sizeof(g_probe.message),
                 "core module not resolvable; satellite degrades");
        return SUCCESS;
    }

    satellite_entry_fn entry = (satellite_entry_fn)sym;
    g_probe.api = entry();
    if (g_probe.api == NULL) {
        g_probe.tier = SATELLITE_CORE_UNAVAILABLE;
        snprintf(g_probe.message, sizeof(g_probe.message),
                 "core entry returned a null table");
        return SUCCESS;
    }

    validate_core_api(g_probe.api);
    snprintf(g_probe.message, sizeof(g_probe.message),
             "core api resolved via tier %d", (int)g_probe.tier);
    return SUCCESS;
}

PHP_FUNCTION(satellite_probe_report) {
    array_init(return_value);
    add_assoc_long(return_value, "tier", (long)g_probe.tier);
    add_assoc_bool(return_value, "struct_size_ok", g_probe.struct_size_ok);
    add_assoc_bool(return_value, "abi_ok", g_probe.abi_ok);
    add_assoc_bool(return_value, "base_pointers_ok", g_probe.base_pointers_ok);
    add_assoc_bool(return_value, "binding_pointers_ok",
                   g_probe.binding_pointers_ok);
    add_assoc_bool(return_value, "device_pointers_ok",
                   g_probe.device_pointers_ok);
    add_assoc_string(return_value, "message", g_probe.message);
}

/*
 * Walk the cross-extension handle chain against a real Session object:
 *
 *   session_from_zval → tensor_from_buffer → session_run
 *     → tensor_shape / tensor_dtype / tensor_bytes
 *     → outputs_release / tensor_release
 *
 * This is the Spike stand-in for the future ext-vision pipeline; it does not
 * touch JPEG / PNG / YOLO.  It reports each stage and verifies the output
 * payload matches the input through the ABI boundary.
 */
PHP_FUNCTION(satellite_probe_chain) {
    zval *session_z = NULL;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(session_z)
    ZEND_PARSE_PARAMETERS_END();

    const php_ort_core_api_v1 *api = g_probe.api;
    php_ort_session_t sess = NULL;
    php_ort_tensor_t in = NULL;
    php_ort_tensor_t *outs = NULL;
    size_t outc = 0;
    char *err = NULL;
    int ok = 1;
    int session_resolved = 0;
    int input_built = 0;
    int run_ok = 0;
    int bytes_ok = 0;
    int released = 0;

    array_init(return_value);
    add_assoc_bool(return_value, "available", api != NULL);
    if (api == NULL) {
        add_assoc_string(return_value, "message", "core api unavailable");
        return;
    }

    sess = api->session_from_zval(session_z, &err);
    if (err != NULL) {
        add_assoc_string(return_value, "session_error", err);
        api->err_release(err);
        err = NULL;
    }
    if (sess == NULL) {
        ok = 0;
        goto chain_done;
    }
    session_resolved = 1;

    {
        float data[6] = {1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f};
        int64_t shape[2] = {2, 3};
        php_ort_tensor_options_v1 opts;
        memset(&opts, 0, sizeof(opts));
        opts.struct_size = sizeof(opts);
        opts.abi_version = PHP_ORT_CORE_ABI_VERSION;
        opts.layout = PHP_ORT_LAYOUT_NONE;
        opts.source_type = PHP_ORT_TENSOR_FLOAT;
        opts.target_type = PHP_ORT_TENSOR_FLOAT;
        opts.scale = 1.0;
        opts.channels = 0;

        int rc = api->tensor_from_buffer(data, sizeof(data), shape, 2, &opts,
                                          &in, &err);
        if (err != NULL) {
            add_assoc_string(return_value, "build_error", err);
            api->err_release(err);
            err = NULL;
        }
        if (rc != PHP_ORT_OK || in == NULL) {
            ok = 0;
            goto chain_done;
        }
        input_built = 1;

        rc = api->session_run(sess, &in, 1, &outs, &outc, &err);
        if (err != NULL) {
            add_assoc_string(return_value, "run_error", err);
            api->err_release(err);
            err = NULL;
        }
        if (rc != PHP_ORT_OK) {
            ok = 0;
            goto chain_done;
        }
        run_ok = 1;
        add_assoc_long(return_value, "output_count", (long)outc);

        if (outc >= 1) {
            size_t rank = 0;
            const int64_t *osh = api->tensor_shape(outs[0], &rank, &err);
            int32_t odt = api->tensor_dtype(outs[0], &err);
            size_t nbytes = 0;
            const void *bytes = api->tensor_bytes(outs[0], &nbytes, &err);

            add_assoc_long(return_value, "dtype", (long)odt);

            zval shp;
            array_init(&shp);
            for (size_t i = 0; i < rank; ++i) {
                add_index_long(&shp, (zend_ulong)i, (long)osh[i]);
            }
            add_assoc_zval(return_value, "shape", &shp);

            if (bytes != NULL && nbytes == sizeof(data)) {
                const float *f = (const float *)bytes;
                int match = 1;
                for (int i = 0; i < 6; ++i) {
                    if (f[i] != data[i]) {
                        match = 0;
                    }
                }
                bytes_ok = match;
            }
            if (!bytes_ok) {
                ok = 0;
            }
        }
    }

chain_done:
    /* Release whatever this call still holds; inputs stay caller-owned for the
     * duration of the call, and the probe frees them right after. */
    if (outs != NULL) {
        api->outputs_release(outs, outc);
    }
    if (in != NULL) {
        api->tensor_release(in);
    }
    released = 1;

    add_assoc_bool(return_value, "session_resolved", session_resolved);
    add_assoc_bool(return_value, "input_built", input_built);
    add_assoc_bool(return_value, "run_ok", run_ok);
    add_assoc_bool(return_value, "bytes_ok", bytes_ok);
    add_assoc_bool(return_value, "released", released);
    add_assoc_bool(return_value, "chain_ok", ok);
}

/* Run one tensor_from_buffer validation case and report ok + any error string. */
static void probe_validation_case(
    const php_ort_core_api_v1 *api, zval *out, const char *name,
    const php_ort_tensor_options_v1 *opts, const float *data, size_t data_size,
    const int64_t *shape, size_t rank) {
    php_ort_tensor_t handle = NULL;
    char *err = NULL;
    int rc = api->tensor_from_buffer(data, data_size, shape, rank, opts,
                                     &handle, &err);

    zval row;
    array_init(&row);
    add_assoc_bool(&row, "ok", rc == PHP_ORT_OK);
    if (err != NULL) {
        add_assoc_string(&row, "error", err);
        api->err_release(err);
    }
    if (handle != NULL) {
        api->tensor_release(handle);
    }
    add_assoc_zval(out, name, &row);
}

/*
 * Drive tensor_from_buffer through the ABI validation paths: non-finite or
 * non-positive normalization constants and a malformed versioned options
 * struct must be rejected with a clear error and no half-built handle.  The
 * control case confirms a valid buffer still builds.
 */
PHP_FUNCTION(satellite_probe_validation) {
    const php_ort_core_api_v1 *api = g_probe.api;
    array_init(return_value);
    add_assoc_bool(return_value, "available", api != NULL);
    if (api == NULL) {
        return;
    }

    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int64_t shape[2] = {2, 2};
    const size_t rank = 2;

    php_ort_tensor_options_v1 opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(opts);
    opts.abi_version = PHP_ORT_CORE_ABI_VERSION;
    opts.layout = PHP_ORT_LAYOUT_NONE;
    opts.source_type = PHP_ORT_TENSOR_FLOAT;
    opts.target_type = PHP_ORT_TENSOR_FLOAT;
    opts.scale = 1.0;

    /* Control: plain f32 copy, no normalization. */
    probe_validation_case(api, return_value, "control", &opts, data,
                          sizeof(data), shape, rank);

    /* std = 0 divisor must be rejected. */
    double mean_zero = 0.0;
    double std_zero = 0.0;
    opts.mean = &mean_zero;
    opts.std = &std_zero;
    opts.channels = 1;
    probe_validation_case(api, return_value, "std_zero", &opts, data,
                          sizeof(data), shape, rank);

    /* Non-finite mean must be rejected. */
    double mean_nan = NAN;
    double std_one = 1.0;
    opts.mean = &mean_nan;
    opts.std = &std_one;
    probe_validation_case(api, return_value, "nan_mean", &opts, data,
                          sizeof(data), shape, rank);

    /* Unknown ABI version must be rejected. */
    opts.abi_version = 99;
    probe_validation_case(api, return_value, "bad_version", &opts, data,
                          sizeof(data), shape, rank);
    opts.abi_version = PHP_ORT_CORE_ABI_VERSION;

    /* Struct smaller than the v1 layout must be rejected. */
    opts.struct_size = 8;
    probe_validation_case(api, return_value, "small_struct", &opts, data,
                          sizeof(data), shape, rank);
}

ZEND_BEGIN_ARG_INFO(arginfo_satellite_probe_report, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_satellite_probe_chain, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_satellite_probe_validation, 0)
ZEND_END_ARG_INFO()

static const zend_function_entry probe_functions[] = {
    PHP_FE(satellite_probe_report, arginfo_satellite_probe_report)
    PHP_FE(satellite_probe_chain, arginfo_satellite_probe_chain)
    PHP_FE(satellite_probe_validation, arginfo_satellite_probe_validation)
    PHP_FE_END
};

zend_module_entry satellite_probe_module_entry = {
    STANDARD_MODULE_HEADER,
    "satellite_probe",
    probe_functions,
    PHP_MINIT(satellite_probe),
    NULL, /* MSHUTDOWN */
    NULL, /* RINIT */
    NULL, /* RSHUTDOWN */
    NULL, /* MINFO */
    "0.1.0",
    STANDARD_MODULE_PROPERTIES
};

#ifdef ZTS
ZEND_TSRMLS_CACHE_DEFINE()
#endif
ZEND_GET_MODULE(satellite_probe)
