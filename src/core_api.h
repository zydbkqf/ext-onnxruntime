#ifndef PHP_ORT_CORE_API_INTERNAL_H
#define PHP_ORT_CORE_API_INTERNAL_H

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

extern "C" {
#include "php.h"
}

#include "session.h"

namespace php_ort {

class IoBindingState;
class DeviceTensor;

/**
 * Resolve a PHP Session zval to its native state.
 *
 * Throws ConversionError when the zval is not an initialized
 * OnnxRuntime\Session.  The returned pointer is borrowed and valid only
 * while the Session object stays alive in the current request.
 */
SessionState *resolveSessionFromZval(zval *zv);

/** Resolve a PHP IoBinding zval to its native state.  Borrowed handle. */
IoBindingState *resolveIoBindingFromZval(zval *zv);

/** Resolve a PHP DeviceTensor zval to its native state.  Borrowed handle. */
DeviceTensor *resolveDeviceTensorFromZval(zval *zv);

/**
 * Publish the versioned cross-module core API table.  Called once from MINIT;
 * the table itself is static storage in core_api.cpp.
 */
void registerCoreApi();

}  // namespace php_ort

#endif  // PHP_ORT_CORE_API_INTERNAL_H
