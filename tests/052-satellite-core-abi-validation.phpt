--TEST--
ABI tensor_from_buffer rejects invalid normalization and malformed options
--SKIPIF--
<?php
if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded');
if (!extension_loaded('satellite_probe')) die('skip satellite probe not built/loaded');
?>
--FILE--
<?php
$r = satellite_probe_validation();
echo 'available=', var_export($r['available'], true), "\n";
foreach (['control', 'std_zero', 'nan_mean', 'bad_version', 'small_struct'] as $k) {
    echo $k, '=', var_export($r[$k]['ok'], true), "\n";
}
?>
--EXPECT--
available=true
control=true
std_zero=false
nan_mean=false
bad_version=false
small_struct=false
