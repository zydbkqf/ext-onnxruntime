--TEST--
Satellite probe resolves the core ABI and validates the versioned table
--SKIPIF--
<?php
if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded');
if (!extension_loaded('satellite_probe')) die('skip satellite probe not built/loaded');
?>
--FILE--
<?php
$r = satellite_probe_report();

$resolved = ($r['tier'] === 1 || $r['tier'] === 2);
$checks = $r['struct_size_ok'] && $r['abi_ok'] && $r['base_pointers_ok']
    && $r['binding_pointers_ok'] && $r['device_pointers_ok'];

echo $resolved ? 'resolved' : 'unresolved', "\n";
echo $checks ? 'checks=pass' : 'checks=fail', "\n";
?>
--EXPECT--
resolved
checks=pass
