--TEST--
Satellite probe walks the core ABI handle chain against a real Session
--SKIPIF--
<?php
if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded');
if (!extension_loaded('satellite_probe')) die('skip satellite probe not built/loaded');
?>
--FILE--
<?php
$s = new OnnxRuntime\Session(__DIR__ . '/fixtures/identity.onnx');
$r = satellite_probe_chain($s);

echo 'available=', var_export($r['available'], true), "\n";
echo 'session=', var_export($r['session_resolved'], true), "\n";
echo 'input=', var_export($r['input_built'], true), "\n";
echo 'run=', var_export($r['run_ok'], true), "\n";
echo 'bytes=', var_export($r['bytes_ok'], true), "\n";
echo 'released=', var_export($r['released'], true), "\n";
echo 'chain=', var_export($r['chain_ok'], true), "\n";
echo 'outputs=', $r['output_count'], "\n";
echo 'dtype=', $r['dtype'], "\n";
echo 'shape=', json_encode($r['shape']), "\n";

$bad = satellite_probe_chain(new stdClass);
echo 'bad-session=', var_export($bad['session_resolved'], true), "\n";
echo 'bad-chain=', var_export($bad['chain_ok'], true), "\n";
echo 'bad-released=', var_export($bad['released'], true), "\n";
?>
--EXPECT--
available=true
session=true
input=true
run=true
bytes=true
released=true
chain=true
outputs=1
dtype=1
shape=[2,3]
bad-session=false
bad-chain=false
bad-released=true
