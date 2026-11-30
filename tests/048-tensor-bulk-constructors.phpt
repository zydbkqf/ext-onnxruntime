--TEST--
Bulk constructors: zeros(), fill() and random()
--SKIPIF--
<?php if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Tensor;

function show(string $label, Tensor $t): void {
    printf("%-16s %-8s %s\n", $label, $t->dtype(), json_encode($t->toArray()));
}

function fail(callable $callback): void {
    try {
        $callback();
        echo "no-error\n";
    } catch (Throwable $e) {
        echo get_class($e), ': ', $e->getMessage(), "\n";
    }
}

show('zeros default', Tensor::zeros([2, 3]));
show('zeros int32', Tensor::zeros([2, 3], 'int32'));
show('zeros rank-0', Tensor::zeros([]));
show('fill int', Tensor::fill(7, [3]));
show('fill float', Tensor::fill(2.5, [2, 2]));
show('fill bool', Tensor::fill(true, [2]));
show('fill string', Tensor::fill('hi', [2]));
show('fill explicit', Tensor::fill(255, [3], 'uint8'));
show('random seeded', Tensor::random([2, 2], 'float32', 42));
show('random again', Tensor::random([2, 2], 'float32', 42));
show('random float64', Tensor::random([3], 'float64', 42));
show('fill zero-size', Tensor::fill('x', [0]));

// Every sample must lie in [0, 1).
$samples = Tensor::random([4096], 'float32', 9)->toArray();
printf("range ok: %s\n",
    (min($samples) >= 0.0 && max($samples) < 1.0) ? 'yes' : 'no');

// The constructors are independent of the conversion path, so a reshape on
// top still behaves like any other tensor.
show('fill + reshape', Tensor::fill(1.5, [16], 'float32')->reshape([4, 4]));

// zeros() has no meaningful string payload; fill('') is the supported form.
fail(fn() => Tensor::zeros([2, 3], 'string'));
fail(fn() => Tensor::zeros([-1], 'float32'));
fail(fn() => Tensor::zeros(['a'], 'float32'));
fail(fn() => Tensor::fill(300, [2], 'int8'));
fail(fn() => Tensor::fill([1], [2]));
fail(fn() => Tensor::fill(null, [2]));
fail(fn() => Tensor::random([2], 'int32', 1));
fail(fn() => Tensor::random([2], 'string', 1));
?>
--EXPECT--
zeros default    float32  [[0,0,0],[0,0,0]]
zeros int32      int32    [[0,0,0],[0,0,0]]
zeros rank-0     float32  0
fill int         int64    [7,7,7]
fill float       float64  [[2.5,2.5],[2.5,2.5]]
fill bool        bool     [true,true]
fill string      string   ["hi","hi"]
fill explicit    uint8    [255,255,255]
random seeded    float32  [[0.7551555037498474,0.6390314102172852],[0.7521451711654663,0.13627268373966217]]
random again     float32  [[0.7551555037498474,0.6390314102172852],[0.7521451711654663,0.13627268373966217]]
random float64   float64  [0.755155532954539,0.6390313938546974,0.7521452007480266]
fill zero-size   string   []
range ok: yes
fill + reshape   float32  [[1.5,1.5,1.5,1.5],[1.5,1.5,1.5,1.5],[1.5,1.5,1.5,1.5],[1.5,1.5,1.5,1.5]]
OnnxRuntime\ConversionException: zeros cannot build a string tensor; use fill() with a string value
OnnxRuntime\ConversionException: zeros dimensions must be non-negative
OnnxRuntime\ConversionException: shape dimensions must be integers
OnnxRuntime\ConversionException: value: value 300 is out of range for int8
OnnxRuntime\ConversionException: value: expected a scalar, got an array
OnnxRuntime\ConversionException: value: unsupported PHP type "null" in tensor data (expected int, float, bool, string or array)
OnnxRuntime\ConversionException: random(): dtype "int32" is not supported; use float32 or float64
OnnxRuntime\ConversionException: random(): dtype "string" is not supported; use float32 or float64
