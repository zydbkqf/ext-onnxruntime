--TEST--
Tensor::reshape: metadata-only reshape, aliasing, snapshot and rejects
--SKIPIF--
<?php if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded'); ?>
--FILE--
<?php
declare(strict_types=1);

/* 1. 1D -> 2D keeps row-major order */
$t = OnnxRuntime\Tensor::fromFlat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])->reshape([2, 3]);
echo "1 ", json_encode($t->shape()), " ",
     json_encode($t->toArray(), JSON_PRESERVE_ZERO_FRACTION), "\n";

/* 2. arbitrary re-shapes do not touch the payload */
$t->reshape([6]);
echo "2 ", json_encode($t->shape()), "\n";
$t->reshape([3, 1, 2]);
echo "3 ", json_encode($t->shape()), "\n";

/* 4. rank 0 for a single element */
$s = OnnxRuntime\Tensor::fromFlat([42.0])->reshape([]);
echo "4 ", json_encode($s->shape()), " ", $s->toArray(), "\n";

/* 5. string tensors reshape too */
$t = OnnxRuntime\Tensor::fromFlat(['a', 'b', 'c', 'd'])->reshape([2, 2]);
echo "5 ", json_encode($t->toArray()), "\n";

/* 6. reshape returns the same object, not a copy */
$t = OnnxRuntime\Tensor::fromFlat([1.0, 2.0]);
echo "6 ", ($t->reshape([2, 1]) === $t ? 'same' : 'different'), "\n";

/* 7. total element count must match */
try {
    OnnxRuntime\Tensor::fromFlat([1.0, 2.0, 3.0])->reshape([2, 2]);
} catch (OnnxRuntime\ConversionException $e) {
    echo "7 ", $e->getMessage(), "\n";
}

/* 8. an OrtValue keeps the shape it was created with */
$t = OnnxRuntime\Tensor::fromFlat([1.0, 2.0, 3.0, 4.0])->reshape([2, 2]);
$o = $t->toOrtValue();
$t->reshape([4]);
echo "8 ", json_encode($t->shape()), " ",
     json_encode($o->toTensor()->shape()), "\n";

/* 9. invalid shape lists */
foreach ([[-1], [2.0], [0 => 2, 2 => 1]] as $bad) {
    try {
        OnnxRuntime\Tensor::fromFlat([1.0, 2.0])->reshape($bad);
    } catch (OnnxRuntime\ConversionException $e) {
        echo "9 ", $e->getMessage(), "\n";
    }
}

/* 10. clone() keeps the shape it copied, the original keeps reshaping */
$t = OnnxRuntime\Tensor::fromFlat([1.0, 2.0, 3.0, 4.0])->reshape([2, 2]);
$copy = clone $t;
$t->reshape([4]);
echo "10 ", json_encode($copy->shape()), " ", json_encode($t->shape()), "\n";
?>
--EXPECT--
1 [2,3] [[1.0,2.0,3.0],[4.0,5.0,6.0]]
2 [6]
3 [3,1,2]
4 [] 42
5 [["a","b"],["c","d"]]
6 same
7 reshape: cannot reshape [3] (3 elements) to [2, 2] (4 elements)
8 [4] [2,2]
9 reshape dimensions must be non-negative
9 shape dimensions must be integers
9 shape must be a zero-based list of integers
10 [2,2] [4]
