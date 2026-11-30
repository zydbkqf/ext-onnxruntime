--TEST--
Tensor::fromFlat: flat list conversion, dtype inference and rejection paths
--SKIPIF--
<?php if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded'); ?>
--FILE--
<?php
declare(strict_types=1);

/* 1. flat floats -> rank 1, values in order */
$t = OnnxRuntime\Tensor::fromFlat([1.0, 2.5, -3.0]);
echo "1 ", $t->dtype(), " ", json_encode($t->shape()), " ",
     json_encode($t->toArray(), JSON_PRESERVE_ZERO_FRACTION), "\n";

/* 2. explicit dtype overrides inference */
$t = OnnxRuntime\Tensor::fromFlat([1, 2, 3], 'int8');
echo "2 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 3. ints only infer int64, like fromArray */
echo "3 ", OnnxRuntime\Tensor::fromFlat([1, 2, 3])->dtype(), "\n";

/* 4. bools */
$t = OnnxRuntime\Tensor::fromFlat([true, false, true]);
echo "4 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 5. strings */
$t = OnnxRuntime\Tensor::fromFlat(['a', 'bb']);
echo "5 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 6. empty list: [0] and the float32 default */
$t = OnnxRuntime\Tensor::fromFlat([]);
echo "6 ", $t->dtype(), " ", json_encode($t->shape()), "\n";

/* 7. nested arrays are rejected instead of silently flattened */
try {
    OnnxRuntime\Tensor::fromFlat([[1, 2], [3, 4]]);
} catch (OnnxRuntime\ConversionException $e) {
    echo "7 ", $e->getMessage(), "\n";
}

/* 8. associative / sparse lists are rejected */
try {
    OnnxRuntime\Tensor::fromFlat(['a' => 1]);
} catch (OnnxRuntime\ConversionException $e) {
    echo "8 ", $e->getMessage(), "\n";
}

/* 9. mixed dtypes still need an explicit dtype */
try {
    OnnxRuntime\Tensor::fromFlat([1, 'x']);
} catch (OnnxRuntime\ConversionException $e) {
    echo "9 ", $e->getMessage(), "\n";
}

/* 10. element errors point at the flat index */
try {
    OnnxRuntime\Tensor::fromFlat([1, 2.5], 'int32');
} catch (OnnxRuntime\ConversionException $e) {
    echo "10 ", $e->getMessage(), "\n";
}

/* 11. a 1D tensor from fromFlat feeds run() like any other Tensor */
$t = OnnxRuntime\Tensor::fromFlat([1.0, 2.0])->reshape([2, 1]);
echo "11 ", json_encode($t->shape()), " ", json_encode($t->toArray()), "\n";
?>
--EXPECT--
1 float64 [3] [1.0,2.5,-3.0]
2 int8 [1,2,3]
3 int64
4 bool [true,false,true]
5 string ["a","bb"]
6 float32 [0]
7 values[0]: nested arrays are not allowed; pass a flat list, or use fromArray()
8 values: expected a list with sequential integer keys starting at 0; sparse or associative arrays are not supported
9 cannot infer a single tensor dtype: array mixes string and numeric/bool values; pass an explicit dtype
10 values[1]: value 2.5 is not an integer and would lose precision when converted to an integer tensor
11 [2,1] [[1],[2]]
