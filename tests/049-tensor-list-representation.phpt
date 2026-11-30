--TEST--
Tensor: list arrays that lost their packed representation still convert correctly
--SKIPIF--
<?php if (!extension_loaded('onnxruntime')) die('skip onnxruntime not loaded'); ?>
--FILE--
<?php
declare(strict_types=1);

/* Inserting one string key and removing it again keeps the hash layout, because
 * packed -> hash conversion is one-way.  The array is still a list: keys are
 * 0..n-1 in order and array_is_list() returns true, but HT_IS_PACKED() is
 * false.  The leaf writer must not assume packed storage. */
function hashList(array $list): array
{
    $list['drop'] = 'x';
    unset($list['drop']);
    return $list;
}

/* 1. float64: values, not zeros, in order */
$v = hashList([1.5, 2.5, 3.5]);
$t = OnnxRuntime\Tensor::fromFlat($v, 'float64');
echo "1 ", array_is_list($v) ? 'list' : 'not-a-list', " ", $t->dtype(), " ",
     json_encode($t->shape()), " ",
     json_encode($t->toArray(), JSON_PRESERVE_ZERO_FRACTION), "\n";

/* 2. int list with an inferred dtype */
$t = OnnxRuntime\Tensor::fromFlat(hashList([1, 2, 3]));
echo "2 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 3. bool list */
$t = OnnxRuntime\Tensor::fromFlat(hashList([true, false, true]));
echo "3 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 4. string list: the hash layout stores Buckets, not bare zvals */
$t = OnnxRuntime\Tensor::fromFlat(hashList(['a', 'bb', 'ccc']));
echo "4 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 5. explicit dtype on a hash-represented list */
$t = OnnxRuntime\Tensor::fromFlat(hashList([1, 2, 3]), 'int8');
echo "5 ", $t->dtype(), " ", json_encode($t->toArray()), "\n";

/* 6. nested fromArray() with hash-represented leaves (explicit dtype) */
$rows = [hashList([1.5, 2.5, 3.5]), hashList([4.5, 5.5, 6.5])];
$t = OnnxRuntime\Tensor::fromArray($rows, 'float64');
echo "6 ", json_encode($t->shape()), " ",
     json_encode($t->toArray(), JSON_PRESERVE_ZERO_FRACTION), "\n";

/* 7. nested fromArray() with hash-represented leaves (inferred dtype) */
$rows = [hashList([1, 2]), hashList([3, 4])];
$t = OnnxRuntime\Tensor::fromArray($rows);
echo "7 ", $t->dtype(), " ", json_encode($t->shape()), " ",
     json_encode($t->toArray()), "\n";

/* 8. element errors still point at the logical index, not at a storage slot */
try {
    OnnxRuntime\Tensor::fromFlat(hashList([1, 2.5]), 'int32');
} catch (OnnxRuntime\ConversionException $e) {
    echo "8 ", $e->getMessage(), "\n";
}

/* 9. non-string element in a string list is rejected, not read as garbage */
try {
    OnnxRuntime\Tensor::fromFlat(hashList([1, 'x']), 'bool');
} catch (OnnxRuntime\ConversionException $e) {
    echo "9 ", $e->getMessage(), "\n";
}
?>
--EXPECT--
1 list float64 [3] [1.5,2.5,3.5]
2 int64 [1,2,3]
3 bool [true,false,true]
4 string ["a","bb","ccc"]
5 int8 [1,2,3]
6 [2,3] [[1.5,2.5,3.5],[4.5,5.5,6.5]]
7 int64 [2,2] [[1,2],[3,4]]
8 values[1]: value 2.5 is not an integer and would lose precision when converted to an integer tensor
9 values[1]: cannot convert string to a bool tensor element
