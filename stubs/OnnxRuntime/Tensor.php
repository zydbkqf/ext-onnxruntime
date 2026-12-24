<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * CPU-held tensor with an owned numeric buffer. Use the static factories; the
 * constructor rejects direct instantiation.
 */
final class Tensor
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param array<int, int> $shape
     * @param string          $dtype       Element data type name.
     * @param string          $memoryType  "device" or "host".
     */
    public static function allocateOnDevice(
        array $shape,
        string $dtype,
        EpDevice $device,
        string $memoryType = 'device'
    ): DeviceTensor {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Build a tensor from a nested PHP array.
     *
     * @param mixed $value  Nested array or scalar value.
     * @param string|null $dtype Element data type name; inferred when omitted.
     */
    public static function fromArray(mixed $value, ?string $dtype = null): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Build a tensor from a flat value list plus an explicit shape.
     *
     * @param array<int, mixed> $values
     * @param string|null $dtype
     */
    public static function fromFlat(array $values, ?string $dtype = null): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param array<int, int> $shape
     */
    public function reshape(array $shape): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param array<int, int> $shape
     * @param string|null $dtype
     */
    public static function zeros(array $shape, ?string $dtype = null): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param mixed $value
     * @param array<int, int> $shape
     * @param string|null $dtype
     */
    public static function fill(mixed $value, array $shape, ?string $dtype = null): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param array<int, int> $shape
     * @param string|null $dtype
     * @param int|null $seed
     */
    public static function random(array $shape, ?string $dtype = null, ?int $seed = null): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param string $buffer Raw packed element bytes.
     * @param array<int, int> $shape
     * @param string|null $dtype
     * @param array<string, mixed>|null $options
     */
    public static function fromBuffer(
        string $buffer,
        array $shape,
        ?string $dtype = null,
        ?array $options = null
    ): Tensor {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param mixed $stream Stream resource holding packed bytes.
     * @param array<int, int> $shape
     * @param string|null $dtype
     * @param array<string, mixed>|null $options
     */
    public static function fromStream(
        mixed $stream,
        array $shape,
        ?string $dtype = null,
        ?array $options = null
    ): Tensor {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param array<string, mixed>|null $options
     */
    public function toBuffer(?array $options = null): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function dtype(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<int, int>
     */
    public function shape(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function rank(): int
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return mixed
     */
    public function toArray(): mixed
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function toOrtValue(): OrtValue
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function __debugInfo(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
