<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Tensor held on an accelerator device memory region.
 */
final class DeviceTensor
{
    public function __construct()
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

    public function memoryType(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function device(): EpDevice
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function copyFrom(Tensor $tensor): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function copyTo(): Tensor
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function copyFromDevice(DeviceTensor $tensor): void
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
}
