<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Owned ORT value wrapper. Obtained from {@see Tensor::toOrtValue()}; it cannot
 * be constructed directly.
 */
final class OrtValue
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function toTensor(): Tensor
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
