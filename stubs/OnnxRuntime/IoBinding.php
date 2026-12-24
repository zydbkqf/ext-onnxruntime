<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Pre-bound I/O set for a session run that reuses fixed input/output buffers.
 */
final class IoBinding
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function bindInput(string $name, Tensor $tensor): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function bindOutput(string $name): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function bindOutputBuffer(string $name, Tensor $buffer): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, Tensor|DeviceTensor>
     */
    public function getOutputs(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
