<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Loaded ONNX model session. Thread-safe to share across inference calls; the
 * owned ORT session is released on unload or object destruction.
 */
final class Session
{
    /**
     * @param string $modelPath  Path to the ONNX model file.
     * @param SessionOptions|null $options Optional session construction options.
     */
    public function __construct(string $modelPath, ?SessionOptions $options = null)
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<int, string>
     */
    public function inputNames(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<int, string>
     */
    public function outputNames(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, string>
     */
    public function inputTypes(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, string>
     */
    public function outputTypes(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, array<int, int>>
     */
    public function inputShapes(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, array<int, int>>
     */
    public function outputShapes(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Synchronous inference over a single batch.
     *
     * @param array<string, Tensor|OrtValue> $inputs  Keyed by input name.
     * @return array<string, Tensor> Keyed by output name.
     */
    public function run(array $inputs): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Synchronous inference over a batch of grouped inputs.
     *
     * @param array<int, array<string, Tensor|OrtValue>> $batchInputs
     * @return array<int, array<string, Tensor>>
     */
    public function runBatch(array $batchInputs): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param array<string, Tensor|OrtValue> $inputs
     */
    public function runAsync(array $inputs): Task
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function createIoBinding(): IoBinding
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, Tensor>
     */
    public function runWithBinding(IoBinding $binding): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function runWithBindingAsync(IoBinding $binding): Task
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
