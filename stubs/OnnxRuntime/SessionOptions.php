<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Session construction options passed to {@see Session::__construct()}.
 */
final class SessionOptions
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param int $threads Intra-op (per-node) parallelism level.
     */
    public function setIntraOpNumThreads(int $threads): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param int $threads Inter-op (graph) parallelism level.
     */
    public function setInterOpNumThreads(int $threads): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param string $level One of the ORT graph optimization level names.
     */
    public function setGraphOptimizationLevel(string $level): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param string $mode One of the ORT execution mode names.
     */
    public function setExecutionMode(string $mode): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param int|string $level Log severity level (0–4) or a level name.
     */
    public function setLogSeverityLevel(int|string $level): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function setEnableCpuMemArena(bool $enabled): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function setEnableMemPattern(bool $enabled): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Append a built-in execution provider by name.
     *
     * @param array<string, mixed>|null $options
     */
    public function appendExecutionProvider(string $name, ?array $options = null): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Append a device-based execution provider resolved from an {@see EpDevice}.
     *
     * @param array<string, mixed>|null $options
     */
    public function appendEpDevice(EpDevice $device, ?array $options = null): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function toArray(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
