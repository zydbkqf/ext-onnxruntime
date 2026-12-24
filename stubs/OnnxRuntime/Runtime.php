<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Process-wide ORT environment and provider registry.
 */
final class Runtime
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * Access the shared default runtime environment.
     */
    public static function default(): Runtime
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function getVersion(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function getBuildInfo(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<int, string>
     */
    public function getAvailableProviders(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<int, EpDevice>
     */
    public function getEpDevices(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function supports(string $feature): bool
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function registerExecutionProviderLibrary(string $name, string $path): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function unregisterExecutionProviderLibrary(string $name): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function setAsyncThreads(int $threads): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function setAsyncQueueCapacity(int $capacity): void
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function asyncInfo(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
