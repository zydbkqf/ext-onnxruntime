<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * Handle to an asynchronous inference started by {@see Session::runAsync()} or
 * {@see Session::runWithBindingAsync()}.
 */
final class Task
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return string One of the task state names.
     */
    public function getState(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function isReady(): bool
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @param float|null $timeout Seconds to wait; null blocks until ready.
     */
    public function wait(?float $timeout = null): bool
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function getResult(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function getError(): ?\Throwable
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function cancel(): bool
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
