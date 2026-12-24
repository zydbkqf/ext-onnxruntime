<?php declare(strict_types=1);

namespace OnnxRuntime;

/**
 * A resolvable execution-provider device descriptor, obtained from
 * {@see Runtime::getEpDevices()}.
 */
final class EpDevice
{
    public function __construct()
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function epName(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function epVendor(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function deviceType(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function vendorId(): int
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function deviceId(): int
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function deviceVendor(): string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function metadata(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function options(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function registrationName(): ?string
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }

    public function isPlugin(): bool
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

    /**
     * @return array<string, mixed>
     */
    public function __debugInfo(): array
    {
        throw new \Error('Extension "onnxruntime" is not loaded.');
    }
}
