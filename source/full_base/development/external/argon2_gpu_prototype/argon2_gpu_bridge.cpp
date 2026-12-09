#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "argon2-cuda/globalcontext.h"
#include "argon2-cuda/processingunit.h"
#include "argon2-cuda/programcontext.h"
#include "argon2-gpu-common/argon2-common.h"
#include "argon2-gpu-common/argon2params.h"

#if defined(_WIN32)
#define IHADA_EXPORT extern "C" __declspec(dllexport)
#else
#define IHADA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

void write_error(char *buffer, std::size_t capacity, const char *message)
{
    if (buffer == nullptr || capacity == 0) {
        return;
    }
    const char *safe = message == nullptr ? "unknown error" : message;
    std::strncpy(buffer, safe, capacity - 1);
    buffer[capacity - 1] = '\0';
}

class Argon2GpuContext {
public:
    Argon2GpuContext(
        std::uint32_t time_cost,
        std::uint32_t memory_cost,
        std::uint32_t parallelism,
        std::uint32_t output_length,
        std::uint32_t batch_size,
        const std::uint8_t *salt_data,
        std::size_t salt_length,
        int device_index,
        bool precompute_refs)
        : global_(),
          device_(select_device(global_, device_index)),
          program_(&global_, {device_}, argon2::ARGON2_ID,
                   argon2::ARGON2_VERSION_13),
          salt_(salt_data, salt_data + salt_length),
          params_(output_length, salt_.data(), salt_.size(), nullptr, 0,
                  nullptr, 0, time_cost, memory_cost, parallelism),
          unit_(&program_, &params_, &device_, batch_size, true,
                precompute_refs),
          batch_size_(batch_size),
          output_length_(output_length)
    {
        if (salt_length == 0) {
            throw std::invalid_argument("salt must not be empty");
        }
        if (batch_size == 0 || output_length == 0) {
            throw std::invalid_argument("batch size and output length must be positive");
        }
    }

    int run(
        const std::uint8_t *password_bytes,
        const std::uint32_t *password_offsets,
        const std::uint32_t *password_lengths,
        const std::uint8_t *salt_bytes,
        const std::uint32_t *salt_offsets,
        const std::uint32_t *salt_lengths,
        std::uint32_t count,
        std::uint8_t *output,
        double *elapsed_seconds)
    {
        if (password_bytes == nullptr || password_offsets == nullptr
            || password_lengths == nullptr || salt_bytes == nullptr
            || salt_offsets == nullptr || salt_lengths == nullptr
            || output == nullptr) {
            throw std::invalid_argument("null batch buffer");
        }
        if (count != batch_size_) {
            throw std::invalid_argument("count must equal the configured batch size");
        }

        const auto started = std::chrono::steady_clock::now();
        for (std::uint32_t index = 0; index < count; ++index) {
            unit_.setPasswordWithSalt(
                index,
                password_bytes + password_offsets[index],
                password_lengths[index],
                salt_bytes + salt_offsets[index],
                salt_lengths[index]);
        }
        unit_.beginProcessing();
        unit_.endProcessing();
        for (std::uint32_t index = 0; index < count; ++index) {
            unit_.getHash(index, output + index * output_length_);
        }
        const auto finished = std::chrono::steady_clock::now();
        if (elapsed_seconds != nullptr) {
            *elapsed_seconds = std::chrono::duration<double>(finished - started).count();
        }
        return 0;
    }

private:
    static argon2::cuda::Device select_device(
        const argon2::cuda::GlobalContext &global,
        int device_index)
    {
        const auto &devices = global.getAllDevices();
        if (device_index < 0 || static_cast<std::size_t>(device_index) >= devices.size()) {
            throw std::out_of_range("CUDA device index is out of range");
        }
        return devices[static_cast<std::size_t>(device_index)];
    }

    argon2::cuda::GlobalContext global_;
    argon2::cuda::Device device_;
    argon2::cuda::ProgramContext program_;
    std::vector<std::uint8_t> salt_;
    argon2::Argon2Params params_;
    argon2::cuda::ProcessingUnit unit_;
    std::uint32_t batch_size_;
    std::uint32_t output_length_;
};

} // namespace

IHADA_EXPORT void *ihada_argon2_gpu_create(
    std::uint32_t time_cost,
    std::uint32_t memory_cost,
    std::uint32_t parallelism,
    std::uint32_t output_length,
    std::uint32_t batch_size,
    const std::uint8_t *salt,
    std::size_t salt_length,
    int device_index,
    int precompute_refs,
    char *error_buffer,
    std::size_t error_capacity)
{
    try {
        return new Argon2GpuContext(
            time_cost, memory_cost, parallelism, output_length, batch_size,
            salt, salt_length, device_index, precompute_refs != 0);
    } catch (const std::exception &error) {
        write_error(error_buffer, error_capacity, error.what());
        return nullptr;
    } catch (...) {
        write_error(error_buffer, error_capacity, "unknown native exception");
        return nullptr;
    }
}

IHADA_EXPORT int ihada_argon2_gpu_run(
    void *opaque_context,
    const std::uint8_t *password_bytes,
    const std::uint32_t *password_offsets,
    const std::uint32_t *password_lengths,
    const std::uint8_t *salt_bytes,
    const std::uint32_t *salt_offsets,
    const std::uint32_t *salt_lengths,
    std::uint32_t count,
    std::uint8_t *output,
    double *elapsed_seconds,
    char *error_buffer,
    std::size_t error_capacity)
{
    try {
        if (opaque_context == nullptr) {
            throw std::invalid_argument("context is null");
        }
        auto *context = static_cast<Argon2GpuContext *>(opaque_context);
        return context->run(
            password_bytes, password_offsets, password_lengths,
            salt_bytes, salt_offsets, salt_lengths,
            count, output, elapsed_seconds);
    } catch (const std::exception &error) {
        write_error(error_buffer, error_capacity, error.what());
        return -1;
    } catch (...) {
        write_error(error_buffer, error_capacity, "unknown native exception");
        return -1;
    }
}

IHADA_EXPORT void ihada_argon2_gpu_destroy(void *opaque_context)
{
    delete static_cast<Argon2GpuContext *>(opaque_context);
}
