#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace gpu {

class Error : public std::runtime_error {
public:
    explicit Error(const std::string& msg, int vk_result = 0)
        : std::runtime_error(msg), result_(vk_result) {}
    int vk_result() const noexcept { return result_; }

private:
    int result_;
};

struct Buffer { uint32_t id = UINT32_MAX; };
struct Kernel { uint32_t id = UINT32_MAX; };

struct Groups { uint32_t x = 1, y = 1, z = 1; };

constexpr uint32_t group_count(uint64_t n, uint32_t local_size) {
    return static_cast<uint32_t>((n + local_size - 1) / local_size);
}

#ifdef NS_FP64
using real = double;
#else
using real = float;
#endif

struct Options {
    bool enable_validation = false;
    size_t staging_bytes = 64u << 20;
    void* window = nullptr;
};

struct ViewState {
    float mvp[16]{};
    uint32_t nx = 0;
    uint32_t ny = 0;
    uint32_t nz = 0;
    uint32_t mode = 0;
    uint32_t slice_axis = 0;
    uint32_t slice_index = 0;
    uint32_t shape_mode = 1;
    uint32_t show_overlay = 1;
    uint32_t auto_range = 1;
    float color_range = 1.0f;
    float color_min = 0.0f;
    float color_mid = 0.5f;
    float color_max = 1.0f;
    float pressure_min = 0.0f;
    float pressure_max = 1.0f;
    uint32_t show_streamlines = 1;
    uint32_t streamline_steps = 96;
    uint32_t streamline_seeds = 144;
    uint32_t valid_samples = 0;
    uint32_t invalid_samples = 0;
    uint32_t surface_pressure = 0;
    uint32_t show_bad_markers = 1;
    uint32_t show_particles = 0;
    float particle_phase = 0.0f;
    uint32_t show_q_surface = 0;
    uint32_t show_contours = 0;
    float q_threshold = 0.001f;
    float density = 1.225f;
    float cell_size = 0.001f;
    float max_velocity = 0.0f;
    float drag_x = 0.0f;
    uint32_t drag_valid = 0;
    uint32_t capture_screenshot = 0;
    uint32_t inject_bad_values = 0;
    uint32_t first_bad_valid = 0;
    uint32_t first_bad_index = 0;
    uint32_t zero_reference_warning = 0;
    uint32_t nan_counts[4]{};
    uint32_t inf_counts[4]{};
    uint32_t zero_counts[4]{};
    uint64_t nan_first_steps[4]{};
    uint64_t inf_first_steps[4]{};
    uint64_t zero_first_steps[4]{};
    uint32_t nan_first_indices[4]{};
    uint32_t inf_first_indices[4]{};
    uint32_t zero_first_indices[4]{};
    char overlay_text[256]{};
};

class Context {
public:
    explicit Context(const Options& options = {});
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) noexcept;
    Context& operator=(Context&&) noexcept;

    Buffer create_buffer(size_t bytes);
    void destroy_buffer(Buffer buffer);

    void upload(Buffer dst, const void* src, size_t bytes, size_t dst_offset = 0);
    void download(Buffer src, void* dst, size_t bytes, size_t src_offset = 0);

    Kernel create_kernel(const std::string& spv_path, uint32_t buffer_count,
                         uint32_t push_bytes = 0);
    void destroy_kernel(Kernel kernel);

    void dispatch(Kernel kernel, std::span<const Buffer> buffers, Groups groups,
                  const void* push = nullptr);
    void dispatch(Kernel kernel, std::initializer_list<Buffer> buffers, Groups groups,
                  const void* push = nullptr) {
        dispatch(kernel, std::span<const Buffer>(buffers.begin(), buffers.size()),
                 groups, push);
    }

    void sync();

    const char* device_name() const;
    bool supports_fp64() const;
    void draw(Buffer snapshot, Buffer streamlines, const ViewState& view, bool wait_compute = true);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
