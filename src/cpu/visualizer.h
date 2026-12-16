#pragma once

#include "gpu/gpu.h"

#include <array>
#include <cstdint>
#include <SDL3/SDL.h>

namespace ns {

class Visualizer {
public:
    Visualizer(uint32_t nx, uint32_t ny, uint32_t nz);
    ~Visualizer();

    Visualizer(const Visualizer&) = delete;
    Visualizer& operator=(const Visualizer&) = delete;

    SDL_Window* window() const;
    bool open() const;
    void poll_events();
    void set_range(float min_value, float max_value, uint32_t valid, uint32_t invalid, float max_velocity);
    void set_physics(float density, float cell_size);
    void set_pressure_range(float min_value, float max_value);
    void set_drag(float drag_x);
    void request_screenshot();
    void clear_screenshot_request();
    void set_invalid_test(bool enabled);
    void set_invalid_stats(const std::array<uint32_t, 4>& nan_counts,
                           const std::array<uint32_t, 4>& inf_counts,
                           const std::array<uint64_t, 4>& nan_first_steps,
                           const std::array<uint64_t, 4>& inf_first_steps,
                           const std::array<uint32_t, 4>& nan_first_indices,
                           const std::array<uint32_t, 4>& inf_first_indices,
                           const std::array<uint32_t, 4>& zero_counts,
                           const std::array<uint64_t, 4>& zero_first_steps,
                           const std::array<uint32_t, 4>& zero_first_indices);
    gpu::ViewState view(uint64_t step, uint32_t phase, uint32_t phases, double time);

private:
    void jump_to_first_bad();

    SDL_Window* window_ = nullptr;
    uint32_t nx_ = 0;
    uint32_t ny_ = 0;
    uint32_t nz_ = 0;
    float yaw_ = 35.0f;
    float pitch_ = 24.0f;
    float distance_ = 2.4f;
    float pan_x_ = 0.0f;
    float pan_y_ = 0.0f;
    uint32_t mode_ = 0;
    uint32_t slice_axis_ = 2;
    uint32_t slice_index_ = 0;
    uint32_t shape_mode_ = 0;
    float color_range_ = 1.0f;
    float field_min_ = 0.0f;
    float field_max_ = 1.0f;
    float pressure_min_ = 0.0f;
    float pressure_max_ = 1.0f;
    float max_velocity_ = 0.0f;
    float drag_x_ = 0.0f;
    bool drag_valid_ = false;
    bool zero_reference_warning_ = false;
    float density_ = 1.225f;
    float cell_size_ = 0.001f;
    uint32_t valid_samples_ = 0;
    uint32_t invalid_samples_ = 0;
    uint32_t seed_side_ = 12;
    uint32_t streamline_steps_ = 96;
    bool streamlines_ = true;
    bool overlay_ = true;
    bool auto_range_ = true;
    bool surface_pressure_ = false;
    bool bad_markers_ = true;
    bool particles_ = false;
    bool contours_ = false;
    bool invalid_test_ = false;
    bool screenshot_requested_ = false;
    bool q_surface_ = false;
    float q_threshold_ = 0.001f;
    std::array<uint32_t, 4> nan_counts_{};
    std::array<uint32_t, 4> inf_counts_{};
    std::array<uint32_t, 4> zero_counts_{};
    std::array<uint64_t, 4> nan_first_steps_{};
    std::array<uint64_t, 4> inf_first_steps_{};
    std::array<uint64_t, 4> zero_first_steps_{};
    std::array<uint32_t, 4> nan_first_indices_{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    std::array<uint32_t, 4> inf_first_indices_{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    std::array<uint32_t, 4> zero_first_indices_{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t buttons_ = 0;
};

}