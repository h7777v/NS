#include "visualizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ns {
namespace {

using Mat4 = float[16];

void multiply(const Mat4& a, const Mat4& b, Mat4& out) {
    for (int col = 0; col < 4; ++col) for (int row = 0; row < 4; ++row) {
        out[col * 4 + row] = 0.0f;
        for (int k = 0; k < 4; ++k) out[col * 4 + row] += a[k * 4 + row] * b[col * 4 + k];
    }
}

void identity(Mat4& m) {
    std::fill_n(m, 16, 0.0f);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

} // namespace

Visualizer::Visualizer(uint32_t nx, uint32_t ny, uint32_t nz) : nx_(nx), ny_(ny), nz_(nz) {
    if (!SDL_Init(SDL_INIT_VIDEO)) throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
    window_ = SDL_CreateWindow("NS | velocity magnitude", 1100, 800,
                               SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
    if (!window_) {
        const std::string error = SDL_GetError();
        SDL_Quit();
        throw std::runtime_error("SDL_CreateWindow failed: " + error);
    }
    slice_index_ = nz_ / 4u;
}

Visualizer::~Visualizer() {
    if (window_) SDL_DestroyWindow(window_);
    SDL_Quit();
}

SDL_Window* Visualizer::window() const { return window_; }
bool Visualizer::open() const {
    return window_ && !(SDL_GetWindowFlags(window_) & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED));
}

void Visualizer::set_range(float min_value, float max_value, uint32_t valid, uint32_t invalid, float max_velocity) {
    field_min_ = min_value;
    field_max_ = max_value;
    max_velocity_ = std::max(max_velocity, 0.0f);
    valid_samples_ = valid;
    invalid_samples_ = invalid;
    zero_reference_warning_ = mode_ == 5u && valid == 0u && invalid == 0u;
    if (auto_range_) color_range_ = (mode_ == 0u || mode_ == 6u) ? std::max(std::abs(max_value), 1.0e-8f)
                                                                  : std::max({std::abs(min_value), std::abs(max_value), 1.0e-8f});
}

void Visualizer::set_physics(float density, float cell_size) {
    density_ = density;
    cell_size_ = cell_size;
}

void Visualizer::set_pressure_range(float min_value, float max_value) {
    pressure_min_ = min_value;
    pressure_max_ = max_value;
}

void Visualizer::set_drag(float drag_x) {
    drag_x_ = drag_x;
    drag_valid_ = true;
}

void Visualizer::request_screenshot() {
    screenshot_requested_ = true;
}

void Visualizer::clear_screenshot_request() {
    screenshot_requested_ = false;
}

void Visualizer::set_invalid_test(bool enabled) {
    invalid_test_ = enabled;
}

void Visualizer::set_invalid_stats(const std::array<uint32_t, 4>& nan_counts,
                                   const std::array<uint32_t, 4>& inf_counts,
                                   const std::array<uint64_t, 4>& nan_first_steps,
                                   const std::array<uint64_t, 4>& inf_first_steps,
                                   const std::array<uint32_t, 4>& nan_first_indices,
                                   const std::array<uint32_t, 4>& inf_first_indices,
                                   const std::array<uint32_t, 4>& zero_counts,
                                   const std::array<uint64_t, 4>& zero_first_steps,
                                   const std::array<uint32_t, 4>& zero_first_indices) {
    nan_counts_ = nan_counts;
    inf_counts_ = inf_counts;
    nan_first_steps_ = nan_first_steps;
    inf_first_steps_ = inf_first_steps;
    nan_first_indices_ = nan_first_indices;
    inf_first_indices_ = inf_first_indices;
    zero_counts_ = zero_counts;
    zero_first_steps_ = zero_first_steps;
    zero_first_indices_ = zero_first_indices;
}

void Visualizer::jump_to_first_bad() {
    uint32_t first = UINT32_MAX;
    for (size_t field = 0; field < nan_counts_.size(); ++field) {
        if (nan_first_steps_[field] != UINT64_MAX) first = std::min(first, nan_first_indices_[field]);
        if (inf_first_steps_[field] != UINT64_MAX) first = std::min(first, inf_first_indices_[field]);
    }
    if (first == UINT32_MAX) return;
    const uint32_t x = first % nx_;
    const uint32_t y = (first / nx_) % ny_;
    const uint32_t z = first / (nx_ * ny_);
    slice_axis_ = 2;
    slice_index_ = std::min(z, nz_ - 1u);
    pan_x_ = -((static_cast<float>(x) + 0.5f) / static_cast<float>(nx_) - 0.5f);
    pan_y_ = -((static_cast<float>(y) + 0.5f) / static_cast<float>(ny_) - 0.5f);
}

void Visualizer::poll_events() {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        switch (event.type) {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            if (event.type == SDL_EVENT_QUIT || event.window.windowID == SDL_GetWindowID(window_)) SDL_HideWindow(window_);
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            buttons_ |= 1u << (event.button.button - 1u);
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            buttons_ &= ~(1u << (event.button.button - 1u));
            break;
        case SDL_EVENT_MOUSE_MOTION:
            if (buttons_ & (1u << (SDL_BUTTON_LEFT - 1u))) {
                yaw_ += static_cast<float>(event.motion.xrel) * 0.35f;
                pitch_ = std::clamp(pitch_ + static_cast<float>(event.motion.yrel) * 0.35f, -88.0f, 88.0f);
            }
            if (buttons_ & (1u << (SDL_BUTTON_RIGHT - 1u))) {
                pan_x_ += static_cast<float>(event.motion.xrel) * distance_ * 0.0025f;
                pan_y_ -= static_cast<float>(event.motion.yrel) * distance_ * 0.0025f;
            }
            break;
        case SDL_EVENT_MOUSE_WHEEL:
            distance_ = std::clamp(distance_ * std::pow(0.88f, event.wheel.y), 1.1f, 8.0f);
            break;
        case SDL_EVENT_KEY_DOWN:
            if (event.key.repeat) break;
            switch (event.key.key) {
            case SDLK_ESCAPE: SDL_HideWindow(window_); break;
            case SDLK_1: mode_ = 0; break;
            case SDLK_2: mode_ = 1; break;
            case SDLK_3: mode_ = 2; break;
            case SDLK_4: mode_ = 3; break;
            case SDLK_5: mode_ = 4; break;
            case SDLK_6: mode_ = 5; break;
            case SDLK_7: mode_ = 6; break;
            case SDLK_B: shape_mode_ = (shape_mode_ + 1u) % 3u; break;
            case SDLK_H: overlay_ = !overlay_; break;
            case SDLK_R:
                yaw_ = 35.0f;
                pitch_ = 24.0f;
                distance_ = 2.4f;
                pan_x_ = pan_y_ = 0.0f;
                break;
            case SDLK_X: slice_axis_ = 0; break;
            case SDLK_Y: slice_axis_ = 1; break;
            case SDLK_Z: slice_axis_ = 2; break;
            case SDLK_UP: ++slice_index_; break;
            case SDLK_DOWN: if (slice_index_) --slice_index_; break;
            case SDLK_A: auto_range_ = !auto_range_; break;
            case SDLK_EQUALS: auto_range_ = false; color_range_ *= 1.25f; break;
            case SDLK_MINUS: auto_range_ = false; color_range_ = std::max(color_range_ / 1.25f, 1.0e-8f); break;
            case SDLK_S: streamlines_ = !streamlines_; break;
            case SDLK_P: surface_pressure_ = !surface_pressure_; break;
            case SDLK_M: bad_markers_ = !bad_markers_; break;
            case SDLK_T: particles_ = !particles_; break;
            case SDLK_C: contours_ = !contours_; break;
            case SDLK_I: invalid_test_ = !invalid_test_; break;
            case SDLK_J: jump_to_first_bad(); break;
            case SDLK_Q: q_surface_ = !q_surface_; break;
            case SDLK_F12: screenshot_requested_ = true; break;
            case SDLK_9: q_threshold_ = std::max(q_threshold_ * 0.8f, 1.0e-8f); break;
            case SDLK_0: q_threshold_ *= 1.25f; break;
            case SDLK_LEFTBRACKET: seed_side_ = std::max(2u, seed_side_ - 2u); break;
            case SDLK_RIGHTBRACKET: seed_side_ = std::min(32u, seed_side_ + 2u); break;
            case SDLK_COMMA: streamline_steps_ = std::max(16u, streamline_steps_ - 16u); break;
            case SDLK_PERIOD: streamline_steps_ = std::min(512u, streamline_steps_ + 16u); break;
            default: break;
            }
            break;
        default: break;
        }
    }
    const uint32_t slice_limit = slice_axis_ == 0 ? nx_ : slice_axis_ == 1 ? ny_ : nz_;
    slice_index_ = std::min(slice_index_, slice_limit ? slice_limit - 1u : 0u);
}

gpu::ViewState Visualizer::view(uint64_t step, uint32_t phase, uint32_t phases, double time) {
    int width = 1, height = 1;
    SDL_GetWindowSizeInPixels(window_, &width, &height);
    const float aspect = static_cast<float>(std::max(width, 1)) / std::max(height, 1);
    Mat4 projection{}, translation{}, rx{}, ry{}, temp{}, view_matrix{}, mvp{};
    identity(projection);
    const float f = 1.0f / std::tan(0.523598776f);
    projection[0] = f / aspect;
    projection[5] = f;
    projection[10] = -100.0f / 99.9f;
    projection[11] = -1.0f;
    projection[14] = -10.0f / 99.9f;
    identity(translation);
    translation[12] = pan_x_;
    translation[13] = pan_y_;
    translation[14] = -distance_;
    identity(rx);
    const float pitch = pitch_ * 0.017453293f;
    rx[5] = std::cos(pitch); rx[6] = std::sin(pitch);
    rx[9] = -std::sin(pitch); rx[10] = std::cos(pitch);
    identity(ry);
    const float yaw = yaw_ * 0.017453293f;
    ry[0] = std::cos(yaw); ry[2] = -std::sin(yaw);
    ry[8] = std::sin(yaw); ry[10] = std::cos(yaw);
    multiply(rx, ry, temp);
    multiply(translation, temp, view_matrix);
    multiply(projection, view_matrix, mvp);

    gpu::ViewState state{};
    std::copy_n(mvp, 16, state.mvp);
    state.nx = nx_; state.ny = ny_; state.nz = nz_; state.mode = mode_;
    state.slice_axis = slice_axis_; state.slice_index = slice_index_;
    state.shape_mode = shape_mode_;
    state.color_range = color_range_; state.show_streamlines = streamlines_ ? 1u : 0u;
    state.show_overlay = overlay_ ? 1u : 0u;
    state.auto_range = auto_range_ ? 1u : 0u;
    state.valid_samples = valid_samples_; state.invalid_samples = invalid_samples_;
    state.surface_pressure = surface_pressure_ ? 1u : 0u;
    state.show_bad_markers = bad_markers_ ? 1u : 0u;
    state.show_particles = particles_ ? 1u : 0u;
    state.particle_phase = static_cast<float>(std::fmod(std::max(time, 0.0) * 1000.0, 100000.0));
    state.show_q_surface = q_surface_ ? 1u : 0u;
    state.show_contours = contours_ ? 1u : 0u;
    state.q_threshold = q_threshold_;
    state.density = density_;
    state.cell_size = cell_size_;
    state.pressure_min = pressure_min_;
    state.pressure_max = pressure_max_;
    state.max_velocity = max_velocity_;
    state.drag_x = drag_x_;
    state.drag_valid = drag_valid_ ? 1u : 0u;
    state.zero_reference_warning = zero_reference_warning_ ? 1u : 0u;
    state.capture_screenshot = screenshot_requested_ ? 1u : 0u;
    state.inject_bad_values = invalid_test_ ? 1u : 0u;
    state.first_bad_index = UINT32_MAX;
    for (size_t field = 0; field < nan_counts_.size(); ++field) {
        state.nan_counts[field] = nan_counts_[field];
        state.inf_counts[field] = inf_counts_[field];
        state.zero_counts[field] = zero_counts_[field];
        state.nan_first_steps[field] = nan_first_steps_[field];
        state.inf_first_steps[field] = inf_first_steps_[field];
        state.zero_first_steps[field] = zero_first_steps_[field];
        state.nan_first_indices[field] = nan_first_indices_[field];
        state.inf_first_indices[field] = inf_first_indices_[field];
        state.zero_first_indices[field] = zero_first_indices_[field];
        if (nan_first_steps_[field] != UINT64_MAX) {
            state.first_bad_valid = 1u;
            state.first_bad_index = std::min(state.first_bad_index, nan_first_indices_[field]);
        }
        if (inf_first_steps_[field] != UINT64_MAX) {
            state.first_bad_valid = 1u;
            state.first_bad_index = std::min(state.first_bad_index, inf_first_indices_[field]);
        }
    }
    if (mode_ == 0u || mode_ == 6u) {
        state.color_min = auto_range_ ? field_min_ : 0.0f;
        state.color_max = auto_range_ ? field_max_ : color_range_;
        state.color_mid = (state.color_min + state.color_max) * 0.5f;
    } else {
        state.color_min = -color_range_; state.color_mid = 0.0f; state.color_max = color_range_;
    }
    state.streamline_steps = streamline_steps_; state.streamline_seeds = seed_side_ * seed_side_;

    const char* modes[] = {"speed m/s", "velocity X m/s", "velocity Y m/s", "velocity Z m/s", "pressure Pa", "pressure coefficient", "vorticity 1/s"};
    char title[512];
    int title_length = std::snprintf(title, sizeof(title), "NS | %s | step %llu | t %.4g | range %.3g/%.3g/%.3g | slice %c:%u | F12 shot",
                  modes[mode_], static_cast<unsigned long long>(step), time,
                  state.color_min, state.color_mid, state.color_max,
                  "XYZ"[slice_axis_], slice_index_);
    size_t title_used = title_length > 0 ? std::min(static_cast<size_t>(title_length), sizeof(title) - 1u) : 0u;
    const char* field_names[] = {"U", "V", "W", "P"};
    for (size_t field = 0; field < nan_counts_.size() && title_used < sizeof(title) - 1u; ++field) {
        if (!nan_counts_[field] && !inf_counts_[field] && !zero_counts_[field]) continue;
        uint64_t earliest = UINT64_MAX;
        uint32_t first_index = UINT32_MAX;
        if (nan_counts_[field] && nan_first_steps_[field] < earliest) {
            earliest = nan_first_steps_[field]; first_index = nan_first_indices_[field];
        }
        if (inf_counts_[field] && inf_first_steps_[field] < earliest) {
            earliest = inf_first_steps_[field]; first_index = inf_first_indices_[field];
        }
        if (zero_counts_[field] && zero_first_steps_[field] < earliest) {
            earliest = zero_first_steps_[field]; first_index = zero_first_indices_[field];
        }
        title_length = std::snprintf(title + title_used, sizeof(title) - title_used,
            " | %s N%u S%llu I%u S%llu Z%u S%llu #%u", field_names[field], nan_counts_[field],
            static_cast<unsigned long long>(nan_counts_[field] ? nan_first_steps_[field] : 0u), inf_counts_[field],
            static_cast<unsigned long long>(inf_counts_[field] ? inf_first_steps_[field] : 0u), zero_counts_[field],
            static_cast<unsigned long long>(zero_counts_[field] ? zero_first_steps_[field] : 0u), first_index);
        if (title_length > 0) title_used = std::min(title_used + static_cast<size_t>(title_length), sizeof(title) - 1u);
    }
    SDL_SetWindowTitle(window_, title);
    char drag_text[32];
    if (drag_valid_) std::snprintf(drag_text, sizeof(drag_text), "%.4g", drag_x_);
    else std::snprintf(drag_text, sizeof(drag_text), "NA");
    uint32_t zero_total = 0;
    for (uint32_t count : zero_counts_) zero_total += count;
    std::snprintf(state.overlay_text, sizeof(state.overlay_text),
                  "NS %s S%llu T%.3g\nMAX V %.3g DRAG %s BAD %u ZERO %u\nRANGE %.3g %.3g %.3g\n%s",
                  modes[mode_], static_cast<unsigned long long>(step), time, max_velocity_,
                  drag_text, invalid_samples_, zero_total, state.color_min, state.color_mid, state.color_max,
                  zero_reference_warning_ ? "WARNING ZERO INLET REFERENCE CP UNDEFINED" :
                      "1-7 XYZ UP DN P BODY M BAD S LINE T PART C Q 9 0 I J F12");
    return state;
}

} // namespace ns
