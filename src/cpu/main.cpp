#include "gpu/gpu.h"

#include "grid.h"
#include "voxelizer.h"

#include <cstddef>
#include <cstdint>
#include <array>
#include <bit>
#include <cstdio>
#include <utility>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef NS_VIEWER
#include "visualizer.h"
#include <memory>
#endif
struct Fields{
    gpu::Buffer pressure;
    gpu::Buffer velocity_x;
    gpu::Buffer velocity_y;
    gpu::Buffer velocity_z;
};

struct StreamlinePush {
    GridInfo grid;
    uint32_t seeds_x;
    uint32_t seeds_y;
    uint32_t steps;
    float step_cells;
    uint32_t mode;
};

struct RangePush {
    uint32_t samples;
    uint32_t mode;
    float density;
    float cell_size;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
};

struct SnapshotPush {
    GridInfo grid;
    uint32_t step;
    uint32_t inject_bad_values;
};

gpu::Buffer create_field(gpu::Context& context, size_t elements){
    const std::vector<gpu::real> zeros(elements, 0);
    const size_t bytes = elements * sizeof(gpu::real);
    gpu::Buffer buffer = context.create_buffer(bytes);
    context.upload(buffer, zeros.data(), bytes);
    return buffer;
}

gpu::Buffer create_field3(gpu::Context& context, size_t elements) {
    return create_field(context, elements * 4);
}

Fields create_fields(gpu::Context& context, uint32_t nx, uint32_t ny, uint32_t nz){
    return {
        create_field(context, size_t{nx} * ny * nz),
        create_field(context, size_t{nx + 1} * ny * nz),
        create_field(context, size_t{nx} * (ny + 1) * nz),
        create_field(context, size_t{nx} * ny * (nz + 1)),
    };
}

gpu::Buffer create_cell_types(gpu::Context& context, uint32_t nx, uint32_t ny, uint32_t nz, const std::vector<uint8_t>& object){
    std::vector<uint32_t> types(size_t{nx} * ny * nz, cell_fluid);
    const uint32_t cx = (nx - 16) / 2;
    const uint32_t cy = (ny - 16) / 2;
    const uint32_t cz = (nz - 16) / 2;
    for (uint32_t k = 0; k < nz; ++k)
        for (uint32_t j = 0; j < ny; ++j)
            for (uint32_t i = 0; i < nx; ++i) {
                uint32_t& t = types[i + size_t{nx} * (j + size_t{ny} * k)];
                if (i == 0) t = cell_tap;
                else if (i == nx - 1) t = cell_drain;
                else if (!object.empty()) { if (object[i + size_t{nx} * (j + size_t{ny} * k)]) t = cell_solid; }
                else if (i >= cx && i < cx + 16 && j >= cy && j < cy + 16 && k >= cz && k < cz + 16) t = cell_solid;
            }
    const size_t bytes = types.size() * sizeof(uint32_t);
    gpu::Buffer buffer = context.create_buffer(bytes);
    context.upload(buffer, types.data(), bytes);
    return buffer;
}

/*gpu::Buffer create_cell_types(gpu::Context& context, uint32_t nx, uint32_t ny, uint32_t nz){
    const std::vector<uint32_t> types(size_t{nx} * ny * nz, cell_fluid);
    const size_t bytes = types.size() * sizeof(uint32_t);
    gpu::Buffer buffer = context.create_buffer(bytes);
    context.upload(buffer, types.data(), bytes);
    return buffer;
}*/

// Voxelise an STL with voxelizer.c / voxelizer.py. Returns nx * ny * nz cells, 1 = solid.
std::vector<uint8_t> voxelise_object(const std::string& path, double length, double cell_size, uint32_t nx, uint32_t ny, uint32_t nz){
    if (!ns_python_init())
        throw std::runtime_error("could not start Python");
    NSVoxelResult result;
    if (!ns_load_mesh("voxelizer", path.c_str(), length, int(nx), int(ny), int(nz), cell_size, "-y", -1.0, 1, &result)) {
        ns_python_shutdown();
        throw std::runtime_error("could not voxelise " + path);
    }
    std::vector<uint8_t> voxels(result.voxels, result.voxels + result.voxel_count);
    if (!result.watertight)
        std::fprintf(stderr, "warning: %s is not watertight\n", path.c_str());
    ns_voxel_result_free(&result);
    ns_python_shutdown();
    return voxels;
}

bool has_nan(gpu::Context& context, gpu::Buffer buffer, size_t elements, const char* name) {
    std::vector<gpu::real> data(elements);
    context.download(buffer, data.data(), elements * sizeof(gpu::real));
    for (size_t i = 0; i < elements; ++i)
        if (std::isnan(data[i])) {
            std::fprintf(stderr, "NaN in %s at index %zu\n", name, i);
            return true;
        }
    return false;
}

void report_max(gpu::Context& context, gpu::Buffer buffer, size_t elements, const char* name) {
    std::vector<gpu::real> data(elements);
    context.download(buffer, data.data(), elements * sizeof(gpu::real));
    size_t at = 0;
    for (size_t i = 1; i < elements; ++i)
        if (std::abs(data[i]) > std::abs(data[at])) at = i;
    std::printf("%s max |v| = %g at index %zu\n", name, double(data[at]), at);
}

int main(int argc, char** argv){
    bool visualize = false;
    bool capture_screenshot = false;
    bool test_invalid = false;
    size_t steps = 30000000;
    std::string object;
    double object_length = 0.0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--visualize") == 0)
            visualize = true;
        else if (std::strcmp(argv[i], "--screenshot") == 0)
            capture_screenshot = true;
        else if (std::strcmp(argv[i], "--test-invalid") == 0)
            test_invalid = true;
        else if (std::strcmp(argv[i], "--object") == 0 && i + 1 < argc)
            object = argv[++i];
        else if (std::strcmp(argv[i], "--length") == 0 && i + 1 < argc) {
            char* end = nullptr;
            object_length = std::strtod(argv[++i], &end);
            if (!end || *end || !(object_length > 0.0)) {
                std::fprintf(stderr, "--length requires a positive number of metres\n");
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(argv[++i], &end, 10);
            if (!end || *end || parsed == 0) {
                std::fprintf(stderr, "--steps requires a positive integer\n");
                return 2;
            }
            steps = static_cast<size_t>(parsed);
        }
        else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
#ifndef NS_VIEWER
    if (visualize) {
        std::fprintf(stderr, "viewer not built; configure with NS_VIEWER=ON\n");
        return 2;
    }
#endif
    if (object_length > 0.0 && object.empty()) {
        std::fprintf(stderr, "--length requires --object\n");
        return 2;
    }
    if (capture_screenshot && !visualize) {
        std::fprintf(stderr, "--screenshot requires --visualize\n");
        return 2;
    }
    if (test_invalid && !visualize) {
        std::fprintf(stderr, "--test-invalid requires --visualize\n");
        return 2;
    }

    uint32_t nx = 512;
    uint32_t ny = 128;
    uint32_t nz = 128;
    uint64_t threads = nx * ny * nz;
    constexpr double cell_size = 0.001;

    try {
        std::vector<uint8_t> object_voxels;
        if (!object.empty())
            object_voxels = voxelise_object(object, object_length, cell_size, nx, ny, nz);
#ifdef NS_VIEWER
        std::unique_ptr<ns::Visualizer> visualizer;
        if (visualize) visualizer = std::make_unique<ns::Visualizer>(nx, ny, nz);
        if (visualizer && capture_screenshot) visualizer->request_screenshot();
        if (visualizer && test_invalid) visualizer->set_invalid_test(true);
        gpu::Options options;
        if (visualizer) options.window = visualizer->window();
        gpu::Context context(options);
#else
        gpu::Context context;
#endif
        if (sizeof(gpu::real) == 8 && !context.supports_fp64())
            throw gpu::Error("built with NS_FP64 but this GPU does not support shaderFloat64");

        Fields fields_read = create_fields(context, nx, ny, nz);
        Fields fields_write = create_fields(context, nx, ny, nz);
        gpu::Buffer cell_type = create_cell_types(context, nx, ny, nz, object_voxels);

#ifdef NS_VIEWER
        constexpr uint64_t snap_every = 9990; // multiple of itter
        gpu::Kernel snapshot_kernel{};
        gpu::Kernel range_kernel{};
        gpu::Kernel streamline_kernel{};
        gpu::Buffer snapshot_buffer{};
        gpu::Buffer range_buffer{};
        gpu::Buffer streamline_buffer{};
        bool stats_reported = false;
        bool paths_reported = false;
        const uint32_t sx = nx, sy = ny, sz = nz;
        const size_t sample_count = size_t{sx} * sy * sz;
        const uint32_t range_groups = gpu::group_count(sample_count, 256);
        constexpr uint32_t range_stride = 32;
        std::vector<float> range_partials(size_t{range_groups} * range_stride);
        std::array<uint64_t, 4> nan_first_steps{}, inf_first_steps{};
        std::array<uint64_t, 4> zero_first_steps{};
        nan_first_steps.fill(UINT64_MAX);
        inf_first_steps.fill(UINT64_MAX);
        zero_first_steps.fill(UINT64_MAX);
        std::array<uint32_t, 4> nan_first_indices{}, inf_first_indices{}, zero_first_indices{};
        nan_first_indices.fill(UINT32_MAX);
        inf_first_indices.fill(UINT32_MAX);
        zero_first_indices.fill(UINT32_MAX);
        constexpr const char* invalid_field_names[] = {"U", "V", "W", "P"};
        constexpr uint32_t max_seed_side = 32, max_stream_steps = 512;
        if (visualize) {
            snapshot_kernel = context.create_kernel(NS_SHADER_DIR "/snapshot.comp.spv", 6, sizeof(SnapshotPush));
            range_kernel = context.create_kernel(NS_SHADER_DIR "/range.comp.spv", 2, sizeof(RangePush));
            streamline_kernel = context.create_kernel(NS_SHADER_DIR "/streamline.comp.spv", 6, sizeof(StreamlinePush));
            snapshot_buffer = context.create_buffer(sample_count * 5 * sizeof(float));
            range_buffer = context.create_buffer(range_partials.size() * sizeof(float));
            streamline_buffer = context.create_buffer(size_t{max_seed_side} * max_seed_side * max_stream_steps * 4 * sizeof(float));
        }
#endif

        gpu::Kernel kernelSolver = context.create_kernel(NS_SHADER_DIR "/solve.comp.spv", 9, sizeof(GridInfo));

        GridInfo grid{
            0.000002f,
            nx, ny, nz,
            static_cast<gpu::real>(cell_size),
            1.225f,
            1.81e-5,
            0,
            120, 
            9.23f
        };
#ifdef NS_VIEWER
        if (visualizer) visualizer->set_physics(static_cast<float>(grid.d), static_cast<float>(grid.w));
#endif

        for(size_t i = 0; i < steps; i++) {
            context.dispatch(kernelSolver, {
                fields_read.pressure,
                fields_read.velocity_x,
                fields_read.velocity_y,
                fields_read.velocity_z,
                fields_write.pressure,
                fields_write.velocity_x,
                fields_write.velocity_y,
                fields_write.velocity_z,
                cell_type
            }, {gpu::group_count(threads, 256)}, &grid);

            std::swap(fields_read, fields_write);

#ifdef NS_VIEWER
            if (visualizer && (i % 64u) == 0u)
                visualizer->poll_events();
            if (visualizer && visualizer->open() &&
                (((i + 1u) % snap_every) == 0u || i + 1u == grid.itter)) {
                gpu::ViewState view = visualizer->view(i + 1u, grid.time, grid.itter,
                                                        static_cast<double>((i + 1u) / grid.itter) * grid.dt);
                const SnapshotPush snapshot_push{grid, static_cast<uint32_t>(i + 1u), view.inject_bad_values};
                context.dispatch(snapshot_kernel, {
                    fields_read.velocity_x,
                    fields_read.velocity_y,
                    fields_read.velocity_z,
                    fields_read.pressure,
                    cell_type,
                    snapshot_buffer
                }, {gpu::group_count(sample_count, 256)}, &snapshot_push);
                const RangePush range_push{static_cast<uint32_t>(sample_count), view.mode,
                                           static_cast<float>(grid.d), static_cast<float>(grid.w),
                                           grid.nx, grid.ny, grid.nz};
                context.dispatch(range_kernel, {snapshot_buffer, range_buffer},
                                  {range_groups}, &range_push);
                context.download(range_buffer, range_partials.data(), range_partials.size() * sizeof(float));
                float min_value = std::numeric_limits<float>::infinity();
                float max_value = -std::numeric_limits<float>::infinity();
                float pressure_min = std::numeric_limits<float>::infinity();
                float pressure_max = -std::numeric_limits<float>::infinity();
                float max_speed = 0.0f;
                uint32_t valid = 0, invalid = 0, active = 0;
                std::array<uint32_t, 4> nan_counts{}, inf_counts{}, zero_counts{};
                std::array<uint32_t, 4> current_nan_first{}, current_inf_first{}, current_zero_first{};
                current_nan_first.fill(UINT32_MAX);
                current_inf_first.fill(UINT32_MAX);
                current_zero_first.fill(UINT32_MAX);
                for (uint32_t group = 0; group < range_groups; ++group) {
                    const size_t at = size_t{group} * range_stride;
                    min_value = std::min(min_value, range_partials[at]);
                    max_value = std::max(max_value, range_partials[at + 1]);
                    valid += static_cast<uint32_t>(range_partials[at + 2]);
                    invalid += static_cast<uint32_t>(range_partials[at + 3]);
                    active += static_cast<uint32_t>(range_partials[at + 4]);
                    max_speed = std::max(max_speed, range_partials[at + 5]);
                    pressure_min = std::min(pressure_min, range_partials[at + 22]);
                    pressure_max = std::max(pressure_max, range_partials[at + 23]);
                    for (size_t field = 0; field < 4; ++field) {
                        nan_counts[field] += static_cast<uint32_t>(range_partials[at + 6 + field]);
                        inf_counts[field] += static_cast<uint32_t>(range_partials[at + 10 + field]);
                        const uint32_t first_nan = std::bit_cast<uint32_t>(range_partials[at + 14 + field]);
                        const uint32_t first_inf = std::bit_cast<uint32_t>(range_partials[at + 18 + field]);
                        zero_counts[field] += static_cast<uint32_t>(range_partials[at + 24 + field]);
                        const uint32_t first_zero = std::bit_cast<uint32_t>(range_partials[at + 28 + field]);
                        if (first_nan < current_nan_first[field]) current_nan_first[field] = first_nan;
                        if (first_inf < current_inf_first[field]) current_inf_first[field] = first_inf;
                        if (first_zero < current_zero_first[field]) current_zero_first[field] = first_zero;
                    }
                }
                if (!valid) min_value = max_value = 0.0f;
                if (pressure_min > pressure_max) pressure_min = pressure_max = 0.0f;
                for (size_t field = 0; field < 4; ++field) {
                    if (nan_counts[field] && nan_first_steps[field] == UINT64_MAX) {
                        nan_first_steps[field] = i + 1u;
                        nan_first_indices[field] = current_nan_first[field];
                        std::fprintf(stderr, "viewer warning: %s has %u NaN values first seen at step %llu cell %u\n",
                                     invalid_field_names[field], nan_counts[field],
                                     static_cast<unsigned long long>(nan_first_steps[field]), nan_first_indices[field]);
                    }
                    if (inf_counts[field] && inf_first_steps[field] == UINT64_MAX) {
                        inf_first_steps[field] = i + 1u;
                        inf_first_indices[field] = current_inf_first[field];
                        std::fprintf(stderr, "viewer warning: %s has %u Inf values first seen at step %llu cell %u\n",
                                     invalid_field_names[field], inf_counts[field],
                                     static_cast<unsigned long long>(inf_first_steps[field]), inf_first_indices[field]);
                    }
                    if (zero_counts[field] && zero_first_steps[field] == UINT64_MAX) {
                        zero_first_steps[field] = i + 1u;
                        zero_first_indices[field] = current_zero_first[field];
                        std::fprintf(stderr, "viewer warning: %s has %u exact zero values first seen at step %llu cell %u\n",
                                     invalid_field_names[field], zero_counts[field],
                                     static_cast<unsigned long long>(zero_first_steps[field]), zero_first_indices[field]);
                    }
                }
                visualizer->set_range(min_value, max_value, valid, invalid, max_speed);
                visualizer->set_pressure_range(pressure_min, pressure_max);
                visualizer->set_invalid_stats(nan_counts, inf_counts, nan_first_steps, inf_first_steps,
                                              nan_first_indices, inf_first_indices, zero_counts,
                                              zero_first_steps, zero_first_indices);
                view = visualizer->view(i + 1u, grid.time, grid.itter,
                                        static_cast<double>((i + 1u) / grid.itter) * grid.dt);
                if (!stats_reported && i >= snap_every) {
                    std::fprintf(stderr, "viewer snapshot @ step %zu: fluid=%u active=%u invalid=%u value=[%.6g, %.6g]\n",
                                 i + 1u, valid, active, invalid, min_value, max_value);
                    stats_reported = true;
                }
                if (view.show_streamlines) {
                    const uint32_t seed_side = static_cast<uint32_t>(std::sqrt(view.streamline_seeds));
                    const StreamlinePush params{grid, seed_side, seed_side, view.streamline_steps, 0.35f, view.mode};
                    context.dispatch(streamline_kernel, {
                        fields_read.velocity_x,
                        fields_read.velocity_y,
                        fields_read.velocity_z,
                        fields_read.pressure,
                        cell_type,
                        streamline_buffer
                    }, {gpu::group_count(view.streamline_seeds, 64)}, &params);
                    if (!paths_reported && i >= snap_every) {
                        const size_t path_values = size_t{view.streamline_seeds} * view.streamline_steps * 4;
                        std::vector<float> paths(path_values);
                        context.download(streamline_buffer, paths.data(), paths.size() * sizeof(float));
                        size_t moving_points = 0;
                        float min_x = 1.0f, max_x = -1.0f, min_y = 1.0f, max_y = -1.0f, min_z = 1.0f, max_z = -1.0f;
                        for (size_t point = 0; point < path_values / 4; ++point) if (std::abs(paths[point * 4 + 3]) > 1.0e-8f) {
                            ++moving_points;
                            min_x = std::min(min_x, paths[point * 4]); max_x = std::max(max_x, paths[point * 4]);
                            min_y = std::min(min_y, paths[point * 4 + 1]); max_y = std::max(max_y, paths[point * 4 + 1]);
                            min_z = std::min(min_z, paths[point * 4 + 2]); max_z = std::max(max_z, paths[point * 4 + 2]);
                        }
                        std::fprintf(stderr, "streamline output: active_vertices=%zu/%zu bounds=[%.3g,%.3g]x[%.3g,%.3g]x[%.3g,%.3g]\n",
                                     moving_points, path_values / 4, min_x, max_x, min_y, max_y, min_z, max_z);
                        paths_reported = true;
                    }
                }
                context.draw(snapshot_buffer, streamline_buffer, view);
                if (view.capture_screenshot) visualizer->clear_screenshot_request();
            } else if (visualizer && visualizer->open() && (i % 256u) == 0u) {
                gpu::ViewState view = visualizer->view(i + 1u, grid.time, grid.itter,
                                                       static_cast<double>((i + 1u) / grid.itter) * grid.dt);
                context.draw(snapshot_buffer, streamline_buffer, view, false);
                if (view.capture_screenshot) visualizer->clear_screenshot_request();
            }
#endif

                //report_max(context, fields_read.pressure,   size_t{grid.nx} * grid.ny * grid.nz,       "pressure");
                //report_max(context, fields_read.velocity_x, size_t{grid.nx + 1} * grid.ny * grid.nz,   "velocity_x");
                //report_max(context, fields_read.velocity_y, size_t{grid.nx} * (grid.ny + 1) * grid.nz, "velocity_y");
                //report_max(context, fields_read.velocity_z, size_t{grid.nx} * grid.ny * (grid.nz + 1), "velocity_z");

                //context.sync();
                //bool bad = false;
                //bad |= has_nan(context, fields_read.pressure,   size_t{grid.nx} * grid.ny * grid.nz,       "pressure");
                //bad |= has_nan(context, fields_read.velocity_x, size_t{grid.nx + 1} * grid.ny * grid.nz,   "velocity_x");
                //bad |= has_nan(context, fields_read.velocity_y, size_t{grid.nx} * (grid.ny + 1) * grid.nz, "velocity_y");
                //bad |= has_nan(context, fields_read.velocity_z, size_t{grid.nx} * grid.ny * (grid.nz + 1), "velocity_z");
                //if (bad) {
                //    std::fprintf(stderr, "stopped at step %zu\n", i);
                //    break;
                //}

            grid.time++;
            if(grid.time >= grid.itter)grid.time = 0;
        }

        context.sync();

        gpu::Buffer pda = create_field3(context, nx * ny * nz / 256);
        gpu::Buffer vda = create_field3(context, nx * ny * nz / 256);
        gpu::Buffer tda = create_field3(context, nx * ny * nz / 256);
        gpu::Buffer mv = create_field3(context, nx * ny * nz / 256);

        gpu::Buffer areaX = create_field(context, ny * nz / 256);
        gpu::Buffer areaY = create_field(context, nx * nz / 256);
        gpu::Buffer areaZ = create_field(context, nx * ny / 256);

        gpu::Kernel kernelRes = context.create_kernel(NS_SHADER_DIR "/res.comp.spv", 9, sizeof(GridInfo));
        gpu::Kernel kernelArea = context.create_kernel(NS_SHADER_DIR "/area.comp.spv", 2, sizeof(AreaData));

        AreaData area_data{
            grid.nx, 
            grid.ny, 
            grid.nz, 
            grid.w, 
            0
        };
        
        gpu::real tdx = 0.0f, tdy = 0.0f, tdz = 0.0f, pdx = 0.0f, pdy = 0.0f, pdz = 0.0f, vdx = 0.0f, vdy = 0.0f, vdz = 0.0f, v_maxx = 0.0f, v_maxy = 0.0f, v_maxz = 0.0f, ax = 0.0f, ay = 0.0f, az = 0.0f;

        std::vector<gpu::real> areaX_vec(ny * nz / 256);
        std::vector<gpu::real> areaY_vec(nx * nz / 256);
        std::vector<gpu::real> areaZ_vec(nx * ny / 256);

        context.dispatch(kernelArea, {
            cell_type, 
            areaX
        }, {gpu::group_count(threads, 256)}, &area_data);
        context.sync();
        context.download(areaX, areaX_vec.data(), areaX_vec.size() * sizeof(gpu::real));
        area_data.dir = 1;
        context.dispatch(kernelArea, {
            cell_type, 
            areaY
        }, {gpu::group_count(threads, 256)}, &area_data);
        context.sync();
        context.download(areaY, areaY_vec.data(), areaY_vec.size() * sizeof(gpu::real));
        area_data.dir = 2;
        context.dispatch(kernelArea, {
            cell_type, 
            areaZ
        }, {gpu::group_count(threads, 256)}, &area_data);
        context.download(areaZ, areaZ_vec.data(), areaZ_vec.size() * sizeof(gpu::real));

        context.dispatch(kernelRes, {
            fields_read.pressure,
            fields_read.velocity_x,
            fields_read.velocity_y,
            fields_read.velocity_z,
            cell_type,
            pda,
            vda,
            tda,
            mv
        }, {gpu::group_count(threads, 256)}, &grid);

        context.sync();

        std::vector<gpu::real> maxv_vec(nx * ny * nz / 256 * 4);
        std::vector<gpu::real> td_vec(nx * ny * nz / 256 * 4);
        std::vector<gpu::real> pd_vec(nx * ny * nz / 256 * 4);
        std::vector<gpu::real> vd_vec(nx * ny * nz / 256 * 4);
        context.download(mv, maxv_vec.data(), maxv_vec.size() * sizeof(gpu::real));
        context.download(tda, td_vec.data(), td_vec.size() * sizeof(gpu::real));
        context.download(pda, pd_vec.data(), pd_vec.size() * sizeof(gpu::real));
        context.download(vda, vd_vec.data(), vd_vec.size() * sizeof(gpu::real));

        for(size_t i = 0; i < nx * ny * nz / 256; i++) {
            tdx += td_vec[4 * i + 0];
            tdy += td_vec[4 * i + 1];
            tdz += td_vec[4 * i + 2];
            pdx += pd_vec[4 * i + 0];
            pdy += pd_vec[4 * i + 1];
            pdz += pd_vec[4 * i + 2];
            vdx += vd_vec[4 * i + 0];
            vdy += vd_vec[4 * i + 1];
            vdz += vd_vec[4 * i + 2];
            v_maxx = v_maxx > maxv_vec[4 * i + 0] ? v_maxx : maxv_vec[4 * i + 0];
            v_maxy = v_maxy > maxv_vec[4 * i + 1] ? v_maxy : maxv_vec[4 * i + 1];
            v_maxz = v_maxz > maxv_vec[4 * i + 2] ? v_maxz : maxv_vec[4 * i + 2];
        }

        for(auto i : areaX_vec)ax += i;
        for(auto i : areaY_vec)ay += i;
        for(auto i : areaZ_vec)az += i;

        std::printf("%s: simulation finished (fp%d)\n", context.device_name(), int(8 * sizeof(gpu::real)));
        std::printf(
            "Total drag x: %f\n"
            "Total drag y: %f\n"
            "Total drag z: %f\n"
            "Total pressure drag x: %f\n"
            "Total pressure drag y: %f\n"
            "Total pressure drag z: %f\n"
            "Total viscous drag x: %f\n"
            "Total viscous drag y: %f\n"
            "Total viscous drag z: %f\n"
            "PV drag ratio x: %f\n"
            "PV drag ratio y: %f\n"
            "PV drag ratio z: %f\n"
            "Projection area x: %f\n"
            "Projection area y: %f\n"
            "Projection area z: %f\n"
            "Cd: %f\n"
            "Cl: %f\n"
            "Cs: %f\n"
            "Fastest velocity x: %f\n"
            "Fastest velocity y: %f\n"
            "Fastest velocity z: %f\n", 
            tdx, 
            tdy, 
            tdz, 
            pdx, 
            pdy, 
            pdz, 
            vdx, 
            vdy, 
            vdz, 
            pdx / vdx, 
            pdy / vdy, 
            pdz / vdz, 
            ax, 
            ay, 
            az, 
            (2 * tdx) / (grid.d * grid.tap_flow * grid.tap_flow * ax), 
            (2 * tdy) / (grid.d * grid.tap_flow * grid.tap_flow * ay), 
            (2 * tdz) / (grid.d * grid.tap_flow * grid.tap_flow * az), 
            v_maxx, 
            v_maxy, 
            v_maxz
        );
    #ifdef NS_VIEWER
        if (visualizer) visualizer->set_drag(static_cast<float>(tdx));
        while (visualizer && visualizer->open()) {
            visualizer->poll_events();
            gpu::ViewState view = visualizer->view(steps, grid.time, grid.itter, static_cast<double>(steps / grid.itter) * grid.dt);
            context.draw(snapshot_buffer, streamline_buffer, view);
            if (view.capture_screenshot) visualizer->clear_screenshot_request();
        }
    #endif
    } catch (const gpu::Error& error) {
        std::fprintf(stderr, "GPU error: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }

    return 0;
}