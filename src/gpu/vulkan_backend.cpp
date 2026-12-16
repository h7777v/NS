#include "gpu.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#ifdef NS_VIEWER
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#endif

namespace gpu {
namespace {

constexpr uint32_t kMaxBuffersPerKernel = 16;
constexpr uint32_t kMaxPushBytes = 128;
constexpr uint32_t kMaxSetsPerBatch = 1024;

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kXfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
constexpr VkPipelineStageFlags2 kHost = VK_PIPELINE_STAGE_2_HOST_BIT;
constexpr VkAccessFlags2 kStorageRW =
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS)
        throw Error(std::string(what) + " failed (VkResult " + std::to_string(r) + ")", r);
}
#define VK(call) check((call), #call)

std::vector<uint32_t> read_spirv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw Error("cannot open SPIR-V file: " + path);
    const std::streamsize n = f.tellg();
    if (n <= 0 || n % 4 != 0) throw Error("invalid SPIR-V file size: " + path);
    std::vector<uint32_t> words(static_cast<size_t>(n) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(words.data()), n);
    if (!f) throw Error("failed to read SPIR-V file: " + path);
    return words;
}

bool has_instance_layer(const char* name) {
    uint32_t n = 0;
    vkEnumerateInstanceLayerProperties(&n, nullptr);
    std::vector<VkLayerProperties> layers(n);
    vkEnumerateInstanceLayerProperties(&n, layers.data());
    return std::any_of(layers.begin(), layers.end(),
                       [&](const VkLayerProperties& p) { return !std::strcmp(p.layerName, name); });
}

struct BufferData {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct KernelData {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t nbuf = 0;
    uint32_t push = 0;
};

}

struct Context::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t family = 0;

    VkPhysicalDeviceMemoryProperties mem_props{};
    VkDeviceSize max_storage_range = 0;
    std::array<uint32_t, 3> max_groups{};
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {};
    bool fp64 = false;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    bool recording = false;

#ifdef NS_VIEWER
    SDL_Window* window = nullptr;
#endif
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swap_format = VK_FORMAT_UNDEFINED;
    VkExtent2D swap_extent{};
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkImage depth_image = VK_NULL_HANDLE;
    VkDeviceMemory depth_memory = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    std::vector<VkImage> swap_images;
    std::vector<VkImageView> swap_views;
    bool screenshot_supported = false;
    BufferData screenshot_data;
    void* screenshot_ptr = nullptr;
    uint32_t screenshot_sequence = 0;
    std::vector<VkFramebuffer> framebuffers;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkDescriptorSetLayout view_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool view_desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet snapshot_set = VK_NULL_HANDLE;
    VkDescriptorSet streamline_set = VK_NULL_HANDLE;
    VkDescriptorSet overlay_set = VK_NULL_HANDLE;
    VkPipelineLayout view_layout = VK_NULL_HANDLE;
    VkPipeline cell_pipe = VK_NULL_HANDLE;
    VkPipeline line_pipe = VK_NULL_HANDLE;
    VkPipeline particle_pipe = VK_NULL_HANDLE;
    VkPipeline domain_pipe = VK_NULL_HANDLE;
    VkPipeline bad_mark_pipe = VK_NULL_HANDLE;
    VkPipeline shape_solid_pipe = VK_NULL_HANDLE;
    VkPipeline shape_alpha_pipe = VK_NULL_HANDLE;
    VkPipeline colorbar_pipe = VK_NULL_HANDLE;
    VkPipeline background_pipe = VK_NULL_HANDLE;
    VkPipeline triad_pipe = VK_NULL_HANDLE;
    VkPipeline overlay_pipe = VK_NULL_HANDLE;
    VkCommandBuffer draw_cmd = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
    std::vector<VkSemaphore> presented;
    VkFence draw_fence = VK_NULL_HANDLE;
    BufferData overlay_data;
    uint32_t* overlay_text = nullptr;

    BufferData staging;
    void* staging_ptr = nullptr;

    std::vector<BufferData> buffers;
    std::vector<KernelData> kernels;

    std::array<VkDescriptorBufferInfo, kMaxBuffersPerKernel> dinfo{};
    std::array<VkWriteDescriptorSet, kMaxBuffersPerKernel> dwrite{};

    ~Impl() { destroy(); }

    void init(const Options& opt) {
        if (opt.staging_bytes == 0) throw Error("staging_bytes must be > 0");
#ifdef NS_VIEWER
        window = static_cast<SDL_Window*>(opt.window);
#endif
        create_instance(opt.enable_validation);
    #ifdef NS_VIEWER
        if (opt.window) {
            if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(opt.window), instance, nullptr, &surface))
            throw Error(std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError());
        }
    #else
        if (opt.window) throw Error("window presentation is unavailable; rebuild with NS_VIEWER");
    #endif
        pick_device();
        create_device();
        create_submission_objects();
        staging = make_buffer(opt.staging_bytes,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK(vkMapMemory(device, staging.mem, 0, VK_WHOLE_SIZE, 0, &staging_ptr));
    #ifdef NS_VIEWER
        if (surface) create_viewer();
    #endif
    }

    void create_instance(bool validation) {
        const char* layer = "VK_LAYER_KHRONOS_validation";
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "NS", 1, "NS", 1,
                              VK_API_VERSION_1_3};
        VkInstanceCreateInfo ci{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app};
    #ifdef NS_VIEWER
        uint32_t extension_count = 0;
        const char* const* sdl_extensions = nullptr;
        if (SDL_WasInit(SDL_INIT_VIDEO)) {
            sdl_extensions = SDL_Vulkan_GetInstanceExtensions(&extension_count);
            if (!sdl_extensions) throw Error(std::string("SDL_Vulkan_GetInstanceExtensions failed: ") + SDL_GetError());
            ci.enabledExtensionCount = extension_count;
            ci.ppEnabledExtensionNames = sdl_extensions;
        }
    #endif
        if (validation) {
            if (has_instance_layer(layer)) {
                ci.enabledLayerCount = 1;
                ci.ppEnabledLayerNames = &layer;
            } else {
                std::fprintf(stderr, "gpu: validation layer requested but not installed\n");
            }
        }
        VK(vkCreateInstance(&ci, nullptr, &instance));
    }

    static bool has_fp64(VkPhysicalDevice d) {
        VkPhysicalDeviceFeatures f;
        vkGetPhysicalDeviceFeatures(d, &f);
        return f.shaderFloat64 == VK_TRUE;
    }

    static bool has_sync2(VkPhysicalDevice d) {
        VkPhysicalDeviceVulkan13Features f13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 f2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f13};
        vkGetPhysicalDeviceFeatures2(d, &f2);
        return f13.synchronization2 == VK_TRUE;
    }

    static int compute_family(VkPhysicalDevice d, VkSurfaceKHR surface) {
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &n, nullptr);
        std::vector<VkQueueFamilyProperties> f(n);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &n, f.data());
        for (uint32_t i = 0; i < n; ++i) {
            if ((f[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
            if (surface) {
                if ((f[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) continue;
                VkBool32 present = VK_FALSE;
                if (vkGetPhysicalDeviceSurfaceSupportKHR(d, i, surface, &present) != VK_SUCCESS || !present) continue;
            }
            return static_cast<int>(i);
        }
        return -1;
    }

    static bool has_swapchain(VkPhysicalDevice d) {
        uint32_t count = 0;
        if (vkEnumerateDeviceExtensionProperties(d, nullptr, &count, nullptr) != VK_SUCCESS) return false;
        std::vector<VkExtensionProperties> extensions(count);
        if (vkEnumerateDeviceExtensionProperties(d, nullptr, &count, extensions.data()) != VK_SUCCESS) return false;
        return std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties& e) {
            return std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0;
        });
    }

    static int score_device(VkPhysicalDevice d, VkSurfaceKHR surface) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.apiVersion < VK_API_VERSION_1_3 || !has_sync2(d) || compute_family(d, surface) < 0) return -1;
        if (surface && !has_swapchain(d)) return -1;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 3;
        return p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
    }

    void pick_device() {
        uint32_t n = 0;
        VK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
        std::vector<VkPhysicalDevice> devs(n);
        VK(vkEnumeratePhysicalDevices(instance, &n, devs.data()));
        int best = -1;
        for (VkPhysicalDevice d : devs) {
            if (score_device(d, surface) > best) {
                best = score_device(d, surface);
                phys = d;
            }
        }
        if (best < 0) throw Error("no Vulkan 1.3 device with a compute queue found");

        family = static_cast<uint32_t>(compute_family(phys, surface));
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(phys, &p);
        std::memcpy(name, p.deviceName, sizeof(name));
        fp64 = has_fp64(phys);
        max_storage_range = p.limits.maxStorageBufferRange;
        std::copy_n(p.limits.maxComputeWorkGroupCount, 3, max_groups.begin());
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    }

    void create_device() {
        float priority = 1.0f;
        VkDeviceQueueCreateInfo q{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  .queueFamilyIndex = family,
                                  .queueCount = 1,
                                  .pQueuePriorities = &priority};
        VkPhysicalDeviceVulkan13Features f13{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .synchronization2 = VK_TRUE};
        VkPhysicalDeviceFeatures enabled{.shaderFloat64 = fp64};
        const char* swapchain_extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        VkDeviceCreateInfo ci{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                              .pNext = &f13,
                              .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &q,
                              .enabledExtensionCount = surface ? 1u : 0u,
                              .ppEnabledExtensionNames = surface ? &swapchain_extension : nullptr,
                              .pEnabledFeatures = &enabled};
        VK(vkCreateDevice(phys, &ci, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);
    }

    void create_submission_objects() {
        VkCommandPoolCreateInfo pi{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                   .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                   .queueFamilyIndex = family};
        VK(vkCreateCommandPool(device, &pi, nullptr, &pool));

        VkCommandBufferAllocateInfo ai{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                       .commandPool = pool,
                                       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       .commandBufferCount = 1};
        VK(vkAllocateCommandBuffers(device, &ai, &cmd));

        VkFenceCreateInfo fi{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(device, &fi, nullptr, &fence));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                kMaxSetsPerBatch * kMaxBuffersPerKernel};
        VkDescriptorPoolCreateInfo di{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                      .maxSets = kMaxSetsPerBatch,
                                      .poolSizeCount = 1,
                                      .pPoolSizes = &ps};
        VK(vkCreateDescriptorPool(device, &di, nullptr, &desc_pool));
    }

    void destroy() noexcept {
        if (device) vkDeviceWaitIdle(device);
#ifdef NS_VIEWER
        destroy_viewer();
#endif
        for (KernelData& k : kernels) free_kernel(k);
        for (BufferData& b : buffers) free_buffer(b);
        if (device && staging_ptr) vkUnmapMemory(device, staging.mem);
        free_buffer(staging);
        if (device) {
            vkDestroyDescriptorPool(device, desc_pool, nullptr);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance && surface) vkDestroySurfaceKHR(instance, surface, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
        staging_ptr = nullptr;
    }

#ifdef NS_VIEWER
    struct DrawPush {
        float mvp[16];
        uint32_t dims_mode[4];
        float params[4];
        float physical[4];
    };

    VkShaderModule make_shader(const char* name) {
        const auto code = read_spirv(std::string(NS_SHADER_DIR) + "/" + name);
        VkShaderModuleCreateInfo ci{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = code.size() * sizeof(uint32_t),
                                    .pCode = code.data()};
        VkShaderModule shader = VK_NULL_HANDLE;
        VK(vkCreateShaderModule(device, &ci, nullptr, &shader));
        return shader;
    }

    VkPipeline make_graphics_pipeline(const char* vertex_name, const char* fragment_name,
                                      VkPrimitiveTopology topology, bool depth_test,
                                      bool blend_enabled = false, bool depth_write = true) {
        VkShaderModule vert = make_shader(vertex_name);
        VkShaderModule frag = VK_NULL_HANDLE;
        try {
            frag = make_shader(fragment_name);
            VkPipelineShaderStageCreateInfo stages[2] = {
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main"},
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main"}};
            VkPipelineVertexInputStateCreateInfo vi{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                       .topology = topology};
            VkPipelineViewportStateCreateInfo vp{.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                                   .viewportCount = 1, .scissorCount = 1};
            VkPipelineRasterizationStateCreateInfo rs{.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                       .polygonMode = VK_POLYGON_MODE_FILL,
                                                       .cullMode = VK_CULL_MODE_NONE,
                                                       .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                                                       .lineWidth = 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                     .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo ds{.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                                                      .depthTestEnable = depth_test,
                                                      .depthWriteEnable = depth_test && depth_write,
                                                      .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL};
            VkPipelineColorBlendAttachmentState blend_attachment{.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                                                            VK_COLOR_COMPONENT_G_BIT |
                                                                            VK_COLOR_COMPONENT_B_BIT |
                                                                            VK_COLOR_COMPONENT_A_BIT};
            if (blend_enabled) {
                blend_attachment.blendEnable = VK_TRUE;
                blend_attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                blend_attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                blend_attachment.colorBlendOp = VK_BLEND_OP_ADD;
                blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                blend_attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                blend_attachment.alphaBlendOp = VK_BLEND_OP_ADD;
            }
            VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                                       .attachmentCount = 1, .pAttachments = &blend_attachment};
            const VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dynamic{.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                                      .dynamicStateCount = 2, .pDynamicStates = dynamics};
            VkGraphicsPipelineCreateInfo pi{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                             .stageCount = 2, .pStages = stages,
                                             .pVertexInputState = &vi, .pInputAssemblyState = &ia,
                                             .pViewportState = &vp, .pRasterizationState = &rs,
                                             .pMultisampleState = &ms, .pDepthStencilState = &ds,
                                             .pColorBlendState = &blend, .pDynamicState = &dynamic,
                                             .layout = view_layout, .renderPass = render_pass,
                                             .subpass = 0};
            VkPipeline pipe = VK_NULL_HANDLE;
            VK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe));
            vkDestroyShaderModule(device, frag, nullptr);
            vkDestroyShaderModule(device, vert, nullptr);
            return pipe;
        } catch (...) {
            if (frag) vkDestroyShaderModule(device, frag, nullptr);
            vkDestroyShaderModule(device, vert, nullptr);
            throw;
        }
    }

    void create_viewer() {
        VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .bindingCount = 1, .pBindings = &binding};
        VK(vkCreateDescriptorSetLayout(device, &li, nullptr, &view_set_layout));
        VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DrawPush)};
        VkPipelineLayoutCreateInfo pli{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = 1, .pSetLayouts = &view_set_layout,
                                        .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
        VK(vkCreatePipelineLayout(device, &pli, nullptr, &view_layout));

        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo dpi{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                        .maxSets = 3, .poolSizeCount = 1, .pPoolSizes = &pool_size};
        VK(vkCreateDescriptorPool(device, &dpi, nullptr, &view_desc_pool));
        VkDescriptorSetLayout layouts[] = {view_set_layout, view_set_layout, view_set_layout};
        VkDescriptorSet sets[3]{};
        VkDescriptorSetAllocateInfo dai{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                         .descriptorPool = view_desc_pool,
                         .descriptorSetCount = 3, .pSetLayouts = layouts};
        VK(vkAllocateDescriptorSets(device, &dai, sets));
        snapshot_set = sets[0];
        streamline_set = sets[1];
        overlay_set = sets[2];
        overlay_data = make_buffer(256 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK(vkMapMemory(device, overlay_data.mem, 0, VK_WHOLE_SIZE,
                   0, reinterpret_cast<void**>(&overlay_text)));
        std::fill_n(overlay_text, 256, 0u);

        VkCommandBufferAllocateInfo cai{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                         .commandBufferCount = 1};
        VK(vkAllocateCommandBuffers(device, &cai, &draw_cmd));
        VkSemaphoreCreateInfo si{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK(vkCreateSemaphore(device, &si, nullptr, &acquired));
        VkFenceCreateInfo fi{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                             .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        VK(vkCreateFence(device, &fi, nullptr, &draw_fence));

        create_swapchain();
        create_screenshot_buffer();
        const VkFormat depth_candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM};
        for (VkFormat candidate : depth_candidates) {
            VkFormatProperties props{};
            vkGetPhysicalDeviceFormatProperties(phys, candidate, &props);
            if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
                depth_format = candidate;
                break;
            }
        }
        if (depth_format == VK_FORMAT_UNDEFINED) throw Error("device has no supported depth attachment format");
                VkAttachmentDescription attachments[2] = {
                        {.format = swap_format, .samples = VK_SAMPLE_COUNT_1_BIT,
                         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR},
                        {.format = depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
                         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};
        VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
                VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                                            .colorAttachmentCount = 1, .pColorAttachments = &color,
                                                                            .pDepthStencilAttachment = &depth};
        VkSubpassDependency dependency{.srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0,
                                                                                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                                                                                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                                                                                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                                                                                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                                                                                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                                                                                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
        VkRenderPassCreateInfo rpi{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                                                     .attachmentCount = 2, .pAttachments = attachments,
                                   .subpassCount = 1, .pSubpasses = &subpass,
                                   .dependencyCount = 1, .pDependencies = &dependency};
        VK(vkCreateRenderPass(device, &rpi, nullptr, &render_pass));
        create_framebuffers();
        cell_pipe = make_graphics_pipeline("render.vert.spv", "slice.frag.spv",
                                           VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, false, false);
        line_pipe = make_graphics_pipeline("line.vert.spv", "line.frag.spv",
                                           VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, false, false);
        particle_pipe = make_graphics_pipeline("particle.vert.spv", "particle.frag.spv",
                               VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, true, false);
        domain_pipe = make_graphics_pipeline("domain.vert.spv", "render.frag.spv",
                                             VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false);
        bad_mark_pipe = make_graphics_pipeline("badmark.vert.spv", "render.frag.spv",
                               VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false);
        shape_solid_pipe = make_graphics_pipeline("surface.vert.spv", "surface.frag.spv",
                              VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
        shape_alpha_pipe = make_graphics_pipeline("surface.vert.spv", "surface.frag.spv",
                              VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, true, false);
        colorbar_pipe = make_graphics_pipeline("colorbar.vert.spv", "colorbar.frag.spv",
                                               VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        background_pipe = make_graphics_pipeline("background.vert.spv", "background.frag.spv",
                             VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
        triad_pipe = make_graphics_pipeline("triad.vert.spv", "render.frag.spv",
                           VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false);
        overlay_pipe = make_graphics_pipeline("overlay.vert.spv", "overlay.frag.spv",
                              VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, true, false);
    }

    void create_swapchain() {
        VkSurfaceCapabilitiesKHR caps{};
        VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
        if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            throw Error("SDL Vulkan surface cannot be used as a color attachment");
        uint32_t format_count = 0;
        VK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &format_count, nullptr));
        std::vector<VkSurfaceFormatKHR> formats(format_count);
        VK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &format_count, formats.data()));
        if (formats.empty()) throw Error("surface has no Vulkan formats");
        VkSurfaceFormatKHR selected = formats.front();
        bool selected_existing = false;
        if (swap_format != VK_FORMAT_UNDEFINED) {
            for (const auto& f : formats) if (f.format == swap_format) {
                selected = f;
                selected_existing = true;
                break;
            }
        }
        if (!selected_existing) for (const auto& f : formats)
            if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                selected = f;
                break;
            }
        if (swap_format != VK_FORMAT_UNDEFINED && !selected_existing)
            throw Error("SDL Vulkan surface format changed during resize");
        swap_format = selected.format;
        if (caps.currentExtent.width != UINT32_MAX) swap_extent = caps.currentExtent;
        else {
            int width = 0, height = 0;
            SDL_GetWindowSizeInPixels(window, &width, &height);
            swap_extent.width = std::clamp(static_cast<uint32_t>(std::max(width, 1)),
                                           caps.minImageExtent.width, caps.maxImageExtent.width);
            swap_extent.height = std::clamp(static_cast<uint32_t>(std::max(height, 1)),
                                            caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        uint32_t image_count = caps.minImageCount + 1;
        if (caps.maxImageCount && image_count > caps.maxImageCount) image_count = caps.maxImageCount;
        VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        if (!(caps.supportedCompositeAlpha & alpha)) {
            const VkCompositeAlphaFlagBitsKHR candidates[] = {VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR};
            for (auto candidate : candidates)
                if (caps.supportedCompositeAlpha & candidate) { alpha = candidate; break; }
        }
        screenshot_supported = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 &&
                      (swap_format == VK_FORMAT_B8G8R8A8_UNORM || swap_format == VK_FORMAT_B8G8R8A8_SRGB ||
                       swap_format == VK_FORMAT_R8G8B8A8_UNORM || swap_format == VK_FORMAT_R8G8B8A8_SRGB);
        VkImageUsageFlags image_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (screenshot_supported) image_usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkSwapchainCreateInfoKHR ci{.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
                                     .surface = surface, .minImageCount = image_count,
                                     .imageFormat = swap_format, .imageColorSpace = selected.colorSpace,
                                     .imageExtent = swap_extent, .imageArrayLayers = 1,
                         .imageUsage = image_usage,
                                     .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
                                     .preTransform = caps.currentTransform,
                                     .compositeAlpha = alpha, .presentMode = VK_PRESENT_MODE_FIFO_KHR,
                                     .clipped = VK_TRUE, .oldSwapchain = swapchain};
        VkSwapchainKHR next = VK_NULL_HANDLE;
        VK(vkCreateSwapchainKHR(device, &ci, nullptr, &next));
        if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
        swapchain = next;
        uint32_t count = 0;
        VK(vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr));
        swap_images.resize(count);
        VK(vkGetSwapchainImagesKHR(device, swapchain, &count, swap_images.data()));
        swap_views.resize(count);
        presented.resize(count, VK_NULL_HANDLE);
        for (uint32_t i = 0; i < count; ++i) {
            VkSemaphoreCreateInfo si{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VK(vkCreateSemaphore(device, &si, nullptr, &presented[i]));
            VkImageViewCreateInfo vi{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                      .image = swap_images[i], .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                      .format = swap_format,
                                      .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                                     VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                                      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            VK(vkCreateImageView(device, &vi, nullptr, &swap_views[i]));
        }
    }

    void create_screenshot_buffer() {
        if (screenshot_ptr) vkUnmapMemory(device, screenshot_data.mem);
        screenshot_ptr = nullptr;
        free_buffer(screenshot_data);
        if (!screenshot_supported) return;
        const VkDeviceSize bytes = VkDeviceSize(swap_extent.width) * swap_extent.height * 4u;
        screenshot_data = make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK(vkMapMemory(device, screenshot_data.mem, 0, VK_WHOLE_SIZE, 0, &screenshot_ptr));
    }

    void save_screenshot() {
        char path[64];
        std::snprintf(path, sizeof(path), "ns-screenshot-%04u.ppm", ++screenshot_sequence);
        std::ofstream file(path, std::ios::binary);
        if (!file) {
            std::fprintf(stderr, "viewer: could not write screenshot %s\n", path);
            return;
        }
        file << "P6\n" << swap_extent.width << " " << swap_extent.height << "\n255\n";
        const auto* pixels = static_cast<const uint8_t*>(screenshot_ptr);
        const bool bgra = swap_format == VK_FORMAT_B8G8R8A8_UNORM || swap_format == VK_FORMAT_B8G8R8A8_SRGB;
        for (size_t i = 0, count = size_t(swap_extent.width) * swap_extent.height; i < count; ++i) {
            const uint8_t rgb[3] = {pixels[i * 4u + (bgra ? 2u : 0u)], pixels[i * 4u + 1u],
                                    pixels[i * 4u + (bgra ? 0u : 2u)]};
            file.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
        }
        std::fprintf(stderr, "viewer: saved screenshot %s\n", path);
    }

    void create_framebuffers() {
        create_depth_buffer();
        framebuffers.resize(swap_views.size());
        for (size_t i = 0; i < swap_views.size(); ++i) {
            VkImageView attachments[] = {swap_views[i], depth_view};
            VkFramebufferCreateInfo ci{.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                        .renderPass = render_pass, .attachmentCount = 2,
                                        .pAttachments = attachments,
                                        .width = swap_extent.width, .height = swap_extent.height,
                                        .layers = 1};
            VK(vkCreateFramebuffer(device, &ci, nullptr, &framebuffers[i]));
        }
    }

    void create_depth_buffer() {
        VkImageCreateInfo ci{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                              .imageType = VK_IMAGE_TYPE_2D, .format = depth_format,
                              .extent = {swap_extent.width, swap_extent.height, 1},
                              .mipLevels = 1, .arrayLayers = 1,
                              .samples = VK_SAMPLE_COUNT_1_BIT,
                              .tiling = VK_IMAGE_TILING_OPTIMAL,
                              .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                              .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                              .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VK(vkCreateImage(device, &ci, nullptr, &depth_image));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, depth_image, &req);
        VkMemoryAllocateInfo ai{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                .allocationSize = req.size,
                                .memoryTypeIndex = find_memory_type(req.memoryTypeBits,
                                                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        VK(vkAllocateMemory(device, &ai, nullptr, &depth_memory));
        VK(vkBindImageMemory(device, depth_image, depth_memory, 0));
        VkImageViewCreateInfo vi{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                  .image = depth_image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                  .format = depth_format,
                                  .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
        VK(vkCreateImageView(device, &vi, nullptr, &depth_view));
    }

    void destroy_depth_buffer() noexcept {
        if (depth_view) vkDestroyImageView(device, depth_view, nullptr);
        if (depth_image) vkDestroyImage(device, depth_image, nullptr);
        if (depth_memory) vkFreeMemory(device, depth_memory, nullptr);
        depth_view = VK_NULL_HANDLE;
        depth_image = VK_NULL_HANDLE;
        depth_memory = VK_NULL_HANDLE;
    }

    void recreate_swapchain() {
        if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) return;
        vkDeviceWaitIdle(device);
        for (VkFramebuffer fb : framebuffers) vkDestroyFramebuffer(device, fb, nullptr);
        framebuffers.clear();
        for (VkImageView view : swap_views) vkDestroyImageView(device, view, nullptr);
        swap_views.clear();
        for (VkSemaphore semaphore : presented) if (semaphore) vkDestroySemaphore(device, semaphore, nullptr);
        presented.clear();
        destroy_depth_buffer();
        create_swapchain();
        create_framebuffers();
        create_screenshot_buffer();
    }

    void destroy_viewer() noexcept {
        if (!device) return;
        if (cell_pipe) vkDestroyPipeline(device, cell_pipe, nullptr);
        if (line_pipe) vkDestroyPipeline(device, line_pipe, nullptr);
        if (particle_pipe) vkDestroyPipeline(device, particle_pipe, nullptr);
        if (domain_pipe) vkDestroyPipeline(device, domain_pipe, nullptr);
        if (bad_mark_pipe) vkDestroyPipeline(device, bad_mark_pipe, nullptr);
        if (shape_solid_pipe) vkDestroyPipeline(device, shape_solid_pipe, nullptr);
        if (shape_alpha_pipe) vkDestroyPipeline(device, shape_alpha_pipe, nullptr);
        if (colorbar_pipe) vkDestroyPipeline(device, colorbar_pipe, nullptr);
        if (background_pipe) vkDestroyPipeline(device, background_pipe, nullptr);
        if (triad_pipe) vkDestroyPipeline(device, triad_pipe, nullptr);
        if (overlay_pipe) vkDestroyPipeline(device, overlay_pipe, nullptr);
        if (view_layout) vkDestroyPipelineLayout(device, view_layout, nullptr);
        if (view_desc_pool) vkDestroyDescriptorPool(device, view_desc_pool, nullptr);
        if (view_set_layout) vkDestroyDescriptorSetLayout(device, view_set_layout, nullptr);
        for (VkFramebuffer fb : framebuffers) vkDestroyFramebuffer(device, fb, nullptr);
        for (VkImageView view : swap_views) vkDestroyImageView(device, view, nullptr);
        destroy_depth_buffer();
        if (render_pass) vkDestroyRenderPass(device, render_pass, nullptr);
        if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
        if (draw_fence) vkDestroyFence(device, draw_fence, nullptr);
        if (acquired) vkDestroySemaphore(device, acquired, nullptr);
        for (VkSemaphore semaphore : presented) if (semaphore) vkDestroySemaphore(device, semaphore, nullptr);
        if (overlay_text) vkUnmapMemory(device, overlay_data.mem);
        overlay_text = nullptr;
        free_buffer(overlay_data);
        if (screenshot_ptr) vkUnmapMemory(device, screenshot_data.mem);
        screenshot_ptr = nullptr;
        free_buffer(screenshot_data);
    }

    void draw(Buffer snapshot, Buffer streamlines, const ViewState& view, bool wait_compute) {
        if (!surface || !swapchain) throw Error("viewer draw requested without an SDL Vulkan window");
        if (wait_compute) flush();
        VK(vkWaitForFences(device, 1, &draw_fence, VK_TRUE, UINT64_MAX));
        uint32_t image_index = 0;
        VkResult result = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, acquired, VK_NULL_HANDLE, &image_index);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) { recreate_swapchain(); return; }
        if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) check(result, "vkAcquireNextImageKHR");

        VkDescriptorBufferInfo snapshot_info{get(snapshot).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo line_info{get(streamlines).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo text_info{overlay_data.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[3] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = snapshot_set,
             .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             .pBufferInfo = &snapshot_info},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = streamline_set,
             .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             .pBufferInfo = &line_info},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = overlay_set,
             .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             .pBufferInfo = &text_info}};
        std::fill_n(overlay_text, 256, 0u);
        size_t text_row = 0, text_column = 0;
        for (size_t i = 0; i < sizeof(view.overlay_text) && view.overlay_text[i]; ++i) {
            if (view.overlay_text[i] == '\n') { ++text_row; text_column = 0; continue; }
            if (text_row < 4 && text_column < 64)
                overlay_text[text_row * 64 + text_column++] = static_cast<unsigned char>(view.overlay_text[i]);
        }
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

        VK(vkResetFences(device, 1, &draw_fence));
        VK(vkResetCommandBuffer(draw_cmd, 0));
        VkCommandBufferBeginInfo begin_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(draw_cmd, &begin_info));
        VkClearValue clear[2]{};
        clear[0].color = {{0.025f, 0.035f, 0.05f, 1.0f}};
        clear[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo render{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                      .renderPass = render_pass, .framebuffer = framebuffers[image_index],
                                      .renderArea = {{0, 0}, swap_extent},
                          .clearValueCount = 2, .pClearValues = clear};
        vkCmdBeginRenderPass(draw_cmd, &render, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport viewport{0.0f, 0.0f, static_cast<float>(swap_extent.width),
                            static_cast<float>(swap_extent.height), 0.0f, 1.0f};
        VkRect2D scissor{{0, 0}, swap_extent};
        vkCmdSetViewport(draw_cmd, 0, 1, &viewport);
        vkCmdSetScissor(draw_cmd, 0, 1, &scissor);

        vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, background_pipe);
        vkCmdDraw(draw_cmd, 3, 1, 0, 0);

        DrawPush push{};
        std::copy_n(view.mvp, 16, push.mvp);
        push.dims_mode[0] = view.nx;
        push.dims_mode[1] = view.ny;
        push.dims_mode[2] = view.nz;
        push.dims_mode[3] = view.mode;
        push.params[0] = view.color_range;
        push.params[1] = static_cast<float>(view.slice_axis);
        push.params[2] = static_cast<float>(view.slice_index);
        push.params[3] = static_cast<float>(view.shape_mode);
        push.physical[0] = view.density;
        push.physical[1] = view.cell_size;

        vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, domain_pipe);
        vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &snapshot_set, 0, nullptr);
        push.params[3] = 5.0f;
        vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        vkCmdDraw(draw_cmd, 24, 1, 0, 0);

        push.dims_mode[3] = view.mode;
        push.params[3] = static_cast<float>(view.shape_mode);
        vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cell_pipe);
        vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &snapshot_set, 0, nullptr);
        push.params[3] = static_cast<float>(view.show_contours);
        vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        const uint32_t sx = view.nx, sy = view.ny, sz = view.nz;
        const uint32_t samples = view.slice_axis == 0 ? sy * sz : view.slice_axis == 1 ? sx * sz : sx * sy;
        vkCmdDraw(draw_cmd, 6, samples, 0, 0);

        if (view.shape_mode != 2u) {
            vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              view.shape_mode == 1u ? shape_alpha_pipe : shape_solid_pipe);
            vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &snapshot_set, 0, nullptr);
            push.dims_mode[3] = view.surface_pressure;
            push.params[1] = view.pressure_min;
            push.params[2] = view.pressure_max;
            push.params[3] = static_cast<float>(view.shape_mode);
            vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            vkCmdDraw(draw_cmd, 36, sx * sy * sz, 0, 0);
        }

        if (view.show_q_surface) {
            vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shape_solid_pipe);
            vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &snapshot_set, 0, nullptr);
            push.dims_mode[3] = 2u;
            push.params[1] = view.q_threshold;
            push.params[2] = view.max_velocity;
            push.params[3] = 0.0f;
            vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            vkCmdDraw(draw_cmd, 36, sx * sy * sz, 0, 0);
        }

        if (view.show_streamlines) {
            vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipe);
            vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &streamline_set, 0, nullptr);
            push.dims_mode[3] = view.mode;
            push.params[1] = static_cast<float>(view.streamline_steps);
            vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            vkCmdDraw(draw_cmd, (view.streamline_steps - 1u) * 6u, view.streamline_seeds, 0, 0);
        }

        if (view.show_particles && view.show_streamlines) {
            vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_pipe);
            vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &streamline_set, 0, nullptr);
            push.params[1] = static_cast<float>(view.streamline_steps);
            push.params[2] = view.particle_phase;
            vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            vkCmdDraw(draw_cmd, 30, view.streamline_seeds, 0, 0);
        }

        if (view.show_bad_markers && view.invalid_samples) {
            vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bad_mark_pipe);
            vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &snapshot_set, 0, nullptr);
            push.dims_mode[3] = view.mode;
            vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            vkCmdDraw(draw_cmd, 6, sx * sy * sz, 0, 0);
        }

        vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, triad_pipe);
        vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        vkCmdDraw(draw_cmd, 22, 1, 0, 0);

        vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, colorbar_pipe);
        push.dims_mode[3] = view.mode;
        vkCmdPushConstants(draw_cmd, view_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        vkCmdDraw(draw_cmd, 4, 1, 0, 0);
        if (view.show_overlay) {
            vkCmdBindPipeline(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay_pipe);
            vkCmdBindDescriptorSets(draw_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, view_layout, 0, 1, &overlay_set, 0, nullptr);
            vkCmdDraw(draw_cmd, 6, 1, 0, 0);
        }
        vkCmdEndRenderPass(draw_cmd);
        if (view.capture_screenshot) {
            if (!screenshot_supported) {
                std::fprintf(stderr, "viewer: swapchain does not support screenshot readback\n");
            } else {
                VkImageMemoryBarrier2 to_copy{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = swap_images[image_index],
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                VkDependencyInfo to_copy_dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_copy};
                vkCmdPipelineBarrier2(draw_cmd, &to_copy_dependency);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {swap_extent.width, swap_extent.height, 1};
                vkCmdCopyImageToBuffer(draw_cmd, swap_images[image_index], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       screenshot_data.buf, 1, &copy);
                VkImageMemoryBarrier2 to_present{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = swap_images[image_index],
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                VkDependencyInfo present_dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_present};
                vkCmdPipelineBarrier2(draw_cmd, &present_dependency);
            }
        }
        VkMemoryBarrier2 reuse_barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo reuse_dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                          .memoryBarrierCount = 1,
                          .pMemoryBarriers = &reuse_barrier};
        vkCmdPipelineBarrier2(draw_cmd, &reuse_dependency);
        VK(vkEndCommandBuffer(draw_cmd));

        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .waitSemaphoreCount = 1, .pWaitSemaphores = &acquired,
                            .pWaitDstStageMask = &wait_stage,
                            .commandBufferCount = 1, .pCommandBuffers = &draw_cmd,
                            .signalSemaphoreCount = 1, .pSignalSemaphores = &presented[image_index]};
        VK(vkQueueSubmit(queue, 1, &submit, draw_fence));
        VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                                  .waitSemaphoreCount = 1, .pWaitSemaphores = &presented[image_index],
                                  .swapchainCount = 1, .pSwapchains = &swapchain,
                                  .pImageIndices = &image_index};
        result = vkQueuePresentKHR(queue, &present);
        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) recreate_swapchain();
        else check(result, "vkQueuePresentKHR");
        if (view.capture_screenshot && screenshot_supported) {
            VK(vkWaitForFences(device, 1, &draw_fence, VK_TRUE, UINT64_MAX));
            save_screenshot();
        }
    }
#endif

    void free_buffer(BufferData& b) noexcept {
        if (!device) return;
        vkDestroyBuffer(device, b.buf, nullptr);
        vkFreeMemory(device, b.mem, nullptr);
        b = {};
    }

    void free_kernel(KernelData& k) noexcept {
        if (!device) return;
        vkDestroyPipeline(device, k.pipe, nullptr);
        vkDestroyPipelineLayout(device, k.layout, nullptr);
        vkDestroyDescriptorSetLayout(device, k.set_layout, nullptr);
        k = {};
    }

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) &&
                (mem_props.memoryTypes[i].propertyFlags & props) == props)
                return i;
        throw Error("no suitable Vulkan memory type");
    }

    BufferData make_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                           VkMemoryPropertyFlags props) {
        BufferData b{.size = size};
        try {
            VkBufferCreateInfo bi{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                  .size = size,
                                  .usage = usage,
                                  .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
            VK(vkCreateBuffer(device, &bi, nullptr, &b.buf));
            VkMemoryRequirements mr;
            vkGetBufferMemoryRequirements(device, b.buf, &mr);
            VkMemoryAllocateInfo ai{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                    .allocationSize = mr.size,
                                    .memoryTypeIndex = find_memory_type(mr.memoryTypeBits, props)};
            VK(vkAllocateMemory(device, &ai, nullptr, &b.mem));
            VK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        } catch (...) {
            free_buffer(b);
            throw;
        }
        return b;
    }

    Buffer add_buffer(size_t bytes) {
        if (bytes == 0 || bytes > max_storage_range)
            throw Error("buffer size must be in [1, maxStorageBufferRange]");
        buffers.push_back(make_buffer(bytes,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        return Buffer{static_cast<uint32_t>(buffers.size() - 1)};
    }

    BufferData& get(Buffer h) {
        if (h.id >= buffers.size() || !buffers[h.id].buf)
            throw Error("invalid or destroyed gpu::Buffer");
        return buffers[h.id];
    }

    KernelData& get(Kernel h) {
        if (h.id >= kernels.size() || !kernels[h.id].pipe)
            throw Error("invalid or destroyed gpu::Kernel");
        return kernels[h.id];
    }

    void destroy_buffer(Buffer h) {
        BufferData& b = get(h);
        flush();
        free_buffer(b);
    }

    void begin() {
        if (recording) return;
        VkCommandBufferBeginInfo bi{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VK(vkBeginCommandBuffer(cmd, &bi));
        recording = true;
    }

    void flush() {
        if (!recording) return;
        recording = false;
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1,
                        .pCommandBuffers = &cmd};
        VK(vkQueueSubmit(queue, 1, &si, fence));
        VK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        VK(vkResetFences(device, 1, &fence));
        VK(vkResetCommandBuffer(cmd, 0));
        VK(vkResetDescriptorPool(device, desc_pool, 0));
    }

    void barrier(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                 VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
        VkMemoryBarrier2 mb{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                            .srcStageMask = src_stage,
                            .srcAccessMask = src_access,
                            .dstStageMask = dst_stage,
                            .dstAccessMask = dst_access};
        VkDependencyInfo di{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                            .memoryBarrierCount = 1,
                            .pMemoryBarriers = &mb};
        vkCmdPipelineBarrier2(cmd, &di);
    }

    static void check_range(const BufferData& b, size_t offset, size_t bytes) {
        if (offset > b.size || bytes > b.size - offset)
            throw Error("transfer range exceeds buffer size");
    }

    void upload(Buffer dst, const void* src, size_t bytes, size_t offset) {
        BufferData& b = get(dst);
        check_range(b, offset, bytes);
        for (size_t done = 0, n = 0; done < bytes; done += n) {
            n = std::min<size_t>(bytes - done, staging.size);
            std::memcpy(staging_ptr, static_cast<const char*>(src) + done, n);
            begin();
            VkBufferCopy region{0, offset + done, n};
            vkCmdCopyBuffer(cmd, staging.buf, b.buf, 1, &region);
            barrier(kXfer, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute | kXfer,
                    kStorageRW | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
            flush();
        }
    }

    void download(Buffer src, void* dst, size_t bytes, size_t offset) {
        BufferData& b = get(src);
        check_range(b, offset, bytes);
        for (size_t done = 0, n = 0; done < bytes; done += n) {
            n = std::min<size_t>(bytes - done, staging.size);
            begin();
            VkBufferCopy region{offset + done, 0, n};
            vkCmdCopyBuffer(cmd, b.buf, staging.buf, 1, &region);
            barrier(kXfer, VK_ACCESS_2_TRANSFER_WRITE_BIT, kHost, VK_ACCESS_2_HOST_READ_BIT);
            flush();
            std::memcpy(static_cast<char*>(dst) + done, staging_ptr, n);
        }
    }

    VkDescriptorSetLayout make_set_layout(uint32_t nbuf) {
        std::array<VkDescriptorSetLayoutBinding, kMaxBuffersPerKernel> bind{};
        for (uint32_t i = 0; i < nbuf; ++i)
            bind[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .bindingCount = nbuf,
                                           .pBindings = bind.data()};
        VkDescriptorSetLayout out;
        VK(vkCreateDescriptorSetLayout(device, &ci, nullptr, &out));
        return out;
    }

    VkPipelineLayout make_pipeline_layout(const VkDescriptorSetLayout& set_layout, uint32_t push) {
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo ci{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                      .setLayoutCount = 1,
                                      .pSetLayouts = &set_layout,
                                      .pushConstantRangeCount = push ? 1u : 0u,
                                      .pPushConstantRanges = &pr};
        VkPipelineLayout out;
        VK(vkCreatePipelineLayout(device, &ci, nullptr, &out));
        return out;
    }

    VkPipeline make_pipeline(VkPipelineLayout layout, const std::vector<uint32_t>& code) {
        VkShaderModuleCreateInfo sm{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = code.size() * sizeof(uint32_t),
                                    .pCode = code.data()};
        VkShaderModule mod;
        VK(vkCreateShaderModule(device, &sm, nullptr, &mod));
        VkComputePipelineCreateInfo pi{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                      .module = mod,
                      .pName = "main"},
            .layout = layout};
        VkPipeline out = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &out);
        vkDestroyShaderModule(device, mod, nullptr);
        check(r, "vkCreateComputePipelines");
        return out;
    }

    Kernel add_kernel(const std::string& path, uint32_t nbuf, uint32_t push) {
        if (nbuf == 0 || nbuf > kMaxBuffersPerKernel)
            throw Error("kernel buffer_count must be in [1, 16]");
        if (push > kMaxPushBytes || push % 4 != 0)
            throw Error("push_bytes must be a multiple of 4 and <= 128");
        KernelData k{.nbuf = nbuf, .push = push};
        try {
            k.set_layout = make_set_layout(nbuf);
            k.layout = make_pipeline_layout(k.set_layout, push);
            k.pipe = make_pipeline(k.layout, read_spirv(path));
        } catch (...) {
            free_kernel(k);
            throw;
        }
        kernels.push_back(k);
        return Kernel{static_cast<uint32_t>(kernels.size() - 1)};
    }

    void destroy_kernel(Kernel h) {
        KernelData& k = get(h);
        flush();
        free_kernel(k);
    }

    VkDescriptorSet alloc_set(const VkDescriptorSetLayout& layout) {
        VkDescriptorSetAllocateInfo ai{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = desc_pool,
                                       .descriptorSetCount = 1,
                                       .pSetLayouts = &layout};
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkResult r = vkAllocateDescriptorSets(device, &ai, &set);
        if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL) {
            flush();
            r = vkAllocateDescriptorSets(device, &ai, &set);
        }
        check(r, "vkAllocateDescriptorSets");
        return set;
    }

    void write_descriptors(VkDescriptorSet set, std::span<const Buffer> bufs) {
        for (uint32_t i = 0; i < bufs.size(); ++i) {
            dinfo[i] = {get(bufs[i]).buf, 0, VK_WHOLE_SIZE};
            dwrite[i] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         .dstSet = set,
                         .dstBinding = i,
                         .descriptorCount = 1,
                         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         .pBufferInfo = &dinfo[i]};
        }
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(bufs.size()), dwrite.data(), 0, nullptr);
    }

    void dispatch(Kernel h, std::span<const Buffer> bufs, Groups g, const void* push) {
        KernelData& k = get(h);
        if (bufs.size() != k.nbuf) throw Error("dispatch: buffer count does not match kernel");
        if ((push != nullptr) != (k.push != 0))
            throw Error("dispatch: push data must be given iff the kernel has push constants");
        if (!g.x || !g.y || !g.z || g.x > max_groups[0] || g.y > max_groups[1] || g.z > max_groups[2])
            throw Error("dispatch: group counts are zero or exceed device limits");

        const VkDescriptorSet set = alloc_set(k.set_layout);
        write_descriptors(set, bufs);
        begin();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, 1, &set, 0, nullptr);
        if (push) vkCmdPushConstants(cmd, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push, push);
        vkCmdDispatch(cmd, g.x, g.y, g.z);

        VkPipelineStageFlags2 dst_stage = kCompute | kXfer;
        VkAccessFlags2 dst_access = kStorageRW | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        if (surface) {
            dst_stage |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
            dst_access |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        }
        barrier(kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, dst_stage, dst_access);
    }
};

Context::Context(const Options& options) : impl_(std::make_unique<Impl>()) {
    impl_->init(options);
}
Context::~Context() = default;
Context::Context(Context&&) noexcept = default;
Context& Context::operator=(Context&&) noexcept = default;

Buffer Context::create_buffer(size_t bytes) { return impl_->add_buffer(bytes); }
void Context::destroy_buffer(Buffer b) { impl_->destroy_buffer(b); }
void Context::upload(Buffer dst, const void* src, size_t bytes, size_t off) {
    impl_->upload(dst, src, bytes, off);
}
void Context::download(Buffer src, void* dst, size_t bytes, size_t off) {
    impl_->download(src, dst, bytes, off);
}
Kernel Context::create_kernel(const std::string& path, uint32_t nbuf, uint32_t push) {
    return impl_->add_kernel(path, nbuf, push);
}
void Context::destroy_kernel(Kernel k) { impl_->destroy_kernel(k); }
void Context::dispatch(Kernel k, std::span<const Buffer> bufs, Groups g, const void* push) {
    impl_->dispatch(k, bufs, g, push);
}
void Context::sync() { impl_->flush(); }
const char* Context::device_name() const { return impl_->name; }
bool Context::supports_fp64() const { return impl_->fp64; }
void Context::draw(Buffer snapshot, Buffer streamlines, const ViewState& view, bool wait_compute) {
#ifdef NS_VIEWER
    impl_->draw(snapshot, streamlines, view, wait_compute);
#else
    (void)snapshot;
    (void)streamlines;
    (void)view;
    (void)wait_compute;
    throw Error("viewer draw requested; rebuild with NS_VIEWER");
#endif
}

}
