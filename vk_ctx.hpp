#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#define VK_CHECK(call)                                                                        \
    do {                                                                                      \
        VkResult _r = (call);                                                                 \
        if (_r != VK_SUCCESS) {                                                               \
            std::fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n", int(_r), __FILE__,        \
                         __LINE__, #call);                                                    \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

struct VkBuf {
    VkBuffer buf      = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped      = nullptr;
};

struct VkCtx {
    VkInstance instance        = VK_NULL_HANDLE;
    VkPhysicalDevice phys      = VK_NULL_HANDLE;
    VkDevice device            = VK_NULL_HANDLE;
    uint32_t compute_family    = UINT32_MAX;
    uint32_t transfer_family   = UINT32_MAX;
    uint32_t compute_q_idx     = 0;
    uint32_t transfer_q_idx    = 0;
    VkQueue compute_queue      = VK_NULL_HANDLE;
    VkQueue transfer_queue     = VK_NULL_HANDLE;
    VkCommandPool compute_pool = VK_NULL_HANDLE;
    VkCommandPool transfer_pool = VK_NULL_HANDLE;
    VkQueryPool ts_pool        = VK_NULL_HANDLE;
    float timestamp_period_ns  = 1.0f;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceSubgroupSizeControlProperties subgroup_props{};
    uint64_t total_vram_mib    = 0;
    uint64_t free_vram_mib     = 0;
    bool     has_mem_budget    = false;

    void query_vram_mib() {
        total_vram_mib = 0;
        free_vram_mib  = 0;
        if (has_mem_budget) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
            mp2.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
            mem_props = mp2.memoryProperties;
            for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
                if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    uint64_t h_tot = mem_props.memoryHeaps[i].size / (1024ull * 1024ull);
                    uint64_t h_bud = budget.heapBudget[i] / (1024ull * 1024ull);
                    uint64_t h_use = budget.heapUsage[i] / (1024ull * 1024ull);
                    uint64_t h_fre = (h_bud > h_use) ? (h_bud - h_use) : 0;
                    if (h_tot > total_vram_mib) {
                        total_vram_mib = h_tot;
                        free_vram_mib  = h_fre;
                    }
                }
            }
        } else {
            vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
            for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
                if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    uint64_t h_tot = mem_props.memoryHeaps[i].size / (1024ull * 1024ull);
                    if (h_tot > total_vram_mib) {
                        total_vram_mib = h_tot;
                        free_vram_mib  = h_tot;
                    }
                }
            }
        }
    }

    uint32_t auto_vram_budget_mib(bool small_arena = false) const {
        if (total_vram_mib <= 9200ull) {
            // 8 GiB class GPUs (e.g., RX 6600M / RTX 3060 Ti / 4060): keep safe headroom for desktop + sd.cpp
            return small_arena ? 5600u : 5200u;
        }
        // 12 GiB / 16 GiB / 24 GiB+ GPUs: scale automatically to pin as much of the 11 GiB model in VRAM as fits!
        uint64_t from_total = (total_vram_mib > 2560ull) ? (total_vram_mib - 2560ull) : 5200ull;
        uint64_t from_free  = (free_vram_mib > 2048ull) ? (free_vram_mib - 2048ull) : from_total;
        uint64_t chosen     = std::min(from_total, std::max<uint64_t>(from_free, 5600ull));
        return uint32_t(std::max<uint64_t>(5200ull, chosen));
    }

    bool try_init(uint32_t max_timestamps = 64) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "vela";
        app.apiVersion       = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
            std::fprintf(stderr, "[vela] Failed to create Vulkan 1.3 instance; falling back to sd.cpp\n");
            return false;
        }

        uint32_t dev_count = 0;
        if (vkEnumeratePhysicalDevices(instance, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0) {
            std::fprintf(stderr, "[vela] No Vulkan devices found; falling back to sd.cpp\n");
            destroy();
            return false;
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

        auto check_dev = [](VkPhysicalDevice cand, VkPhysicalDeviceProperties& out_props,
                            VkPhysicalDeviceSubgroupSizeControlProperties& out_sg,
                            bool& out_mem_budget) -> bool {
            out_sg = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &out_sg;
            vkGetPhysicalDeviceProperties2(cand, &p2);
            out_props = p2.properties;
            if (out_props.apiVersion < VK_API_VERSION_1_3) return false;

            VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f12.pNext = &f13;
            f11.pNext = &f12;
            f2.pNext  = &f11;
            vkGetPhysicalDeviceFeatures2(cand, &f2);

            if (!f11.storageBuffer16BitAccess || !f12.shaderInt8 || !f12.shaderFloat16 ||
                !f12.storageBuffer8BitAccess || !f13.shaderIntegerDotProduct ||
                !f13.subgroupSizeControl || !f13.computeFullSubgroups) {
                return false;
            }
            if (out_sg.minSubgroupSize > 32u || out_sg.maxSubgroupSize < 32u) {
                return false;
            }
            uint32_t ext_cnt = 0;
            vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_cnt, nullptr);
            std::vector<VkExtensionProperties> exts(ext_cnt);
            vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_cnt, exts.data());
            out_mem_budget = false;
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
                    out_mem_budget = true;
                    break;
                }
            }
            return true;
        };

        phys = VK_NULL_HANDLE;
        int best_score = -1;
        for (VkPhysicalDevice cand : devs) {
            VkPhysicalDeviceProperties cp{};
            VkPhysicalDeviceSubgroupSizeControlProperties csg{};
            bool cmb = false;
            if (!check_dev(cand, cp, csg, cmb)) continue;
            int score = (cp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100
                      : (cp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 50 : 10;
            if (score > best_score) {
                best_score     = score;
                phys           = cand;
                props          = cp;
                subgroup_props = csg;
                has_mem_budget = cmb;
            }
        }
        if (phys == VK_NULL_HANDLE) {
            VkPhysicalDeviceProperties p0{};
            vkGetPhysicalDeviceProperties(devs[0], &p0);
            std::fprintf(stderr,
                         "[vela] GPU '%s' does not support required Vulkan 1.3 features "
                         "(int8 dot4, fp16, 16-bit storage, wave32); falling back to sd.cpp\n",
                         p0.deviceName);
            destroy();
            return false;
        }
        timestamp_period_ns = props.limits.timestampPeriod;
        query_vram_mib();

        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());

        // Prefer dedicated compute family (has 4 queues on RDNA2/3: compute + async transfer)
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
                !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                compute_family = i;
                break;
            }
        }
        if (compute_family == UINT32_MAX) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    compute_family = i;
                    break;
                }
            }
        }
        if (compute_family == UINT32_MAX) {
            std::fprintf(stderr, "[vela] No Vulkan compute queue family found; falling back to sd.cpp\n");
            destroy();
            return false;
        }
        transfer_family = compute_family;
        compute_q_idx   = 0;
        transfer_q_idx  = (qfs[compute_family].queueCount >= 2) ? 1 : 0;

        float priorities[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = compute_family;
        qci.queueCount       = (qfs[compute_family].queueCount >= 2) ? 2 : 1;
        qci.pQueuePriorities = priorities;

        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.shaderIntegerDotProduct = VK_TRUE;
        f13.subgroupSizeControl     = VK_TRUE;
        f13.computeFullSubgroups    = VK_TRUE;
        f13.maintenance4            = VK_TRUE;

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.pNext                  = &f13;
        f12.shaderInt8             = VK_TRUE;
        f12.shaderFloat16          = VK_TRUE;
        f12.storageBuffer8BitAccess = VK_TRUE;
        f12.timelineSemaphore      = VK_TRUE;
        f12.bufferDeviceAddress    = VK_TRUE;

        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.pNext                   = &f12;
        f11.storageBuffer16BitAccess = VK_TRUE;

        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f11;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext                = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos    = &qci;
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            std::fprintf(stderr, "[vela] Failed to create Vulkan logical device; falling back to sd.cpp\n");
            destroy();
            return false;
        }

        vkGetDeviceQueue(device, compute_family, compute_q_idx, &compute_queue);
        vkGetDeviceQueue(device, transfer_family, transfer_q_idx, &transfer_queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = compute_family;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &compute_pool));

        cpci.queueFamilyIndex = transfer_family;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &transfer_pool));

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = max_timestamps;
        VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &ts_pool));
        return true;
    }

    void init(uint32_t max_timestamps = 64) {
        if (!try_init(max_timestamps)) {
            std::exit(1);
        }
    }

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req,
                           VkMemoryPropertyFlags forbid = 0) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (!(type_bits & (1u << i))) continue;
            auto flags = mem_props.memoryTypes[i].propertyFlags;
            if ((flags & req) == req && (flags & forbid) == 0) return i;
        }
        // fallback without forbid
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (!(type_bits & (1u << i))) continue;
            if ((mem_props.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        std::fprintf(stderr, "Failed to find memory type (req=0x%x)\n", req);
        std::exit(1);
    }

    VkBuf create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                        VkMemoryPropertyFlags mem_flags,
                        VkMemoryPropertyFlags forbid_flags = 0,
                        bool map_mem = false) {
        VkBuf b{};
        b.size = size;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size        = size;
        bci.usage       = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &b.buf));

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buf, &mr);

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = find_mem_type(mr.memoryTypeBits, mem_flags, forbid_flags);
        VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        if (map_mem) {
            VK_CHECK(vkMapMemory(device, b.mem, 0, size, 0, &b.mapped));
        }
        return b;
    }

    VkBuf create_vram_buffer(VkDeviceSize size) {
        return create_buffer(size,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
    }

    VkBuf create_host_buffer(VkDeviceSize size, bool cached = false) {
        VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                      (cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0);
        return create_buffer(size,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             flags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }

    void destroy_buffer(VkBuf& b) {
        if (b.mapped) {
            vkUnmapMemory(device, b.mem);
            b.mapped = nullptr;
        }
        if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
        if (b.mem) vkFreeMemory(device, b.mem, nullptr);
        b = {};
    }

    void upload(const void* src, const VkBuf& dst, VkDeviceSize bytes) {
        VkBuf stg = create_host_buffer(bytes);
        std::memcpy(stg.mapped, src, bytes);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &region);
        end_and_wait(cmd);
        destroy_buffer(stg);
    }

    void download(const VkBuf& src, void* dst, VkDeviceSize bytes) {
        VkBuf stg = create_host_buffer(bytes, true);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &region);
        end_and_wait(cmd);
        std::memcpy(dst, stg.mapped, bytes);
        destroy_buffer(stg);
    }

    VkCommandBuffer begin_cmd(VkCommandPool pool = VK_NULL_HANDLE) {
        if (pool == VK_NULL_HANDLE) pool = compute_pool;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool        = pool;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd   = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        return cmd;
    }

    void end_and_wait(VkCommandBuffer cmd, VkQueue q = VK_NULL_HANDLE,
                      VkCommandPool pool = VK_NULL_HANDLE) {
        if (q == VK_NULL_HANDLE) q = compute_queue;
        if (pool == VK_NULL_HANDLE) pool = compute_pool;
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));
        VK_CHECK(vkQueueSubmit(q, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        vkDestroyFence(device, fence, nullptr);
        vkFreeCommandBuffers(device, pool, 1, &cmd);
    }

    VkShaderModule load_spv_memory(const uint32_t* words, size_t byte_size) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = byte_size;
        ci.pCode    = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &mod));
        return mod;
    }

    VkShaderModule load_spv(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::fprintf(stderr, "Failed to open SPIR-V: %s\n", path.c_str());
            std::exit(1);
        }
        size_t sz = size_t(f.tellg());
        std::vector<uint32_t> code(sz / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(code.data()), sz);
        return load_spv_memory(code.data(), sz);
    }

    struct ComputePipeline {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout   = VK_NULL_HANDLE;
        VkPipeline pipe           = VK_NULL_HANDLE;
        VkDescriptorPool dpool    = VK_NULL_HANDLE;
        VkDescriptorSet dset      = VK_NULL_HANDLE;
        VkShaderModule mod        = VK_NULL_HANDLE;
    };

    ComputePipeline create_pipeline(const std::string& spv_path, uint32_t num_buffers,
                                    uint32_t push_const_bytes, uint32_t req_subgroup_size = 0) {
        ComputePipeline p{};
        p.mod = load_spv(spv_path);

        std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
        for (uint32_t i = 0; i < num_buffers; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = num_buffers;
        dslci.pBindings    = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_const_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &p.dsl;
        plci.pushConstantRangeCount = push_const_bytes > 0 ? 1 : 0;
        plci.pPushConstantRanges    = push_const_bytes > 0 ? &pcr : nullptr;
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &p.layout));

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        sgci.requiredSubgroupSize = req_subgroup_size;

        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = p.mod;
        stage.pName  = "main";
        if (req_subgroup_size > 0) {
            stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            stage.pNext = &sgci;
        }

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage  = stage;
        cpci.layout = p.layout;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, num_buffers};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets       = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &dps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &p.dpool));

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool     = p.dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts        = &p.dsl;
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &p.dset));
        return p;
    }

    void bind_buffers(const ComputePipeline& p, const std::vector<VkBuf>& bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i]  = {bufs[i].buf, 0, bufs[i].size};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.dset, uint32_t(i),
                         0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        }
        vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    }

    void destroy_pipeline(ComputePipeline& p) {
        if (p.pipe) vkDestroyPipeline(device, p.pipe, nullptr);
        if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
        if (p.dpool) vkDestroyDescriptorPool(device, p.dpool, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(device, p.dsl, nullptr);
        if (p.mod) vkDestroyShaderModule(device, p.mod, nullptr);
        p = {};
    }

    void destroy() {
        if (ts_pool) { vkDestroyQueryPool(device, ts_pool, nullptr); ts_pool = VK_NULL_HANDLE; }
        if (transfer_pool) { vkDestroyCommandPool(device, transfer_pool, nullptr); transfer_pool = VK_NULL_HANDLE; }
        if (compute_pool) { vkDestroyCommandPool(device, compute_pool, nullptr); compute_pool = VK_NULL_HANDLE; }
        if (device) { vkDestroyDevice(device, nullptr); device = VK_NULL_HANDLE; }
        if (instance) { vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE; }
    }
};
