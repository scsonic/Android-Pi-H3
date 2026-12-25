#include "pih3/dtypes.h"
#include "pih3/tgpu_format.h"
#include "tgpu_w4a8_m4n2_spv.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    std::fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return i;
    }
    return 0;
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    bool create(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz,
                VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        size = sz;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, props);
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        return vkBindBufferMemory(dev, buf, mem, 0) == VK_SUCCESS;
    }
    void upload(VkDevice dev, const void* src, VkDeviceSize sz) {
        void* p = nullptr;
        vkMapMemory(dev, mem, 0, sz, 0, &p);
        std::memcpy(p, src, sz);
        vkUnmapMemory(dev, mem);
    }
    void download(VkDevice dev, void* dst, VkDeviceSize sz) {
        void* p = nullptr;
        vkMapMemory(dev, mem, 0, sz, 0, &p);
        std::memcpy(dst, p, sz);
        vkUnmapMemory(dev, mem);
    }
    void destroy(VkDevice dev) {
        if (buf) vkDestroyBuffer(dev, buf, nullptr);
        if (mem) vkFreeMemory(dev, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
    }
};

struct PC { int M, N, K; };

double cosine_sim(const float* a, const float* b, std::size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Usage: bench_vk_w4a8 <file.tgpu> [M=1300]\n");
        return 1;
    }
    const std::string tgpu_path = argv[1];
    const int M = (argc >= 3) ? std::atoi(argv[2]) : 1300;

    pih3::TgpuFile tgpu(tgpu_path);
    if (!tgpu.valid()) {
        std::fprintf(stderr, "Failed to open .tgpu: %s\n", tgpu_path.c_str());
        return 1;
    }

    // 1. Vulkan 1.3 Instance & Physical Device
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "bench_vk_w4a8";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t n_dev = 0;
    vkEnumeratePhysicalDevices(inst, &n_dev, nullptr);
    if (n_dev == 0) { std::fprintf(stderr, "No Vulkan devices\n"); return 1; }
    std::vector<VkPhysicalDevice> devs(n_dev);
    vkEnumeratePhysicalDevices(inst, &n_dev, devs.data());
    VkPhysicalDevice pd = devs[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    // Query Vulkan 1.3 integer dot product & FP16 features
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(pd, &f2);

    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data());
    bool has_coop = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix") == 0) has_coop = true;
    }

    std::printf("=== Vulkan W4A8 (dp4a / OpSDotAccSat) Benchmark on .tgpu v2 ===\n");
    std::printf("Device: %s (Vulkan %u.%u.%u)\n", props.deviceName,
                VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
    std::printf("Features: shaderIntegerDotProduct=%d | shaderFloat16=%d | storageBuffer16Bit=%d | VK_KHR_cooperative_matrix=%d\n",
                (int)f13.shaderIntegerDotProduct, (int)f12.shaderFloat16, (int)f11.storageBuffer16BitAccess, (int)has_coop);

    if (!f13.shaderIntegerDotProduct) {
        std::fprintf(stderr, "shaderIntegerDotProduct NOT supported on this device!\n");
        return 2;
    }

    // Find compute queue family
    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    en13.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    en12.shaderFloat16 = VK_TRUE;
    en12.pNext = &en13;
    VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    en11.storageBuffer16BitAccess = VK_TRUE;
    en11.pNext = &en12;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &en11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    // 2. Shader Module + Compute Pipeline
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = _Users_scsonic_Documents_Android_Pi_H3_native_engine_apps_tgpu_w4a8_m4n2_spv_len;
    smci.pCode = reinterpret_cast<const uint32_t*>(_Users_scsonic_Documents_Android_Pi_H3_native_engine_apps_tgpu_w4a8_m4n2_spv);
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

    VkDescriptorSetLayoutBinding bindings[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 5;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdpci.queueFamilyIndex = qf;
    cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdp));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    // 3. Benchmark all 4 Block 0 GEMMs from .tgpu v2 (exact same 1,001.9 GFLOPs workload as OpenCL W4A16!)
    const auto& hdr = tgpu.header();
    const uint8_t* blob = tgpu.layer_blob(0);
    struct Job { const char* name; pih3::TgpuLinearDesc desc; };
    Job jobs[4] = {
        {"qkv_proj", hdr.qkv},
        {"out_proj", hdr.out_proj},
        {"mlp.fc1",  hdr.fc1},
        {"mlp.fc2",  hdr.fc2},
    };

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double total_ms = 0.0, total_gflops_work = 0.0;

    // On Adreno UMA, DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT gives cached GPU-local access with direct map!
    const VkMemoryPropertyFlags kUmaProps = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

    for (const auto& j : jobs) {
        const int N = (int)j.desc.N;
        const int K = (int)j.desc.K;
        const int G = K / 256;

        // Quantize synthetic activations X[M, K] -> packed uvec2[M, K/8] (even/odd int8) + XStat[M, G] (scale, 8*sum)
        std::vector<float> x_f32((size_t)M * K);
        for (float& v : x_f32) v = nd(rng);

        std::vector<uint32_t> x_packed((size_t)M * (K / 4), 0); // pairs of (even_u32, odd_u32) = uvec2[M, K/8]
        std::vector<float> x_stat((size_t)M * G * 2, 0.0f);

        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < G; ++g) {
                const float* xr = x_f32.data() + (size_t)m * K + g * 256;
                float amax = 0.0f;
                for (int k = 0; k < 256; ++k) amax = std::max(amax, std::fabs(xr[k]));
                float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
                float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                int sum_i8 = 0;
                for (int k = 0; k < 256; k += 8) {
                    uint32_t we = 0, wo = 0;
                    for (int i = 0; i < 4; ++i) {
                        int ve = std::max(-127, std::min(127, (int)std::lrintf(xr[k + 2 * i] * inv)));
                        int vo = std::max(-127, std::min(127, (int)std::lrintf(xr[k + 2 * i + 1] * inv)));
                        sum_i8 += ve + vo;
                        we |= (uint32_t)(uint8_t)(int8_t)ve << (8 * i);
                        wo |= (uint32_t)(uint8_t)(int8_t)vo << (8 * i);
                    }
                    size_t dst = ((size_t)m * (K / 8) + (g * 32 + k / 8)) * 2;
                    x_packed[dst + 0] = we;
                    x_packed[dst + 1] = wo;
                }
                x_stat[((size_t)m * G + g) * 2 + 0] = sc;
                x_stat[((size_t)m * G + g) * 2 + 1] = 8.0f * (float)sum_i8;
            }
        }

        VkBuf bx, bxs, bq, bws, by;
        bx.create(dev, mp, x_packed.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kUmaProps);
        bxs.create(dev, mp, x_stat.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kUmaProps);
        bq.create(dev, mp, j.desc.q_packed_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kUmaProps);
        bws.create(dev, mp, j.desc.w_scale_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kUmaProps);
        by.create(dev, mp, (size_t)M * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kUmaProps);

        bx.upload(dev, x_packed.data(), x_packed.size() * 4);
        bxs.upload(dev, x_stat.data(), x_stat.size() * 4);
        bq.upload(dev, blob + j.desc.q_packed_off, j.desc.q_packed_bytes);
        bws.upload(dev, blob + j.desc.w_scale_off, j.desc.w_scale_bytes);

        VkDescriptorBufferInfo dbis[5] = {
            {bx.buf, 0, bx.size}, {bxs.buf, 0, bxs.size}, {bq.buf, 0, bq.size},
            {bws.buf, 0, bws.size}, {by.buf, 0, by.size}
        };
        VkWriteDescriptorSet wds[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet = ds;
            wds[i].dstBinding = i;
            wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(dev, 5, wds, 0, nullptr);

        auto dispatch_once = [&]() {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            PC pc{M, N, K};
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
            vkCmdDispatch(cmd, (uint32_t)((N + 127) / 128), (uint32_t)((M + 3) / 4), 1);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
        };

        // 1 warmup + 3 timed runs
        dispatch_once();
        double best_ms = 1e9;
        for (int it = 0; it < 3; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            dispatch_once();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            best_ms = std::min(best_ms, ms);
        }

        // Verify accuracy against exact FP32 CPU reference on first 4 rows x 256 cols
        std::vector<float> y_gpu((size_t)M * N);
        by.download(dev, y_gpu.data(), (size_t)4 * N * 4);
        std::vector<float> y_ref(4 * 256, 0.0f), y_sub(4 * 256, 0.0f);
        const uint8_t* qp = blob + j.desc.q_packed_off;
        const pih3::fp16_t* ws = reinterpret_cast<const pih3::fp16_t*>(blob + j.desc.w_scale_off);
        for (int m = 0; m < 4; ++m) {
            for (int n = 0; n < 256; ++n) {
                float acc = 0.0f;
                for (int g = 0; g < G; ++g) {
                    float s = pih3::fp16_to_f32(ws[(size_t)g * N + n]);
                    float gsum = 0.0f;
                    for (int sub = 0; sub < 8; ++sub) {
                        int kb = g * 8 + sub;
                        const uint8_t* b16 = qp + ((size_t)kb * N + n) * 16;
                        for (int b = 0; b < 16; ++b) {
                            int q0 = (int)(b16[b] & 0xF) - 8;
                            int q1 = (int)(b16[b] >> 4) - 8;
                            int k0 = kb * 32 + b * 2;
                            gsum += x_f32[(size_t)m * K + k0] * q0 + x_f32[(size_t)m * K + k0 + 1] * q1;
                        }
                    }
                    acc += s * gsum;
                }
                y_ref[m * 256 + n] = acc;
                y_sub[m * 256 + n] = y_gpu[(size_t)m * N + n];
            }
        }
        double cos = cosine_sim(y_ref.data(), y_sub.data(), y_ref.size());
        double gflop = (2.0 * M * N * K) / 1e9;
        double gflops = gflop / (best_ms / 1e3);
        total_ms += best_ms;
        total_gflops_work += gflop;
        std::printf("  %-10s [M=%d, N=%5d, K=%5d]: %7.2f ms | %6.1f GFLOPS | cos=%.5f\n",
                    j.name, M, N, K, best_ms, gflops, cos);

        bx.destroy(dev); bxs.destroy(dev); bq.destroy(dev); bws.destroy(dev); by.destroy(dev);
    }

    std::printf("------------------------------------------------------------------------\n");
    std::printf("  TOTAL Block 0 (%.1f GFLOPs): %.2f ms | %.1f GFLOPS (Vulkan W4A8 dp4a)\n",
                total_gflops_work, total_ms, total_gflops_work / (total_ms / 1e3));
    std::printf("  Compare OpenCL W4A16 (M4N2): 2282.9 ms | 438.9 GFLOPS\n");

    vkDestroyCommandPool(dev, cmdp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
