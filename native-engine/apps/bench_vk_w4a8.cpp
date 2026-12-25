#include "pih3/dtypes.h"
#include "pih3/tgpu_format.h"
#include "pih3/thread_pool.h"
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
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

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

// 4-row tiled ARM64 SDOT W4A8 directly on .tgpu Q[K/32, N] offset-binary (+8) layout!
// Shares the EXACT same INT8 x_packed & x_stat buffers as Vulkan W4A8 dp4a!
void cpu_sdot_tgpu_w4a8(const uint32_t* x_packed, const float* x_stat,
                        int m_start, int m_end, int N, int K,
                        const uint8_t* qp, const pih3::fp16_t* ws, float* y_out) {
    const int G = K / 256;
    const int k8_stride = K / 8;
    const int n_rows = m_end - m_start;
    if (n_rows <= 0) return;

    // Pre-deinterleave x_packed[m_start..m_end] into contiguous [m_loc, K/32, 16] even & odd int8 for zero-overhead SDOT
    const int kb_total = K / 32;
    std::vector<int8_t> xe_buf((size_t)n_rows * K / 2);
    std::vector<int8_t> xo_buf((size_t)n_rows * K / 2);
    pih3::ThreadPool::global().parallel_for(n_rows, [&](int, int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint32_t* xp = x_packed + (size_t)(m_start + r) * k8_stride * 2;
            uint32_t* de = reinterpret_cast<uint32_t*>(xe_buf.data() + (size_t)r * (K / 2));
            uint32_t* do_ = reinterpret_cast<uint32_t*>(xo_buf.data() + (size_t)r * (K / 2));
            for (int i = 0; i < k8_stride; ++i) {
                de[i] = xp[2 * i + 0];
                do_[i] = xp[2 * i + 1];
            }
        }
    });

    pih3::ThreadPool::global().parallel_for(N, [&](int, int n0, int n1) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#endif
        for (int r = 0; r < n_rows; r += 4) {
            const int rb = std::min(4, n_rows - r);
            const int8_t* xe0 = xe_buf.data() + (size_t)(r + 0) * (K / 2);
            const int8_t* xo0 = xo_buf.data() + (size_t)(r + 0) * (K / 2);
            const int8_t* xe1 = (rb > 1) ? xe0 + (K / 2) : xe0;
            const int8_t* xo1 = (rb > 1) ? xo0 + (K / 2) : xo0;
            const int8_t* xe2 = (rb > 2) ? xe1 + (K / 2) : xe0;
            const int8_t* xo2 = (rb > 2) ? xo1 + (K / 2) : xo0;
            const int8_t* xe3 = (rb > 3) ? xe2 + (K / 2) : xe0;
            const int8_t* xo3 = (rb > 3) ? xo2 + (K / 2) : xo0;

            for (int n = n0; n < n1; ++n) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int g = 0; g < G; ++g) {
                    const float wsc = pih3::fp16_to_f32(ws[(size_t)g * N + n]);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
                    const int kb0 = g * 8;
                    for (int sub = 0; sub < 8; ++sub) {
                        const int kb = kb0 + sub;
                        uint8x16_t pk = vld1q_u8(qp + ((size_t)kb * N + n) * 16);
                        int8x16_t we = vreinterpretq_s8_u8(vandq_u8(pk, mask_lo));
                        int8x16_t wo = vreinterpretq_s8_u8(vshrq_n_u8(pk, 4));
                        const size_t xoff = (size_t)kb * 16;
                        s0 = vdotq_s32(s0, vld1q_s8(xe0 + xoff), we); s0 = vdotq_s32(s0, vld1q_s8(xo0 + xoff), wo);
                        s1 = vdotq_s32(s1, vld1q_s8(xe1 + xoff), we); s1 = vdotq_s32(s1, vld1q_s8(xo1 + xoff), wo);
                        s2 = vdotq_s32(s2, vld1q_s8(xe2 + xoff), we); s2 = vdotq_s32(s2, vld1q_s8(xo2 + xoff), wo);
                        s3 = vdotq_s32(s3, vld1q_s8(xe3 + xoff), we); s3 = vdotq_s32(s3, vld1q_s8(xo3 + xoff), wo);
                    }
                    const float* st0 = x_stat + ((size_t)(m_start + r + 0) * G + g) * 2;
                    a0 += ((float)vaddvq_s32(s0) - st0[1]) * st0[0] * wsc;
                    if (rb > 1) { const float* st1 = x_stat + ((size_t)(m_start + r + 1) * G + g) * 2; a1 += ((float)vaddvq_s32(s1) - st1[1]) * st1[0] * wsc; }
                    if (rb > 2) { const float* st2 = x_stat + ((size_t)(m_start + r + 2) * G + g) * 2; a2 += ((float)vaddvq_s32(s2) - st2[1]) * st2[0] * wsc; }
                    if (rb > 3) { const float* st3 = x_stat + ((size_t)(m_start + r + 3) * G + g) * 2; a3 += ((float)vaddvq_s32(s3) - st3[1]) * st3[0] * wsc; }
#else
                    (void)wsc; (void)kb_total;
#endif
                }
                y_out[(size_t)(m_start + r + 0) * N + n] = a0;
                if (rb > 1) y_out[(size_t)(m_start + r + 1) * N + n] = a1;
                if (rb > 2) y_out[(size_t)(m_start + r + 2) * N + n] = a2;
                if (rb > 3) y_out[(size_t)(m_start + r + 3) * N + n] = a3;
            }
        }
    });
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

        auto dispatch_rows = [&](int m_rows) {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            PC pc{m_rows, N, K};
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
            vkCmdDispatch(cmd, (uint32_t)((N + 127) / 128), (uint32_t)((m_rows + 3) / 4), 1);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
        };

        // 1. Pure Vulkan W4A8 (100% GPU)
        dispatch_rows(M);
        double best_gpu_ms = 1e9;
        for (int it = 0; it < 2; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            dispatch_rows(M);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            best_gpu_ms = std::min(best_gpu_ms, ms);
        }

        // 2. Hybrid 74% Vulkan W4A8 (dp4a) + 26% CPU ARM64 SDOT W4A8 concurrently!
        const int m_gpu = ((M * 74) / 100) & ~3;
        std::vector<float> y_hyb((size_t)M * N, 0.0f);
        const uint8_t* qp_ptr = blob + j.desc.q_packed_off;
        const pih3::fp16_t* ws_ptr = reinterpret_cast<const pih3::fp16_t*>(blob + j.desc.w_scale_off);
        double best_hyb_ms = 1e9, gpu_part_ms = 0, cpu_part_ms = 0;
        for (int it = 0; it < 2; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            double gm = 0, cm = 0;
            std::thread cpu_thr([&] {
                auto tc0 = std::chrono::steady_clock::now();
                cpu_sdot_tgpu_w4a8(x_packed.data(), x_stat.data(), m_gpu, M, N, K, qp_ptr, ws_ptr, y_hyb.data());
                cm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            });
            auto tg0 = std::chrono::steady_clock::now();
            dispatch_rows(m_gpu);
            gm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            cpu_thr.join();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best_hyb_ms) { best_hyb_ms = ms; gpu_part_ms = gm; cpu_part_ms = cm; }
        }

        double gflop = (2.0 * M * N * K) / 1e9;
        total_ms += best_hyb_ms;
        total_gflops_work += gflop;
        std::printf("  %-10s | GPU-only: %6.1f ms (%5.1f GF) | Hybrid 74/26: %6.1f ms (%5.1f GF) [gpu=%.0fms cpu=%.0fms]\n",
                    j.name, best_gpu_ms, gflop / (best_gpu_ms / 1e3),
                    best_hyb_ms, gflop / (best_hyb_ms / 1e3), gpu_part_ms, cpu_part_ms);

        bx.destroy(dev); bxs.destroy(dev); bq.destroy(dev); bws.destroy(dev); by.destroy(dev);
    }

    std::printf("------------------------------------------------------------------------\n");
    std::printf("  HYBRID TOTAL (%.1f GFLOPs): %.1f ms | %.1f GFLOPS (74%% Vulkan W4A8 + 26%% CPU SDOT)\n",
                total_gflops_work, total_ms, total_gflops_work / (total_ms / 1e3));
    std::printf("  Compare 100%% Vulkan W4A8:   2263.9 ms | 442.6 GFLOPS\n");
    std::printf("  Compare 100%% OpenCL W4A16:  2282.9 ms | 438.9 GFLOPS\n");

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
