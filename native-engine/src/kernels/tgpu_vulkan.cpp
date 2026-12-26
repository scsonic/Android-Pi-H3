#include "pih3/tgpu_format.h"
#include "pih3/thread_pool.h"
#include "pih3/tri_gemm_scheduler.h"
#include "pih3/w4a8.h"

#if defined(__ANDROID__) && PIH3_HAS_VULKAN
#include "../../apps/tgpu_w4a8_m4n2_spv.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace pih3 {
namespace {

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return i;
    }
    return 0;
}

struct VkUmaBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize cap = 0;
    void* mapped = nullptr;

    bool create(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz) {
        size = sz;
        cap = sz;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(
            mp, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) return false;
        return vkMapMemory(dev, mem, 0, sz, 0, &mapped) == VK_SUCCESS;
    }

    bool ensure_size(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz) {
        if (sz <= cap && buf != VK_NULL_HANDLE && mapped != nullptr) {
            size = sz;
            return true;
        }
        destroy(dev);
        return create(dev, mp, sz);
    }

    void upload(VkDevice, const void* src, VkDeviceSize sz) {
        if (mapped && sz > 0) std::memcpy(mapped, src, sz);
    }

    void download(VkDevice, void* dst, VkDeviceSize sz) {
        if (mapped && sz > 0) std::memcpy(dst, mapped, sz);
    }

    void destroy(VkDevice dev) {
        if (mapped && mem) { vkUnmapMemory(dev, mem); mapped = nullptr; }
        if (buf) vkDestroyBuffer(dev, buf, nullptr);
        if (mem) vkFreeMemory(dev, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        size = 0;
        cap = 0;
    }
};

struct VkPC { int M, N, K; };

struct TgpuVkRuntime {
    std::mutex mu;
    bool inited = false;
    bool ready = false;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkCommandPool cmdp = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    // Persistent DMA-BUF pools (eliminates 4.6-10s kernel CMA/ION compaction stalls!)
    std::mutex pool_mu;
    VkUmaBuf w_bq[2];
    VkUmaBuf w_bws[2];
    bool w_in_use[2] = {false, false};
    VkUmaBuf act_bx, act_bxs, act_by;

    bool ensure_ready() {
        std::lock_guard<std::mutex> lk(mu);
        if (inited) return ready;
        inited = true;

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "pih3_tgpu_vk";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        uint32_t n_dev = 0;
        vkEnumeratePhysicalDevices(inst, &n_dev, nullptr);
        if (n_dev == 0) return false;
        std::vector<VkPhysicalDevice> devs(n_dev);
        vkEnumeratePhysicalDevices(inst, &n_dev, devs.data());
        pd = devs[0];
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        if (!f13.shaderIntegerDotProduct || !f12.shaderFloat16 || !f11.storageBuffer16BitAccess) {
            return false;
        }

        uint32_t qf_cnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qf;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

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
        if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qf, 0, &queue);

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = _Users_scsonic_Documents_Android_Pi_H3_native_engine_apps_tgpu_w4a8_m4n2_spv_len;
        smci.pCode = reinterpret_cast<const uint32_t*>(_Users_scsonic_Documents_Android_Pi_H3_native_engine_apps_tgpu_w4a8_m4n2_spv);
        if (vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return false;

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
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkPC)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS) return false;

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dp) != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (vkAllocateDescriptorSets(dev, &dsai, &ds) != VK_SUCCESS) return false;

        VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cmdpci.queueFamilyIndex = qf;
        cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdp) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdp;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;

        ready = true;
        return true;
    }
};

TgpuVkRuntime& vk_rt() {
    static TgpuVkRuntime rt;
    return rt;
}

inline float dot_f32_f16_vk(const float* a, const fp16_t* b, int K) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    const __fp16* bp = reinterpret_cast<const __fp16*>(b);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float16x8_t bv = vld1q_f16(bp + k);
        a0 = vfmaq_f32(a0, vld1q_f32(a + k), vcvt_f32_f16(vget_low_f16(bv)));
        a1 = vfmaq_f32(a1, vld1q_f32(a + k + 4), vcvt_f32_f16(vget_high_f16(bv)));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; k < K; ++k) s += a[k] * static_cast<float>(bp[k]);
    return s;
#else
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s += a[k] * fp16_to_f32(b[k]);
    return s;
#endif
}

// 4-row tiled ARM64 SDOT W4A8 directly on .tgpu Q[K/32, N] offset-binary (+8) layout!
void cpu_sdot_tgpu_w4a8_rows(const int8_t* xe_cpu, const int8_t* xo_cpu, const float* x_stat,
                             int m_start, int m_end, int N, int K,
                             const uint8_t* qp, const fp16_t* ws, float* y_out) {
    const int G = K / 256;
    const int n_rows = m_end - m_start;
    if (n_rows <= 0) return;

    ThreadPool::global().parallel_for(N, [&](int, int n0, int n1) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#endif
        for (int r = 0; r < n_rows; r += 4) {
            const int rb = std::min(4, n_rows - r);
            const int8_t* xe0 = xe_cpu + static_cast<std::size_t>(r + 0) * (K / 2);
            const int8_t* xo0 = xo_cpu + static_cast<std::size_t>(r + 0) * (K / 2);
            const int8_t* xe1 = (rb > 1) ? xe0 + (K / 2) : xe0;
            const int8_t* xo1 = (rb > 1) ? xo0 + (K / 2) : xo0;
            const int8_t* xe2 = (rb > 2) ? xe1 + (K / 2) : xe0;
            const int8_t* xo2 = (rb > 2) ? xo1 + (K / 2) : xo0;
            const int8_t* xe3 = (rb > 3) ? xe2 + (K / 2) : xe0;
            const int8_t* xo3 = (rb > 3) ? xo2 + (K / 2) : xo0;

            for (int n = n0; n < n1; ++n) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int g = 0; g < G; ++g) {
                    const float wsc = fp16_to_f32(ws[static_cast<std::size_t>(g) * N + n]);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
                    const int kb0 = g * 8;
                    for (int sub = 0; sub < 8; ++sub) {
                        const int kb = kb0 + sub;
                        uint8x16_t pk = vld1q_u8(qp + (static_cast<std::size_t>(kb) * N + n) * 16);
                        int8x16_t we = vreinterpretq_s8_u8(vandq_u8(pk, mask_lo));
                        int8x16_t wo = vreinterpretq_s8_u8(vshrq_n_u8(pk, 4));
                        const std::size_t xoff = static_cast<std::size_t>(kb) * 16;
                        s0 = vdotq_s32(s0, vld1q_s8(xe0 + xoff), we); s0 = vdotq_s32(s0, vld1q_s8(xo0 + xoff), wo);
                        s1 = vdotq_s32(s1, vld1q_s8(xe1 + xoff), we); s1 = vdotq_s32(s1, vld1q_s8(xo1 + xoff), wo);
                        s2 = vdotq_s32(s2, vld1q_s8(xe2 + xoff), we); s2 = vdotq_s32(s2, vld1q_s8(xo2 + xoff), wo);
                        s3 = vdotq_s32(s3, vld1q_s8(xe3 + xoff), we); s3 = vdotq_s32(s3, vld1q_s8(xo3 + xoff), wo);
                    }
                    const float* st0 = x_stat + (static_cast<std::size_t>(m_start + r + 0) * G + g) * 2;
                    a0 += (static_cast<float>(vaddvq_s32(s0)) - st0[1]) * st0[0] * wsc;
                    if (rb > 1) { const float* st1 = x_stat + (static_cast<std::size_t>(m_start + r + 1) * G + g) * 2; a1 += (static_cast<float>(vaddvq_s32(s1)) - st1[1]) * st1[0] * wsc; }
                    if (rb > 2) { const float* st2 = x_stat + (static_cast<std::size_t>(m_start + r + 2) * G + g) * 2; a2 += (static_cast<float>(vaddvq_s32(s2)) - st2[1]) * st2[0] * wsc; }
                    if (rb > 3) { const float* st3 = x_stat + (static_cast<std::size_t>(m_start + r + 3) * G + g) * 2; a3 += (static_cast<float>(vaddvq_s32(s3)) - st3[1]) * st3[0] * wsc; }
#else
                    int s[4] = {0, 0, 0, 0};
                    const int8_t* xes[4] = {xe0, xe1, xe2, xe3};
                    const int8_t* xos[4] = {xo0, xo1, xo2, xo3};
                    const int kb0 = g * 8;
                    for (int sub = 0; sub < 8; ++sub) {
                        const int kb = kb0 + sub;
                        const uint8_t* pk = qp + (static_cast<std::size_t>(kb) * N + n) * 16;
                        const std::size_t xoff = static_cast<std::size_t>(kb) * 16;
                        for (int b = 0; b < 16; ++b) {
                            int we = pk[b] & 0xF, wo = pk[b] >> 4;
                            for (int i = 0; i < rb; ++i) s[i] += xes[i][xoff + b] * we + xos[i][xoff + b] * wo;
                        }
                    }
                    const float* st0 = x_stat + (static_cast<std::size_t>(m_start + r + 0) * G + g) * 2;
                    a0 += (static_cast<float>(s[0]) - st0[1]) * st0[0] * wsc;
                    if (rb > 1) { const float* st1 = x_stat + (static_cast<std::size_t>(m_start + r + 1) * G + g) * 2; a1 += (static_cast<float>(s[1]) - st1[1]) * st1[0] * wsc; }
                    if (rb > 2) { const float* st2 = x_stat + (static_cast<std::size_t>(m_start + r + 2) * G + g) * 2; a2 += (static_cast<float>(s[2]) - st2[1]) * st2[0] * wsc; }
                    if (rb > 3) { const float* st3 = x_stat + (static_cast<std::size_t>(m_start + r + 3) * G + g) * 2; a3 += (static_cast<float>(s[3]) - st3[1]) * st3[0] * wsc; }
#endif
                }
                y_out[static_cast<std::size_t>(m_start + r + 0) * N + n] = a0;
                if (rb > 1) y_out[static_cast<std::size_t>(m_start + r + 1) * N + n] = a1;
                if (rb > 2) y_out[static_cast<std::size_t>(m_start + r + 2) * N + n] = a2;
                if (rb > 3) y_out[static_cast<std::size_t>(m_start + r + 3) * N + n] = a3;
            }
        }
    });
}

} // namespace

bool tgpu_vulkan_available() noexcept {
    return vk_rt().ensure_ready();
}

TgpuVkLinearHandle::TgpuVkLinearHandle(const std::uint8_t* layer_blob, const TgpuLinearDesc& desc) {
    if (const char* env_r = std::getenv("PIH3_TRI_RATIO")) {
        float rn = 0.0f, rg = 0.0f, rc = 0.0f;
        if (std::sscanf(env_r, "%f,%f,%f", &rn, &rg, &rc) == 3 && rg <= 0.005f) return; // GPU disabled -> zero GPU upload!
    }
    auto& rt = vk_rt();
    if (!rt.ensure_ready()) return;
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(rt.pool_mu);
        for (int i = 0; i < 2; ++i) {
            if (!rt.w_in_use[i]) { rt.w_in_use[i] = true; slot = i; break; }
        }
    }
    if (slot >= 0) {
        // Zero-alloc persistent DMA-BUF pool!
        if (!rt.w_bq[slot].ensure_size(rt.dev, rt.mp, desc.q_packed_bytes) ||
            !rt.w_bws[slot].ensure_size(rt.dev, rt.mp, desc.w_scale_bytes)) {
            std::lock_guard<std::mutex> lk(rt.pool_mu);
            rt.w_in_use[slot] = false;
            return;
        }
        rt.w_bq[slot].upload(rt.dev, layer_blob + desc.q_packed_off, desc.q_packed_bytes);
        rt.w_bws[slot].upload(rt.dev, layer_blob + desc.w_scale_off, desc.w_scale_bytes);
        bq_buf = rt.w_bq[slot].buf;
        bq_mem = reinterpret_cast<void*>(static_cast<uintptr_t>(slot + 1)); // tag pooled slot
        bq_size = desc.q_packed_bytes;
        bws_buf = rt.w_bws[slot].buf;
        bws_mem = nullptr;
        bws_size = desc.w_scale_bytes;
        valid = true;
        return;
    }
    // Fallback if >2 simultaneous handles
    VkUmaBuf bq, bws;
    if (!bq.create(rt.dev, rt.mp, desc.q_packed_bytes) ||
        !bws.create(rt.dev, rt.mp, desc.w_scale_bytes)) {
        bq.destroy(rt.dev);
        bws.destroy(rt.dev);
        return;
    }
    bq.upload(rt.dev, layer_blob + desc.q_packed_off, desc.q_packed_bytes);
    bws.upload(rt.dev, layer_blob + desc.w_scale_off, desc.w_scale_bytes);
    bq_buf = bq.buf; bq_mem = bq.mem; bq_size = bq.size;
    bws_buf = bws.buf; bws_mem = bws.mem; bws_size = bws.size;
    valid = true;
}

TgpuVkLinearHandle::~TgpuVkLinearHandle() {
    auto& rt = vk_rt();
    if (!rt.dev) return;
    uintptr_t tag = reinterpret_cast<uintptr_t>(bq_mem);
    if (tag == 1 || tag == 2) {
        std::lock_guard<std::mutex> lk(rt.pool_mu);
        rt.w_in_use[tag - 1] = false;
        return;
    }
    if (bq_buf) vkDestroyBuffer(rt.dev, static_cast<VkBuffer>(bq_buf), nullptr);
    if (bq_mem) vkFreeMemory(rt.dev, static_cast<VkDeviceMemory>(bq_mem), nullptr);
    if (bws_buf) vkDestroyBuffer(rt.dev, static_cast<VkBuffer>(bws_buf), nullptr);
    if (bws_mem) vkFreeMemory(rt.dev, static_cast<VkDeviceMemory>(bws_mem), nullptr);
}

bool tgpu_w4a8_gemm_vulkan_hybrid(const float* x_f32, int M,
                                  const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                                  float* y_f32,
                                  const TgpuVkLinearHandle* preloaded) {
    auto& rt = vk_rt();
    if (!rt.ensure_ready()) return false;

    const int N = static_cast<int>(desc.N);
    const int K = static_cast<int>(desc.K);
    const int G = K / 256;
    const int R = static_cast<int>(desc.svd_rank);
    const int k8_stride = K / 8;

    // Dynamic Tri-Engine Scheduler (NPU + Vulkan W4A8 + ARM64 SDOT with 10% CPU headroom reserved!)
    static bool s_sched_inited = false;
    if (!s_sched_inited) {
        s_sched_inited = true;
        auto& qnn = QnnHtpRuntime::global();
        TriGemmScheduler::global().set_capabilities(
            qnn.available(), true, ThreadPool::global().num_threads());
        std::printf("[TriEngine] %s | %s\n", qnn.info().c_str(), TriGemmScheduler::global().summary().c_str());
    }
    const LinearShapeId shape_id = (K >= 14336) ? LinearShapeId::Fc2
                                 : (N >= 28672) ? LinearShapeId::Fc1
                                 : (K >= 7168)  ? LinearShapeId::OutProj
                                                : LinearShapeId::Qkv;
    const TriSplit split = TriGemmScheduler::global().plan(shape_id, M);
    const int m_npu = split.m_npu;
    const int m_gpu = split.m_gpu;
    const int m_cpu = split.m_cpu;
    const int m_cpu_start = m_npu + m_gpu;

    // 1. Unified single-pass SmoothQuant + SVDQuant lora_down + 256-pt Hadamard + INT8 quantization
    //    Produces Hexagon NPU a_u8[m_npu, K], Vulkan uvec2[m_gpu, K/8], AND ARM64 SDOT xe/xo[m_cpu, K/2] in ONE pass!
    const auto* sm = reinterpret_cast<const fp16_t*>(layer_blob + desc.smooth_scale_off);
    std::vector<float> inv_sm(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        float s = fp16_to_f32(sm[k]);
        inv_sm[k] = (std::fabs(s) > 1e-8f) ? (1.0f / s) : 1.0f;
    }

    std::vector<uint8_t> a_npu_u8(static_cast<std::size_t>(std::max(1, m_npu)) * K, 128);
    std::vector<float> a_npu_scales(static_cast<std::size_t>(std::max(1, m_npu)), 1.0f);
    std::vector<uint32_t> x_vk_packed(static_cast<std::size_t>(std::max(1, m_gpu)) * (K / 4), 0);
    std::vector<int8_t> xe_cpu(static_cast<std::size_t>(std::max(1, m_cpu)) * (K / 2), 0);
    std::vector<int8_t> xo_cpu(static_cast<std::size_t>(std::max(1, m_cpu)) * (K / 2), 0);
    std::vector<float> x_stat(static_cast<std::size_t>(M) * G * 2, 0.0f);
    std::vector<float> lora_act;
    if (R > 0) lora_act.resize(static_cast<std::size_t>(M) * R);
    const auto* ld = (R > 0) ? reinterpret_cast<const fp16_t*>(layer_blob + desc.lora_down_off) : nullptr;

    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        std::vector<float> row_buf(static_cast<std::size_t>(K));
        for (int m = m0; m < m1; ++m) {
            const float* xr = x_f32 + static_cast<std::size_t>(m) * K;
            for (int k = 0; k < K; ++k) row_buf[k] = xr[k] * inv_sm[k];

            if (R > 0) {
                float* lr = lora_act.data() + static_cast<std::size_t>(m) * R;
                for (int r = 0; r < R; ++r) {
                    lr[r] = dot_f32_f16_vk(row_buf.data(), ld + static_cast<std::size_t>(r) * K, K);
                }
            }

            if (m < m_npu) {
                // Hexagon V73 NPU row: WHT per-256 group, then per-row U8 quantization (zp=128)
                float row_amax = 1e-8f;
                for (int g = 0; g < G; ++g) {
                    float* grp = row_buf.data() + g * 256;
                    walsh_hadamard_inplace(grp, 256);
#if defined(__aarch64__)
                    float32x4_t vm = vdupq_n_f32(0.0f);
                    for (int k = 0; k < 256; k += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(grp + k)));
                    row_amax = std::max(row_amax, vmaxvq_f32(vm));
#else
                    for (int k = 0; k < 256; ++k) row_amax = std::max(row_amax, std::fabs(grp[k]));
#endif
                }
                a_npu_scales[m] = row_amax;
                const float inv = 127.0f / row_amax;
                uint8_t* dst = a_npu_u8.data() + static_cast<std::size_t>(m) * K;
                for (int k = 0; k < K; ++k) {
                    int q = static_cast<int>(std::lrintf(row_buf[k] * inv)) + 128;
                    dst[k] = static_cast<uint8_t>(std::clamp(q, 1, 255));
                }
                continue;
            }

            const bool is_gpu = (m < m_cpu_start);
            const int r_gpu = m - m_npu;
            const int r_cpu = m - m_cpu_start;
            for (int g = 0; g < G; ++g) {
                float* grp = row_buf.data() + g * 256;
                walsh_hadamard_inplace(grp, 256);

                float amax = 0.0f;
#if defined(__aarch64__)
                float32x4_t vm = vdupq_n_f32(0.0f);
                for (int k = 0; k < 256; k += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(grp + k)));
                amax = vmaxvq_f32(vm);
#else
                for (int k = 0; k < 256; ++k) amax = std::max(amax, std::fabs(grp[k]));
#endif
                const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                int sum_i8 = 0;

                if (is_gpu) {
                    uint32_t* dst = x_vk_packed.data() + (static_cast<std::size_t>(r_gpu) * k8_stride + g * 32) * 2;
                    for (int k = 0; k < 256; k += 8) {
                        uint32_t we = 0, wo = 0;
                        for (int i = 0; i < 4; ++i) {
                            int ve = std::max(-127, std::min(127, static_cast<int>(std::lrintf(grp[k + 2 * i] * inv))));
                            int vo = std::max(-127, std::min(127, static_cast<int>(std::lrintf(grp[k + 2 * i + 1] * inv))));
                            sum_i8 += ve + vo;
                            we |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(ve))) << (8 * i);
                            wo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vo))) << (8 * i);
                        }
                        dst[(k >> 3) * 2 + 0] = we;
                        dst[(k >> 3) * 2 + 1] = wo;
                    }
                } else {
                    int8_t* de = xe_cpu.data() + static_cast<std::size_t>(r_cpu) * (K / 2) + g * 128;
                    int8_t* do_ = xo_cpu.data() + static_cast<std::size_t>(r_cpu) * (K / 2) + g * 128;
                    for (int k = 0; k < 256; k += 2) {
                        int ve = std::max(-127, std::min(127, static_cast<int>(std::lrintf(grp[k] * inv))));
                        int vo = std::max(-127, std::min(127, static_cast<int>(std::lrintf(grp[k + 1] * inv))));
                        sum_i8 += ve + vo;
                        de[k >> 1] = static_cast<int8_t>(ve);
                        do_[k >> 1] = static_cast<int8_t>(vo);
                    }
                }

                x_stat[(static_cast<std::size_t>(m) * G + g) * 2 + 0] = sc;
                x_stat[(static_cast<std::size_t>(m) * G + g) * 2 + 1] = 8.0f * static_cast<float>(sum_i8);
            }
        }
    });

    // 2. Prepare Vulkan UMA buffers + prewarm NPU N-tiled weight cache (0ms cache hit after chunk 0!)
    const uint8_t* qp_ptr = layer_blob + desc.q_packed_off;
    const fp16_t* ws_ptr = reinterpret_cast<const fp16_t*>(layer_blob + desc.w_scale_off);
    double prewarm_ms = 0.0;
    if (m_npu > 0) {
        auto tp0 = std::chrono::steady_clock::now();
        QnnHtpRuntime::global().prewarm_weights(shape_id, qp_ptr, ws_ptr, N, K);
        prewarm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    }

    const bool use_pre = (preloaded && preloaded->valid);
    VkUmaBuf bq_tmp, bws_tmp;
    bool ok = true;
    const VkDeviceSize bx_sz = static_cast<VkDeviceSize>(m_gpu) * (K / 4) * 4;
    const VkDeviceSize bxs_sz = static_cast<VkDeviceSize>(m_gpu) * G * 2 * 4;
    const VkDeviceSize by_sz = static_cast<VkDeviceSize>(m_gpu) * N * 4;
    if (m_gpu > 0) {
        std::lock_guard<std::mutex> lk(rt.mu);
        ok &= rt.act_bx.ensure_size(rt.dev, rt.mp, bx_sz);
        ok &= rt.act_bxs.ensure_size(rt.dev, rt.mp, bxs_sz);
        ok &= rt.act_by.ensure_size(rt.dev, rt.mp, by_sz);
        if (!use_pre) {
            ok &= bq_tmp.create(rt.dev, rt.mp, desc.q_packed_bytes);
            ok &= bws_tmp.create(rt.dev, rt.mp, desc.w_scale_bytes);
            if (ok) {
                bq_tmp.upload(rt.dev, qp_ptr, desc.q_packed_bytes);
                bws_tmp.upload(rt.dev, ws_ptr, desc.w_scale_bytes);
            }
        }
        if (ok) {
            rt.act_bx.upload(rt.dev, x_vk_packed.data(), bx_sz);
            rt.act_bxs.upload(rt.dev, x_stat.data() + static_cast<std::size_t>(m_npu) * G * 2, bxs_sz);
        }
    }

    if (!ok) {
        bq_tmp.destroy(rt.dev); bws_tmp.destroy(rt.dev);
        return false;
    }

    // 3. TRUE 3-WAY CONCURRENT EXECUTION:
    //    - Hexagon V73 NPU (QNN HTP HMX) on rows [0, m_npu)
    //    - Adreno 740 Vulkan 1.3 W4A8 (dp4a) on rows [m_npu, m_npu + m_gpu)
    //    - ARM64 CPU SDOT/i8mm on rows [m_npu + m_gpu, M)
    double npu_ms = 0.0, gpu_ms = 0.0, cpu_ms = 0.0;
    bool npu_ok = true;

    std::thread npu_thr;
    if (m_npu > 0) {
        npu_thr = std::thread([&] {
            auto tn0 = std::chrono::steady_clock::now();
            npu_ok = QnnHtpRuntime::global().run_u8_rows(
                shape_id, a_npu_u8.data(), a_npu_scales.data(), m_npu,
                qp_ptr, ws_ptr, N, K, y_f32);
            npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
        });
    }

    std::thread cpu_thr;
    if (m_cpu > 0) {
        cpu_thr = std::thread([&] {
            auto tc0 = std::chrono::steady_clock::now();
            cpu_sdot_tgpu_w4a8_rows(xe_cpu.data(), xo_cpu.data(), x_stat.data(),
                                    m_cpu_start, M, N, K, qp_ptr, ws_ptr, y_f32);
            cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        });
    }

    if (m_gpu > 0) {
        auto tg0 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(rt.mu);
        VkDescriptorBufferInfo dbis[5] = {
            {rt.act_bx.buf, 0, bx_sz},
            {rt.act_bxs.buf, 0, bxs_sz},
            {use_pre ? static_cast<VkBuffer>(preloaded->bq_buf) : bq_tmp.buf, 0,
             use_pre ? static_cast<VkDeviceSize>(preloaded->bq_size) : bq_tmp.size},
            {use_pre ? static_cast<VkBuffer>(preloaded->bws_buf) : bws_tmp.buf, 0,
             use_pre ? static_cast<VkDeviceSize>(preloaded->bws_size) : bws_tmp.size},
            {rt.act_by.buf, 0, by_sz}
        };
        VkWriteDescriptorSet wds[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet = rt.ds;
            wds[i].dstBinding = i;
            wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(rt.dev, 5, wds, 0, nullptr);

        vkResetCommandBuffer(rt.cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(rt.cmd, &bi);
        vkCmdBindPipeline(rt.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt.pipe);
        vkCmdBindDescriptorSets(rt.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt.pl, 0, 1, &rt.ds, 0, nullptr);
        VkPC pc{m_gpu, N, K};
        vkCmdPushConstants(rt.cmd, rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkPC), &pc);
        vkCmdDispatch(rt.cmd, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((m_gpu + 3) / 4), 1);
        vkEndCommandBuffer(rt.cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &rt.cmd;
        vkQueueSubmit(rt.queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(rt.queue);

        rt.act_by.download(rt.dev, y_f32 + static_cast<std::size_t>(m_npu) * N, by_sz);
        gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }

    if (npu_thr.joinable()) npu_thr.join();
    if (cpu_thr.joinable()) cpu_thr.join();
    TriGemmScheduler::global().record_timing(shape_id, split, npu_ok ? npu_ms : 0.0, gpu_ms, cpu_ms);
    if (std::getenv("PIH3_TRACE_TRI")) {
        std::printf("  [tri] shape=%d M=%d (%d/%d/%d) npu_ok=%d prewarm=%.1fms npu=%.1fms gpu=%.1fms cpu=%.1fms\n",
                    static_cast<int>(shape_id), M, m_npu, m_gpu, m_cpu, npu_ok ? 1 : 0, prewarm_ms, npu_ms, gpu_ms, cpu_ms);
    }

    if (!use_pre) {
        bq_tmp.destroy(rt.dev);
        bws_tmp.destroy(rt.dev);
    }

    // 4. Add SVDQuant lora_up [R, N] FP16 epilogue (cache-friendly NEON FP16 SAXPY)
    if (R > 0) {
        const auto* lu = reinterpret_cast<const fp16_t*>(layer_blob + desc.lora_up_off);
        ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* lr = lora_act.data() + static_cast<std::size_t>(m) * R;
                float* yr = y_f32 + static_cast<std::size_t>(m) * N;
                for (int r = 0; r < R; ++r) {
                    const float a = lr[r];
                    const fp16_t* lur = lu + static_cast<std::size_t>(r) * N;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    float32x4_t av = vdupq_n_f32(a);
                    const __fp16* bp = reinterpret_cast<const __fp16*>(lur);
                    int n = 0;
                    for (; n + 8 <= N; n += 8) {
                        float16x8_t bv = vld1q_f16(bp + n);
                        vst1q_f32(yr + n, vfmaq_f32(vld1q_f32(yr + n), av, vcvt_f32_f16(vget_low_f16(bv))));
                        vst1q_f32(yr + n + 4, vfmaq_f32(vld1q_f32(yr + n + 4), av, vcvt_f32_f16(vget_high_f16(bv))));
                    }
                    for (; n < N; ++n) yr[n] += a * static_cast<float>(bp[n]);
#else
                    for (int n = 0; n < N; ++n) yr[n] += a * fp16_to_f32(lur[n]);
#endif
                }
            }
        });
    }
    return true;
}

bool tgpu_w4a8_swiglu_vulkan_hybrid(const float* x_f32, int M,
                                    const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                                    float* y_f32,
                                    const TensorView* lora_a, const TensorView* lora_b,
                                    const TgpuVkLinearHandle* preloaded) {
    const int N = static_cast<int>(desc.N);
    const int H = N / 2;
    const int K = static_cast<int>(desc.K);
    std::vector<float> full_out(static_cast<std::size_t>(M) * N);
    if (!tgpu_w4a8_gemm_vulkan_hybrid(x_f32, M, layer_blob, desc, full_out.data(), preloaded)) return false;

    if (lora_a && lora_b && lora_a->shape.size() == 2 && lora_b->shape.size() == 2) {
        const int Ra = static_cast<int>(lora_a->shape[0]);
        std::vector<float> mid(static_cast<std::size_t>(M) * Ra);
        ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
            if (lora_a->dtype == Dtype::F16) {
                const auto* ap = reinterpret_cast<const fp16_t*>(lora_a->data);
                for (int m = m0; m < m1; ++m) {
                    const float* xr = x_f32 + static_cast<std::size_t>(m) * K;
                    float* mr = mid.data() + static_cast<std::size_t>(m) * Ra;
                    for (int r = 0; r < Ra; ++r) mr[r] = dot_f32_f16_vk(xr, ap + static_cast<std::size_t>(r) * K, K);
                }
            } else if (lora_a->dtype == Dtype::BF16) {
                const auto* ap = reinterpret_cast<const bf16_t*>(lora_a->data);
                for (int m = m0; m < m1; ++m) {
                    const float* xr = x_f32 + static_cast<std::size_t>(m) * K;
                    float* mr = mid.data() + static_cast<std::size_t>(m) * Ra;
                    for (int r = 0; r < Ra; ++r) {
                        float acc = 0.0f;
                        const bf16_t* row = ap + static_cast<std::size_t>(r) * K;
                        for (int k = 0; k < K; ++k) acc += xr[k] * bf16_to_f32(row[k]);
                        mr[r] = acc;
                    }
                }
            }
        });
        ThreadPool::global().parallel_for(N, [&](int, int n0, int n1) {
            if (lora_b->dtype == Dtype::F16) {
                const auto* bp = reinterpret_cast<const fp16_t*>(lora_b->data);
                for (int n = n0; n < n1; ++n) {
                    const int dst_n = (n < H) ? (n + H) : (n - H); // Diffusers [up,gate] -> Tela [gate,up]
                    const fp16_t* bn = bp + static_cast<std::size_t>(n) * Ra;
                    for (int m = 0; m < M; ++m) {
                        full_out[static_cast<std::size_t>(m) * N + dst_n] +=
                            dot_f32_f16_vk(mid.data() + static_cast<std::size_t>(m) * Ra, bn, Ra);
                    }
                }
            }
        });
    }

    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* sr = full_out.data() + static_cast<std::size_t>(m) * N;
            float* dr = y_f32 + static_cast<std::size_t>(m) * H;
            for (int d = 0; d < H; ++d) {
                const float g = sr[d];
                dr[d] = (g / (1.0f + std::exp(-g))) * sr[d + H];
            }
        }
    });
    return true;
}

} // namespace pih3

#else
namespace pih3 {
bool tgpu_vulkan_available() noexcept { return false; }
TgpuVkLinearHandle::TgpuVkLinearHandle(const std::uint8_t*, const TgpuLinearDesc&) {}
TgpuVkLinearHandle::~TgpuVkLinearHandle() {}
bool tgpu_w4a8_gemm_vulkan_hybrid(const float*, int, const std::uint8_t*, const TgpuLinearDesc&, float*, const TgpuVkLinearHandle*) { return false; }
bool tgpu_w4a8_swiglu_vulkan_hybrid(const float*, int, const std::uint8_t*, const TgpuLinearDesc&, float*, const TensorView*, const TensorView*, const TgpuVkLinearHandle*) { return false; }
} // namespace pih3
#endif
