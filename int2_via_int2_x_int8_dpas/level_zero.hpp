#pragma once
#include <level_zero/ze_api.h>
#include <array>
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

class LevelZeroBench {
    ze_context_handle_t context{};
    ze_device_handle_t device{};
    ze_command_queue_handle_t queue{};
    ze_module_handle_t module{};
    ze_kernel_handle_t quant{}, gemm{};
    ze_event_pool_handle_t pool{};
    ze_event_handle_t events[2]{};
    ze_command_list_handle_t copy{};
    std::vector<ze_command_list_handle_t> lists;
    std::vector<std::array<void *, 6>> buffers;
    double tick_ns{};
    uint64_t mask{};

    static void check(ze_result_t status, int line) {
        if (status != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "Level Zero error %#x at level_zero.hpp:%d\n", status, line);
            std::exit(1);
        }
    }
#define ZE_CALL(call) check((call), __LINE__)
public:
    LevelZeroBench(cl_program program, cl_device_id source, int rows, int columns, int depth) {
        ZE_CALL(zeInit(ZE_INIT_FLAG_GPU_ONLY));
        uint32_t count = 1;
        ze_driver_handle_t driver{};
        ZE_CALL(zeDriverGet(&count, &driver));
        ZE_CALL(zeDeviceGet(driver, &count, &device));
        ze_device_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
        ZE_CALL(zeDeviceGetProperties(device, &props));
        unsigned char uuid[ZE_MAX_DEVICE_UUID_SIZE];
        if (clGetDeviceInfo(source, CL_DEVICE_UUID_KHR, sizeof(uuid), uuid, nullptr) != CL_SUCCESS ||
                std::memcmp(uuid, props.uuid.id, sizeof(uuid))) throw std::runtime_error("OpenCL and Level Zero device UUID mismatch");
        tick_ns = 1e9 / props.timerResolution;
        mask = UINT64_MAX >> (64 - props.kernelTimestampValidBits);
        ze_context_desc_t context_desc{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
        ZE_CALL(zeContextCreate(driver, &context_desc, &context));
        ze_command_queue_desc_t queue_desc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
        queue_desc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        ZE_CALL(zeCommandListCreateImmediate(context, device, &queue_desc, &copy));
        queue_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        ZE_CALL(zeCommandQueueCreate(context, device, &queue_desc, &queue));
        size_t bytes = 0;
        if (clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(bytes), &bytes, nullptr) || !bytes)
            throw std::runtime_error("No OpenCL binary");
        std::vector<uint8_t> binary(bytes);
        auto data = binary.data();
        if (clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(data), &data, nullptr))
            throw std::runtime_error("OpenCL binary export failed");
        ze_module_desc_t desc{ZE_STRUCTURE_TYPE_MODULE_DESC};
        desc.format = ZE_MODULE_FORMAT_NATIVE;
        desc.inputSize = bytes;
        desc.pInputModule = data;
        ZE_CALL(zeModuleCreate(context, device, &desc, &module, nullptr));
        ze_kernel_desc_t kernel{ZE_STRUCTURE_TYPE_KERNEL_DESC};
        kernel.pKernelName = "quant_a";
        ZE_CALL(zeKernelCreate(module, &kernel, &quant));
        kernel.pKernelName = "int2_int8_gemm_mt";
        ZE_CALL(zeKernelCreate(module, &kernel, &gemm));
        ZE_CALL(zeKernelSetArgumentValue(quant, 3, sizeof(int), &rows));
        ZE_CALL(zeKernelSetArgumentValue(quant, 4, sizeof(int), &depth));
        ZE_CALL(zeKernelSetArgumentValue(gemm, 8, sizeof(int), &rows));
        ZE_CALL(zeKernelSetArgumentValue(gemm, 9, sizeof(int), &columns));
        ZE_CALL(zeKernelSetArgumentValue(gemm, 10, sizeof(int), &depth));
        ze_event_pool_desc_t pool_desc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
        pool_desc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        pool_desc.count = 2;
        ZE_CALL(zeEventPoolCreate(context, &pool_desc, 1, &device, &pool));
        for (uint32_t index = 0; index < 2; ++index) {
            ze_event_desc_t event{ZE_STRUCTURE_TYPE_EVENT_DESC};
            event.index = index;
            ZE_CALL(zeEventCreate(pool, &event, &events[index]));
        }
        std::cout << "Level Zero native replay: " << props.name << ", UUID matched\n";
    }
    void record(cl_command_queue source, const std::array<cl_mem, 6> &inputs,
            const size_t *qglobal, const size_t *global, const size_t *local) {
        auto &args = buffers.emplace_back();
        ze_device_mem_alloc_desc_t alloc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
        for (unsigned index = 0; index < args.size(); ++index) {
            size_t bytes = 0;
            if (clGetMemObjectInfo(inputs[index], CL_MEM_SIZE, sizeof(bytes), &bytes, nullptr))
                throw std::runtime_error("OpenCL buffer size unavailable");
            ZE_CALL(zeMemAllocDevice(context, &alloc, bytes, 64, device, &args[index]));
            if (index == 0 || index == 3 || index == 4) {
                std::vector<unsigned char> host(bytes);
                if (clEnqueueReadBuffer(source, inputs[index], CL_TRUE, 0, bytes, host.data(), 0, nullptr, nullptr))
                    throw std::runtime_error("OpenCL staging read failed");
                ZE_CALL(zeCommandListAppendMemoryCopy(copy, args[index], host.data(), bytes, nullptr, 0, nullptr));
            }
            ZE_CALL(zeKernelSetArgumentValue(gemm, index, sizeof(void *), &args[index]));
        }
        for (unsigned index : {6u, 7u}) ZE_CALL(zeKernelSetArgumentValue(gemm, index, sizeof(void *), &args[0]));
        ZE_CALL(zeKernelSetArgumentValue(quant, 0, sizeof(void *), &args[0]));
        ZE_CALL(zeKernelSetArgumentValue(quant, 1, sizeof(void *), &args[2]));
        ZE_CALL(zeKernelSetArgumentValue(quant, 2, sizeof(void *), &args[1]));
        ZE_CALL(zeKernelSetGroupSize(quant, 16, 1, 1));
        ZE_CALL(zeKernelSetGroupSize(gemm, local[0], 1, 1));
        ze_group_count_t qa{uint32_t(qglobal[0] / 16), uint32_t(qglobal[1]), 1};
        ze_group_count_t grid{uint32_t(global[0] / local[0]), uint32_t(global[1]), 1};
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
        auto &list = lists.emplace_back();
        ZE_CALL(zeCommandListCreate(context, device, &desc, &list));
        ZE_CALL(zeCommandListAppendLaunchKernel(list, quant, &qa, events[0], 0, nullptr));
        ZE_CALL(zeCommandListAppendLaunchKernel(list, gemm, &grid, events[1], 1, events));
        ZE_CALL(zeCommandListClose(list));
    }
    void run(int set, double &pre, double &product, double &host, bool timed) {
        auto start = std::chrono::steady_clock::now();
        for (auto event : events) ZE_CALL(zeEventHostReset(event));
        ZE_CALL(zeCommandQueueExecuteCommandLists(queue, 1, &lists[set], nullptr));
        ZE_CALL(zeCommandQueueSynchronize(queue, UINT64_MAX));
        if (!timed) return;
        host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        for (int index = 0; index < 2; ++index) {
            ze_kernel_timestamp_result_t stamp{};
            ZE_CALL(zeEventQueryKernelTimestamp(events[index], &stamp));
            (index ? product : pre) += ((stamp.global.kernelEnd - stamp.global.kernelStart) & mask) * tick_ns;
        }
    }
    void read(int set, int arg, void *dst, size_t bytes) {
        ZE_CALL(zeCommandListAppendMemoryCopy(copy, dst, buffers[set][arg], bytes, nullptr, 0, nullptr));
    }
    ~LevelZeroBench() {
        for (auto list : lists) zeCommandListDestroy(list);
        zeCommandListDestroy(copy);
        zeCommandQueueDestroy(queue);
        for (auto event : events) zeEventDestroy(event);
        zeEventPoolDestroy(pool);
        zeKernelDestroy(quant);
        zeKernelDestroy(gemm);
        zeModuleDestroy(module);
        for (auto &args : buffers) for (auto ptr : args) zeMemFree(context, ptr);
        zeContextDestroy(context);
    }
#undef ZE_CALL
};