#include <CL/cl.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check(cl_int status) {
    if (status != CL_SUCCESS) {
        std::fprintf(stderr, "OpenCL error %d\n", status);
        std::exit(2);
    }
}

int main() {
    const char *source = R"CLC(
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void probe(__global const short *activation, __global const int *weights,
                    __global int *out) {
    const int lane = get_sub_group_local_id();
#if ROWS == 1
    const short act = activation[lane];
    int sum = 0;
#else
    const short8 act = vload8(lane, activation);
    int8 sum = 0;
#endif
#if BITS == 2
    sum = intel_sub_group_i8_i2_matrix_mad_k32(act, vload2(lane, weights), sum);
#else
    sum = intel_sub_group_i8_i8_matrix_mad_k32(act, vload8(lane, weights), sum);
#endif
#if ROWS == 1
    out[lane] = sum;
#else
    vstore8(sum, lane, out);
#endif
}
)CLC";
    cl_platform_id platform;
    cl_device_id device;
    check(clGetPlatformIDs(1, &platform, nullptr));
    check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
    cl_int status;
    auto context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    check(status);
    auto queue = clCreateCommandQueueWithProperties(context, device, nullptr, &status);
    check(status);
    auto buffer = [&](size_t bytes) {
        auto result = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        check(status);
        return result;
    };
    cl_short activation[16 * 8] = {};
    cl_uchar weights[16 * 32];
    cl_int output[16 * 8];
    auto input = buffer(sizeof activation), packed = buffer(sizeof weights), result = buffer(sizeof output);
    const size_t lanes = 16;
    bool failed = false;
    for (int rows : {1, 8}) for (int bits : {8, 2}) {
        auto program = clCreateProgramWithSource(context, 1, &source, nullptr, &status);
        check(status);
        char options[80];
        std::snprintf(options, sizeof options, "-cl-std=CL3.0 -DROWS=%d -DBITS=%d", rows, bits);
        status = clBuildProgram(program, 1, &device, options, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            char log[16384] = {};
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
            std::fprintf(stderr, "%s\n", log);
            check(status);
        }
        auto kernel = clCreateKernel(program, "probe", &status);
        check(status);
        check(clSetKernelArg(kernel, 0, sizeof input, &input));
        check(clSetKernelArg(kernel, 1, sizeof packed, &packed));
        check(clSetKernelArg(kernel, 2, sizeof result, &result));
        const int values[] = {0, 1, -2, -1};
        for (int lane = 0; lane < 16; ++lane)
            for (int byte = 0; byte < 4 * bits; ++byte)
                weights[lane * 4 * bits + byte] = bits == 2 ? (lane % 4) * 0x55 : values[lane % 4];
        check(clEnqueueWriteBuffer(queue, packed, CL_TRUE, 0, 16 * 4 * bits, weights, 0, nullptr, nullptr));
        for (int active : {8, 32}) {
            for (int lane = 0; lane < 16; ++lane)
                for (int row = 0; row < rows; ++row)
                    activation[lane * rows + row] = lane * 2 < active ? 0x0101 : 0;
            check(clEnqueueWriteBuffer(queue, input, CL_TRUE, 0, sizeof activation, activation, 0, nullptr, nullptr));
            check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &lanes, &lanes, 0, nullptr, nullptr));
            check(clEnqueueReadBuffer(queue, result, CL_TRUE, 0, 16 * rows * sizeof(cl_int), output, 0, nullptr, nullptr));
            int errors = 0;
            for (int index = 0; index < 16 * rows; ++index)
                errors += output[index] != active * values[(index / rows) % 4];
            std::printf("8x%d s8xs%d active=%d expected=[0 %d %d %d] got=[%d %d %d %d] errors=%d/%d\n",
                    rows, bits, active, active, -2 * active, -active, output[0], output[rows],
                    output[2 * rows], output[3 * rows], errors, 16 * rows);
            failed |= errors != 0;
        }
        clReleaseKernel(kernel);
        clReleaseProgram(program);
    }
    clReleaseMemObject(input);
    clReleaseMemObject(packed);
    clReleaseMemObject(result);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return failed;
}