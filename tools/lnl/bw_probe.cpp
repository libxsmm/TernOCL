// Achievable GPU read bandwidth: streams through distinct buffers (no cache reuse) with
// block reads, one atomic-free write per work-item so the loads stay live.
//   icpx -O3 -std=c++20 bw_probe.cpp -o bw_probe -lOpenCL
#include <CL/cl.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                              \
    do {                                                                   \
        cl_int e_ = (x);                                                   \
        if (e_ != CL_SUCCESS) {                                            \
            std::fprintf(stderr, "%s failed: %d (line %d)\n", #x, e_, __LINE__); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

static const char *kSrc = R"CLC(
__kernel void rd(__global const uint4 *p, __global uint *o, uint n_per) {
    const size_t g = get_global_id(0), G = get_global_size(0);
    uint4 a = (uint4)(0);
    for (uint i = 0; i < n_per; ++i) a ^= p[g + (size_t)i * G];
    o[g] = a.x ^ a.y ^ a.z ^ a.w;
}
)CLC";

int main() {
    cl_platform_id pl[8];
    cl_uint np = 0;
    CK(clGetPlatformIDs(8, pl, &np));
    cl_device_id dev = nullptr;
    for (cl_uint i = 0; i < np && !dev; ++i)
        if (clGetDeviceIDs(pl[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) dev = nullptr;
    if (!dev) return std::fprintf(stderr, "no GPU\n"), 1;
    char name[256];
    CK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr));
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CK(err);
    cl_program pr = clCreateProgramWithSource(ctx, 1, &kSrc, nullptr, &err);
    CK(err);
    CK(clBuildProgram(pr, 1, &dev, "-cl-std=CL3.0", nullptr, nullptr));
    cl_kernel k = clCreateKernel(pr, "rd", &err);
    CK(err);

    const size_t G = 64 * 1024;  // work-items, 16 B each per step
    std::printf("Device: %s\n", name);
    for (size_t mb : {8, 32, 128}) {
        const size_t bytes = mb << 20;
        const cl_uint n_per = (cl_uint)(bytes / (G * 16));
        const int nbuf = std::max<int>(4, (int)(2048 / mb));  // >= 2 GiB walked per pass
        std::vector<cl_mem> b(nbuf);
        // random fill: Xe3 compresses constant buffers (reads ~3.7x over the DRAM spec)
        std::vector<char> init(bytes);
        for (size_t i = 0, s = 12345; i < bytes; ++i) init[i] = (char)((s = s * 6364136223846793005ull + 1) >> 56);
        for (auto &x : b) {
            x = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, init.data(), &err);
            CK(err);
        }
        cl_mem o = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, G * 4, nullptr, &err);
        CK(err);
        auto run = [&](int i, cl_event *ev) {
            CK(clSetKernelArg(k, 0, sizeof(cl_mem), &b[i % nbuf]));
            CK(clSetKernelArg(k, 1, sizeof(cl_mem), &o));
            CK(clSetKernelArg(k, 2, sizeof(cl_uint), &n_per));
            const size_t gl = G, lc = 256;
            CK(clEnqueueNDRangeKernel(q, k, 1, nullptr, &gl, &lc, 0, nullptr, ev));
        };
        for (int i = 0; i < 4 * nbuf; ++i) run(i, nullptr);
        CK(clFinish(q));
        std::vector<double> t;
        for (int i = 0; i < 4 * nbuf; ++i) {
            cl_event ev;
            run(i, &ev);
            CK(clWaitForEvents(1, &ev));
            cl_ulong s0, s1;
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof s0, &s0, nullptr);
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof s1, &s1, nullptr);
            t.push_back((s1 - s0) * 1e-9);
            clReleaseEvent(ev);
        }
        std::sort(t.begin(), t.end());
        const double rd = (double)n_per * G * 16;
        std::printf("read %4zu MiB/buffer x %d buffers: median %.1f GiB/s (%.1f GB/s), best %.1f GiB/s\n", mb, nbuf,
                    rd / t[t.size() / 2] / (1 << 30), rd / t[t.size() / 2] / 1e9, rd / t[0] / (1 << 30));
        for (auto &x : b) clReleaseMemObject(x);
        clReleaseMemObject(o);
    }
    return 0;
}
