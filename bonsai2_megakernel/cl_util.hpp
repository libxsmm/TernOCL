// Minimal OpenCL host helpers (Intel GPU, USM device allocations).
#pragma once
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CLCHK(x)                                                                         \
    do {                                                                                 \
        cl_int e_ = (x);                                                                 \
        if (e_ != CL_SUCCESS) {                                                          \
            fprintf(stderr, "%s:%d: %s -> %d\n", __FILE__, __LINE__, #x, (int)e_);       \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

typedef clDeviceMemAllocINTEL_fn dmalloc_t;
typedef clHostMemAllocINTEL_fn hmalloc_t;
typedef clMemFreeINTEL_fn mfree_t;
typedef clEnqueueMemcpyINTEL_fn memcpy_t;
typedef clEnqueueMemsetINTEL_fn memset_t;
typedef clSetKernelArgMemPointerINTEL_fn setptr_t;
#ifndef CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL
#define CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL (1 << 23)
#endif

struct Cl {
    cl_platform_id plat{};
    cl_device_id dev{};
    cl_context ctx{};
    cl_command_queue q{};
    dmalloc_t dmalloc{};
    hmalloc_t hmalloc{};
    mfree_t mfree{};
    memcpy_t memcpy_{};
    memset_t memset_{};
    setptr_t setptr{};

    void init(bool profiling = false) {
        cl_uint np = 0;
        CLCHK(clGetPlatformIDs(0, nullptr, &np));
        std::vector<cl_platform_id> ps(np);
        CLCHK(clGetPlatformIDs(np, ps.data(), nullptr));
        for (auto p : ps) {
            cl_uint nd = 0;
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) == CL_SUCCESS && nd) {
                plat = p;
                break;
            }
        }
        if (!plat) {
            fprintf(stderr, "no GPU\n");
            exit(1);
        }
        cl_int e;
        ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
        CLCHK(e);
        cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, (cl_queue_properties)(profiling ? CL_QUEUE_PROFILING_ENABLE : 0), 0};
        q = clCreateCommandQueueWithProperties(ctx, dev, qp, &e);
        CLCHK(e);
#define GETF(n, f) f = (decltype(f))clGetExtensionFunctionAddressForPlatform(plat, n)
        GETF("clDeviceMemAllocINTEL", dmalloc);
        GETF("clHostMemAllocINTEL", hmalloc);
        GETF("clMemFreeINTEL", mfree);
        GETF("clEnqueueMemcpyINTEL", memcpy_);
        GETF("clEnqueueMemsetINTEL", memset_);
        GETF("clSetKernelArgMemPointerINTEL", setptr);
#undef GETF
        if (!dmalloc || !setptr || !memcpy_) {
            fprintf(stderr, "no USM\n");
            exit(1);
        }
    }
    std::string dev_name() {
        char b[256];
        clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof b, b, nullptr);
        return b;
    }
    void *dalloc(size_t n) {
        cl_int e;
        cl_mem_properties_intel props[] = {CL_MEM_ALLOC_FLAGS_INTEL, CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL, 0};
        void *p = dmalloc(ctx, dev, props, n, 256, &e);
        CLCHK(e);
        return p;
    }
    void *halloc(size_t n) {
        cl_int e;
        void *p = hmalloc(ctx, nullptr, n, 256, &e);
        CLCHK(e);
        return p;
    }
    void h2d(void *d, const void *h, size_t n) { CLCHK(memcpy_(q, CL_TRUE, d, h, n, 0, nullptr, nullptr)); }
    void d2h(void *h, const void *d, size_t n) { CLCHK(memcpy_(q, CL_TRUE, h, d, n, 0, nullptr, nullptr)); }
    void zero(void *d, size_t n) { CLCHK(memset_(q, d, 0, n, 0, nullptr, nullptr)); }

    cl_program build(const std::string &path, const std::string &opts) {
        std::ifstream f(path);
        if (!f) {
            fprintf(stderr, "cannot open %s\n", path.c_str());
            exit(1);
        }
        std::stringstream ss;
        ss << f.rdbuf();
        std::string src = ss.str();
        const char *s = src.c_str();
        cl_int e;
        cl_program p = clCreateProgramWithSource(ctx, 1, &s, nullptr, &e);
        CLCHK(e);
        e = clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr);
        size_t ln = 0;
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ln);
        std::string log(ln, 0);
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, ln, log.data(), nullptr);
        if (e != CL_SUCCESS) {
            fprintf(stderr, "build failed (%d):\n%s\n", e, log.c_str());
            exit(1);
        }
        if (getenv("MK_BUILD_LOG")) fprintf(stderr, "%s\n", log.c_str());
        return p;
    }
    cl_kernel kernel(cl_program p, const char *name) {
        cl_int e;
        cl_kernel k = clCreateKernel(p, name, &e);
        if (e != CL_SUCCESS) fprintf(stderr, "kernel %s\n", name);
        CLCHK(e);
        return k;
    }
};

template <class T>
inline void karg(cl_kernel k, cl_uint i, const T &v) {
    CLCHK(clSetKernelArg(k, i, sizeof(T), &v));
}
