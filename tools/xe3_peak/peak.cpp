// Xe compute-peak probe (peak.cl):
//   ./peak --dpas                         register-only DPAS peak (fp16, s8xs8, s8xs2), slope timing t(2I) - t(I)
//   ./peak --gemm M N K [--mt-m 32 --mt-n 32 --wg-m 4 --wg-n 4]   dense fp16 GEMM from memory, sampled check
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "dt16.hpp"
#include <algorithm>

static constexpr int NC_DEFAULT = 8;  // NC in peak.cl

#define CL_CHECK(x)                                                                                     \
    do {                                                                                                \
        cl_int err_ = (x);                                                                              \
        if (err_ != CL_SUCCESS) {                                                                       \
            std::cerr << #x << " failed: " << err_ << " (" << __FILE__ << ":" << __LINE__ << ")\n";     \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

static double ev_ns(cl_event e) {
    cl_ulong st, en;
    CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof st, &st, nullptr));
    CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof en, &en, nullptr));
    return (double)(en - st);
}

int main(int argc, char **argv) {
    bool dpas = false;
    int M = 1024, N = 5120, K = 17408, mt_m = 32, mt_n = 32, wg_m = 4, wg_n = 4, iters = 20;
    std::string extra;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dpas") dpas = true;
        else if (a == "--gemm" && i + 3 < argc) { M = std::atoi(argv[++i]); N = std::atoi(argv[++i]); K = std::atoi(argv[++i]); }
        else if (a == "--mt-m" && i + 1 < argc) mt_m = std::atoi(argv[++i]);
        else if (a == "--mt-n" && i + 1 < argc) mt_n = std::atoi(argv[++i]);
        else if (a == "--wg-m" && i + 1 < argc) wg_m = std::atoi(argv[++i]);
        else if (a == "--wg-n" && i + 1 < argc) wg_n = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--opts" && i + 1 < argc) extra = argv[++i];
        else { std::cerr << "usage: " << argv[0] << " --dpas | --gemm M N K [--mt-m --mt-n --wg-m --wg-n --iters --opts]\n"; return 1; }
    }
    cl_platform_id plat;
    CL_CHECK(clGetPlatformIDs(1, &plat, nullptr));
    cl_device_id dev;
    CL_CHECK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    cl_uint cus = 0, mhz = 0;
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cus, &cus, nullptr));
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof mhz, &mhz, nullptr));
    const double cores = cus / 8.0;  // 8 XVEs per Xe core
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CL_CHECK(err);
    std::string path = std::string(argv[0]);
    path = path.substr(0, path.find_last_of('/') + 1) + "peak.cl";
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    const char *sp = src.c_str();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &sp, nullptr, &err);
    CL_CHECK(err);
    const std::string opts = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DMT_M=" + std::to_string(mt_m) + " -DMT_N="
            + std::to_string(mt_n) + " -DWG_M=" + std::to_string(wg_m) + " -DWG_N=" + std::to_string(wg_n) + " " + extra;
    if (clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr) != CL_SUCCESS) {
        size_t len = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
        std::string log(len, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
        std::cerr << log << "\n";
        return 1;
    }
    std::cout << "Device: " << cus << " EUs (" << cores << " Xe cores), max " << mhz << " MHz\n";

    if (dpas) {
        const size_t sgs = (size_t)cus * 4 * 8;  // 4 threads/XVE at 256 GRF, x8 waves
        const size_t local = 64, global = sgs * 16;
        std::vector<int> in(4096);
        std::mt19937 g(1);
        for (auto &v : in) v = (int)(g() & 0x3c003c00u);  // small fp16 / int8 / int2 bit patterns
        cl_mem din = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, in.size() * 4, in.data(), &err);
        CL_CHECK(err);
        cl_mem dout = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, global * 8 * 4, nullptr, &err);
        CL_CHECK(err);
        struct { const char *name; double ops_per_dpas; } ks[] = {
            {"dpas_f16", 2.0 * 8 * 16 * 16}, {"dpas_s8", 2.0 * 8 * 16 * 32}, {"dpas_s8s2", 2.0 * 8 * 16 * 32}};
        for (auto &kd : ks) {
            cl_kernel k = clCreateKernel(prog, kd.name, &err);
            CL_CHECK(err);
            auto t = [&](int it) {
                double best = 1e30;
                for (int r = 0; r < 5; ++r) {
                    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &din));
                    CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &dout));
                    CL_CHECK(clSetKernelArg(k, 2, sizeof(int), &it));
                    cl_event e;
                    CL_CHECK(clEnqueueNDRangeKernel(q, k, 1, nullptr, &global, &local, 0, nullptr, &e));
                    CL_CHECK(clWaitForEvents(1, &e));
                    best = std::min(best, ev_ns(e));
                    clReleaseEvent(e);
                }
                return best;
            };
            const int I = 2048;
            t(I);  // warm-up
            const double dt = t(2 * I) - t(I);
            const double ops = (double)sgs * I * NC_DEFAULT * kd.ops_per_dpas;
            const double tops = ops / dt / 1e3;
            std::cout << std::fixed << std::setprecision(2) << kd.name << ": " << tops << " T(FL)OPS = "
                      << std::setprecision(0) << ops / (dt * 1e-9) / (cores * mhz * 1e6) << " ops/clk/Xe-core @ "
                      << mhz << " MHz\n";
            clReleaseKernel(k);
        }
        return 0;
    }

    // dense fp16 GEMM from memory
    const size_t sa = (size_t)M * K, sb = (size_t)K * N, sc = (size_t)M * N;
    std::vector<dt16> A(sa), B(sb), C(sc);
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto &v : A) v = fromf(u(g));
    for (auto &v : B) v = fromf(u(g));
    cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sa * 2, A.data(), &err);
    CL_CHECK(err);
    cl_mem dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sb * 2, B.data(), &err);
    CL_CHECK(err);
    cl_mem dC = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sc * 2, nullptr, &err);
    CL_CHECK(err);
    cl_kernel k = clCreateKernel(prog, "f16_gemm_mt", &err);
    CL_CHECK(err);
    const cl_mem bufs[3] = {dA, dB, dC};
    for (int a = 0; a < 3; ++a) CL_CHECK(clSetKernelArg(k, a, sizeof(cl_mem), &bufs[a]));
    CL_CHECK(clSetKernelArg(k, 3, sizeof(int), &M));
    CL_CHECK(clSetKernelArg(k, 4, sizeof(int), &N));
    CL_CHECK(clSetKernelArg(k, 5, sizeof(int), &K));
    const size_t tn = (size_t)mt_n * wg_n, tm = (size_t)mt_m * wg_m;
    const size_t local[2] = {(size_t)16 * wg_m * wg_n, 1};
    size_t global[2] = {(N + tn - 1) / tn * local[0], (M + tm - 1) / tm};
    if (extra.find("-DGSW=") != std::string::npos && extra.find("-DGSW=0") == std::string::npos) {
        global[0] *= global[1];
        global[1] = 1;
    }
    double tot = 0.0;
    for (int it = 0; it < iters + 3; ++it) {
        cl_event e;
        CL_CHECK(clEnqueueNDRangeKernel(q, k, 2, nullptr, global, local, 0, nullptr, &e));
        CL_CHECK(clWaitForEvents(1, &e));
        if (it >= 3) tot += ev_ns(e);
        clReleaseEvent(e);
    }
    const double ms = tot / iters / 1e6, flop = 2.0 * M * N * K;
    CL_CHECK(clEnqueueReadBuffer(q, dC, CL_TRUE, 0, sc * 2, C.data(), 0, nullptr, nullptr));
    int bad = 0;
    for (int s = 0; s < 512; ++s) {
        const int m = g() % M, n = g() % N;
        double ref = 0.0;
        for (int kk = 0; kk < K; ++kk) ref += (double)tof(A[(size_t)m * K + kk]) * tof(B[(size_t)kk * N + n]);
        const double got = tof(C[(size_t)m * N + n]);
        if (!(std::fabs(got - ref) <= 0.1 + 2e-3 * std::fabs(ref))) {
            if (++bad <= 5) std::cout << "\t(" << m << "," << n << ") got " << got << " ref " << ref << "\n";
        }
    }
    std::cout << "f16_gemm_mt M=" << M << " N=" << N << " K=" << K << " tile " << mt_m << "x" << mt_n << " wg " << wg_m
              << "x" << wg_n << ": " << std::fixed << std::setprecision(4) << ms << " ms, " << std::setprecision(2)
              << flop / (ms * 1e-3) / 1e12 << " TFLOPS; check " << (bad ? "FAILED" : "passed") << " (512 samples)\n";
    return 0;
}
