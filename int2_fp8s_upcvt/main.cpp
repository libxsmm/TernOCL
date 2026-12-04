// Standalone OpenCL driver for int2_fp8s_upcvt.cl (int2 x E4M3-scale GEMV, Xe3).
// Methodology as int2_fp16_upcvt/main.cpp: rotating distinct buffer sets until
// the weights (B + S) reach --weights-gib, one untimed pass over every set,
// device-event timing, fp32 host gold per 128-group, xetla_buff_cmp pass rule
// (fp16: ulp 64 / abs 8, or rel <= 1e-3). Codes are generated in the xetla
// layout and repacked on the host (repack_b), so the gold is shared.

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
#include "epilogue.hpp"

static constexpr int kGS = 128;
static double g_warm_ms = 1000.0;

#define CL_CHECK(x)                                                         \
    do {                                                                    \
        cl_int err_ = (x);                                                  \
        if (err_ != CL_SUCCESS) {                                           \
            std::cerr << #x << " failed: " << err_ << " (" << __FILE__      \
                      << ":" << __LINE__ << ")\n";                          \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

struct RunConfig {
    int m = 1, n = 4096, k = 4096, iters = 50;
    bool validate = true, distinct_sets = false;
    int num_sets = 0;
    double weights_gib = 2.0;
    int sgm = 0, nsg = 0, ls = 0, u = 0;  // 0 = default dispatch
    int mt_m = 0, mt_n = 32, wg_m = 4, wg_n = 4;  // mt_m > 0: int2_fp8s_upcvt_gemm_mt
    std::string cl_path;
    std::string extra_opts;
    bool print_build_log = false;
    Epilogue epi;
};

static uint32_t rnd_u32() {
    static thread_local std::mt19937 gen(std::random_device{}());
    return std::uniform_int_distribution<uint32_t>(0, UINT32_MAX)(gen);
}
static float rnd_f(float lo, float hi) {
    static thread_local std::mt19937 gen(std::random_device{}());
    return std::uniform_real_distribution<float>(lo, hi)(gen);
}
static int code_to_value(uint32_t c) { return (int)(int8_t)((int8_t)(c << 6) >> 6); }

static float e4m3_to_f(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return (b & 0x80) ? -v : v;
}

// xetla word (kp, n), code of row 16 kp + r at bits 2r, -> two ushorts at rows 2 kp + h of
// [K/8, N]: register c = 4h + cc keeps sign(row 2c + j) at bit 8j + 7 - 2cc and
// nonzero(row 2c + j) at bit (16 + 8j - 2cc) % 16 (see dq_fp8 in the kernel).
static void repack_b(const uint32_t *B, uint16_t *Bp, int K, int N) {
#pragma omp parallel for
    for (long long i = 0; i < (long long)(K / 16) * N; ++i) {
        const size_t kp = i / N, n = i % N;
        uint16_t h2[2] = {0, 0};
        for (int r = 0; r < 16; ++r) {
            const uint32_t code = (B[i] >> (2 * r)) & 3u;
            const int c = r / 2, j = r & 1, h = c / 4, cc = c % 4;
            h2[h] |= (uint16_t)((code >> 1) << (8 * j + 7 - 2 * cc));
            h2[h] |= (uint16_t)((code & 1) << ((16 + 8 * j - 2 * cc) % 16));
        }
        Bp[(2 * kp) * N + n] = h2[0];
        Bp[(2 * kp + 1) * N + n] = h2[1];
    }
}

// fp32 accumulator gold; the epilogue and output cast follow in epilogue_ref()
static void compute_gold(const dt16 *A, const uint32_t *B, const uint8_t *S,
        float *C, int M, int K, int N) {
    const int groups = K / kGS;
#pragma omp parallel for collapse(2)
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                float partial = 0.0f;
                for (int p = 0; p < kGS; ++p) {
                    int ik = g * kGS + p;
                    uint32_t code = (B[(size_t)(ik / 16) * N + j] >> (2 * (ik % 16))) & 3u;
                    int bv = code_to_value(code);
                    if (bv) partial += tof(A[(size_t)i * K + ik]) * (float)bv;
                }
                acc += partial * e4m3_to_f(S[((size_t)(g / 2) * N + j) * 2 + g % 2]);
            }
            C[(size_t)i * N + j] = acc;
        }
}

static bool compare(const dt16 *C, const dt16 *G, size_t n, const std::string &label,
        double abs_tol, uint32_t ulp_tol) {
    size_t bad = 0, ulp_idx = 0, abs_idx = 0;
    uint32_t max_ulp = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t a = C[i], g = G[i];
        uint32_t ulp = a > g ? a - g : g - a;
        float act = tof(C[i]), des = tof(G[i]);
        double d = std::fabs((double)act - des);
        if (ulp > max_ulp) { max_ulp = ulp; ulp_idx = i; }
        if (d > max_abs || std::isnan(d)) { max_abs = d; abs_idx = i; }
        if (!(d <= abs_tol || ulp <= ulp_tol || std::fabs((des - act) / des) <= 0.001)) {
            if (++bad <= 10)
                std::cout << "\tidx " << i << " data " << act << " gold " << des << "\n";
        }
    }
    std::cout << label << ": max abs diff " << max_abs << " (idx " << abs_idx
              << "), max ULP diff " << max_ulp << " (idx " << ulp_idx
              << "), pass rate " << 100.0 * (n - bad) / n << "%\n";
    return bad == 0;
}

static std::string read_file(const std::string &p) {
    std::ifstream f(p);
    if (!f) { std::cerr << "cannot open " << p << "\n"; std::exit(1); }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Same M = 1 default table as int2_fp16_upcvt (B70 sweep), so both compare at equal tiles.
static void default_tiles(RunConfig &c) {
    if (c.sgm == 0) c.sgm = c.m == 1 ? 1 : (c.m <= 2 ? 2 : (c.m <= 4 ? 4 : 8));
    int wgn = 64, ls = 1, u = 2;
    if (c.m == 1) {
        const int K = c.k, N = c.n;
        if (K == 5120 && N == 34816)       { wgn = 32; ls = 8; u = 1; }  // gate_up
        else if (K == 17408 && N == 5120)  { wgn = 16; ls = 6; u = 1; }  // down
        else if (K == 5120 && N == 16384)  { wgn = 32; ls = 2; u = 1; }  // in_proj_qkvz
        else if (K == 6144 && N == 5120)   { wgn = 16; ls = 6; u = 1; }  // out_proj
        else if (K == 5120 && N == 14336)  { wgn = 32; ls = 2; u = 1; }  // qkv
        else if (K == 5120 && N == 248320) { wgn = 16; ls = 1; u = 1; }  // lm_head
        else if (K == 4096 && N == 6144)   { wgn = 16; ls = 4; u = 1; }  // 8B qkv
        else if (K == 4096 && N == 4096)   { wgn = 32; ls = 8; u = 1; }  // 8B o_proj
        else if (K == 4096 && N == 24576)  { wgn = 64; ls = 1; u = 1; }  // 8B gate_up
        else if (K == 12288 && N == 4096)  { wgn = 32; ls = 8; u = 1; }  // 8B down
        else if (K == 4096 && N == 151680) { wgn = 32; ls = 1; u = 1; }  // 8B lm_head
        else if (N <= 8192)                { wgn = 32; ls = 4; u = 1; }
        else                               { wgn = 32; ls = 2; u = 1; }
    }
    if (c.nsg == 0) c.nsg = wgn / 16;
    if (c.ls == 0) c.ls = ls;
    if (c.u == 0) c.u = u;
}

static void run(RunConfig cfg) {
    const int M = cfg.m, N = cfg.n, K = cfg.k;
    if (K % kGS || N % 16 || N < 32) { std::cerr << "need K % 128 == 0, N % 16 == 0, N >= 32\n"; std::exit(1); }
    default_tiles(cfg);

    cl_platform_id plats[8];
    cl_uint np = 0;
    CL_CHECK(clGetPlatformIDs(8, plats, &np));
    cl_device_id dev = nullptr;
    for (cl_uint i = 0; i < np && !dev; ++i)
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) dev = nullptr;
    if (!dev) { std::cerr << "no OpenCL GPU\n"; std::exit(1); }
    char name[256];
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr));
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CL_CHECK(err);

    std::cout << "Device: " << name << "\n"
              << "Problem: M=" << M << " N=" << N << " K=" << K << " scale_gs=" << kGS
              << " dtype=fp16 scales=e4m3 epilogue=" << cfg.epi.name() << "\n"
              << "Tile: ";
    if (cfg.mt_m)
        std::cout << "mt " << cfg.mt_m << "x" << cfg.mt_n << " wg " << cfg.wg_m << "x" << cfg.wg_n << "\n";
    else
        std::cout << "sg_m=" << cfg.sgm << " wg_n=" << 16 * cfg.nsg << " (nsg=" << cfg.nsg
                  << ") ls=" << cfg.ls << " u=" << cfg.u << "\n";

    std::string src = read_file(cfg.cl_path);
    const char *srcp = src.c_str();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &srcp, nullptr, &err);
    CL_CHECK(err);
    std::string opts = std::string("-cl-std=CL3.0 -DSGM=") + std::to_string(cfg.sgm)
            + " -DNSG_N=" + std::to_string(cfg.nsg) + " -DLS=" + std::to_string(cfg.ls)
            + " -DU=" + std::to_string(cfg.u) + cfg.epi.opts() + " -I "
            + cfg.cl_path.substr(0, cfg.cl_path.find_last_of('/') + 1) + ". " + cfg.extra_opts;
    if (cfg.mt_m)
        opts += " -DMT_M=" + std::to_string(cfg.mt_m) + " -DMT_N=" + std::to_string(cfg.mt_n) + " -DWG_M="
                + std::to_string(cfg.wg_m) + " -DWG_N=" + std::to_string(cfg.wg_n) + " -cl-intel-256-GRF-per-thread";
    err = clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS || cfg.print_build_log) {
        size_t len = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
        std::string log(len, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
        std::cout << "Build options: " << opts << "\nBuild log:\n" << log << "\n";
        CL_CHECK(err);
    }
    cl_kernel kern = clCreateKernel(prog, cfg.mt_m ? "int2_fp8s_upcvt_gemm_mt" : "int2_fp8s_upcvt_gemv", &err);
    CL_CHECK(err);

    const Epilogue &ep = cfg.epi;
    const size_t os = ep.out_size();
    const size_t size_a = (size_t)M * K, size_b = (size_t)(K / 16) * N;
    const size_t size_c = (size_t)M * N, size_s = (size_t)((K / kGS + 1) / 2) * N * 2;
    const double bytes_set = size_a * 2.0 + size_b * 4.0 + size_c * (double)os + size_s
            + (ep.needs_other() ? size_c * 2.0 : 0.0) + (ep.needs_bias() ? N * (double)os : 0.0);
    const double wbytes_set = size_b * 4.0 + size_s;
    int sets = cfg.num_sets > 0 ? cfg.num_sets
                                : std::max(1, (int)std::ceil(cfg.weights_gib * (1 << 30) / wbytes_set));
    std::cout << "Per-set bytes: " << bytes_set / (1 << 20) << " MiB (weights " << wbytes_set / (1 << 20)
              << " MiB); using " << sets << " distinct sets -> weights " << std::fixed
              << std::setprecision(3) << wbytes_set * sets / (1 << 30) << " GiB, total "
              << bytes_set * sets / (1 << 30) << " GiB\n";

    std::vector<dt16> A(size_a), Oth;
    std::vector<uint8_t> S(size_s);
    std::vector<unsigned char> Bias, Ch(size_c * os);
    std::vector<uint32_t> B(size_b);
    std::vector<uint16_t> Bp(2 * size_b);
    static std::mt19937 egen(std::random_device{}());
    auto fill = [&] {
#pragma omp parallel for
        for (size_t i = 0; i < size_a; ++i) A[i] = fromf(rnd_f(-5.0f, 5.0f));
#pragma omp parallel for
        for (size_t i = 0; i < size_b; ++i) {
            uint32_t r1 = rnd_u32(), r2 = rnd_u32();
            uint32_t lo = r1 & 0x55555555u, hi = (r1 & r2) & 0x55555555u;
            B[i] = lo | (hi << 1);  // codes {0, 1, 3}
        }
        // positive E4M3 codes 0x30..0x57: 0.5 .. 15 (exponents 6..10)
        for (size_t i = 0; i < size_s; ++i) S[i] = (uint8_t)(0x30 + rnd_u32() % 0x28);
        repack_b(B.data(), Bp.data(), K, N);
        fill_epilogue_inputs(ep, Oth, Bias, M, N, egen);
    };
    fill();

    const int ngold = (cfg.validate && cfg.distinct_sets) ? sets : 1;
    std::vector<std::vector<unsigned char>> gold(cfg.validate ? ngold : 0);
    std::vector<float> acc_gold;
    auto make_gold = [&](std::vector<unsigned char> &g) {
        acc_gold.resize(size_c);
        compute_gold(A.data(), B.data(), S.data(), acc_gold.data(), M, K, N);
        g.resize(size_c * os);
        epilogue_ref(ep, acc_gold.data(), Oth.data(), Bias.data(), g.data(), M, N);
    };
    if (cfg.validate) make_gold(gold[0]);

    cl_mem dummy = clCreateBuffer(ctx, CL_MEM_READ_ONLY, 64, nullptr, &err);
    CL_CHECK(err);
    std::vector<cl_mem> dA(sets), dB(sets), dC(sets), dS(sets), dO(sets, dummy), dBias(sets, dummy);
    for (int s = 0; s < sets; ++s) {
        if (cfg.distinct_sets && s > 0) {
            fill();
            if (cfg.validate) make_gold(gold[s]);
        }
        dA[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size_a * 2, A.data(), &err);
        CL_CHECK(err);
        dB[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size_b * 4, Bp.data(), &err);
        CL_CHECK(err);
        dS[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size_s, S.data(), &err);
        CL_CHECK(err);
        dC[s] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_c * os, nullptr, &err);
        CL_CHECK(err);
        if (ep.needs_other()) {
            dO[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size_c * 2, Oth.data(), &err);
            CL_CHECK(err);
        }
        if (ep.needs_bias()) {
            dBias[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Bias.size(), Bias.data(), &err);
            CL_CHECK(err);
        }
        const cl_uchar zero = 0;
        CL_CHECK(clEnqueueFillBuffer(q, dC[s], &zero, 1, 0, size_c * os, 0, nullptr, nullptr));
    }
    CL_CHECK(clFinish(q));

    const size_t wg_n = 16 * cfg.nsg;
    size_t local[2] = {wg_n * cfg.ls, 1};
    size_t global[2] = {((N + wg_n - 1) / wg_n) * local[0], (size_t)((M + cfg.sgm - 1) / cfg.sgm)};
    if (cfg.mt_m) {
        const size_t tn = (size_t)cfg.mt_n * cfg.wg_n, tm = (size_t)cfg.mt_m * cfg.wg_m;
        local[0] = 16 * cfg.wg_m * cfg.wg_n;
        global[0] = (N + tn - 1) / tn * local[0];
        global[1] = (M + tm - 1) / tm;
    }
    std::cout << "Global: {" << global[0] << ", " << global[1] << "} Local: {" << local[0]
              << ", " << local[1] << "}\n";

    double dev_ns = 0.0, host_ms = 0.0;
    int timed = 0;
    // BKM: warm up in rounds over all sets for >= g_warm_ms before timing
    const auto w0 = std::chrono::steady_clock::now();
    int warm = sets;
    for (int it = 0; it < warm + cfg.iters; ++it) {
        if (it == warm && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < g_warm_ms)
            warm += sets;
        const int s = it % sets;
        CL_CHECK(clSetKernelArg(kern, 0, sizeof(cl_mem), &dA[s]));
        CL_CHECK(clSetKernelArg(kern, 1, sizeof(cl_mem), &dB[s]));
        CL_CHECK(clSetKernelArg(kern, 2, sizeof(cl_mem), &dS[s]));
        CL_CHECK(clSetKernelArg(kern, 3, sizeof(cl_mem), &dC[s]));
        CL_CHECK(clSetKernelArg(kern, 4, sizeof(cl_mem), &dO[s]));
        CL_CHECK(clSetKernelArg(kern, 5, sizeof(cl_mem), &dBias[s]));
        CL_CHECK(clSetKernelArg(kern, 6, sizeof(int), &M));
        CL_CHECK(clSetKernelArg(kern, 7, sizeof(int), &N));
        CL_CHECK(clSetKernelArg(kern, 8, sizeof(int), &K));
        cl_event e;
        auto t0 = std::chrono::high_resolution_clock::now();
        CL_CHECK(clEnqueueNDRangeKernel(q, kern, 2, nullptr, global, local, 0, nullptr, &e));
        CL_CHECK(clWaitForEvents(1, &e));
        auto t1 = std::chrono::high_resolution_clock::now();
        if (it >= warm) {
            cl_ulong st, en;
            CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof st, &st, nullptr));
            CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof en, &en, nullptr));
            dev_ns += (double)(en - st);
            host_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++timed;
        }
        clReleaseEvent(e);
    }
    if (timed) {
        const double dms = dev_ns / 1e6 / timed, hms = host_ms / timed;
        const double bytes = (double)M * K * 2 + (double)K * N / 4.0 + (double)M * N * os
                + (double)(K / kGS) * N + (ep.needs_other() ? (double)M * N * 2 : 0.0)
                + (ep.needs_bias() ? (double)N * os : 0.0);
        const double gib = 1024.0 * 1024.0 * 1024.0, flop = 2.0 * M * N * K;
        std::cout << std::fixed << std::setprecision(5)
                  << "Avg host  time: " << hms << " ms (" << flop / (hms * 1e-3) / 1e9
                  << " GFLOPS, " << bytes / (hms * 1e-3) / gib << " GiB/s)\n"
                  << "Avg dev   time: " << dms << " ms (" << flop / (dms * 1e-3) / 1e9
                  << " GFLOPS, " << bytes / (dms * 1e-3) / gib << " GiB/s)\n"
                  << "Bytes/GEMM: " << bytes / (1 << 20) << " MiB\n";
    }

    if (cfg.validate) {
        int passed = 0;
        std::vector<unsigned char> C0;
        for (int s = 0; s < sets; ++s) {
            CL_CHECK(clEnqueueReadBuffer(q, dC[s], CL_TRUE, 0, size_c * os, Ch.data(), 0, nullptr, nullptr));
            const auto &g = gold[cfg.distinct_sets ? s : 0];
            const std::string label = "validation [set " + std::to_string(s) + "/" + std::to_string(sets) + "]";
            bool ok;
            // shared inputs: every set must reproduce set 0 bit for bit
            if (!cfg.distinct_sets && s > 0 && std::memcmp(Ch.data(), C0.data(), size_c * os) == 0)
                ok = true;
            else if (ep.out_f32)
                ok = compare_f32((const float *)Ch.data(), (const float *)g.data(), size_c, label);
            else
                ok = compare((const dt16 *)Ch.data(), (const dt16 *)g.data(), size_c, label,
                        ep.abs_tol(), ep.ulp_tol());
            if (s == 0) C0 = Ch;
            passed += ok;
            if (!ok) std::cout << "FAILED at set " << s << "\n";
            if (!cfg.distinct_sets && s == 0 && !ok) break;
        }
        std::cout << "Validation summary: " << passed << "/" << sets << " sets PASSED\n";
    }

    for (int s = 0; s < sets; ++s) {
        clReleaseMemObject(dA[s]); clReleaseMemObject(dB[s]);
        clReleaseMemObject(dC[s]); clReleaseMemObject(dS[s]);
        if (dO[s] != dummy) clReleaseMemObject(dO[s]);
        if (dBias[s] != dummy) clReleaseMemObject(dBias[s]);
    }
    clReleaseMemObject(dummy);
    clReleaseKernel(kern); clReleaseProgram(prog);
    clReleaseCommandQueue(q); clReleaseContext(ctx);
}

int main(int argc, char **argv) {
    RunConfig cfg;
    cfg.cl_path = std::string(argv[0]);
    cfg.cl_path = cfg.cl_path.substr(0, cfg.cl_path.find_last_of('/') + 1) + "int2_fp8s_upcvt.cl";
    auto ival = [&](int &i) { return std::atoi(argv[++i]); };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--m" && i + 1 < argc) cfg.m = ival(i);
        else if (a == "--n" && i + 1 < argc) cfg.n = ival(i);
        else if (a == "--k" && i + 1 < argc) cfg.k = ival(i);
        else if (a == "--iters" && i + 1 < argc) cfg.iters = ival(i);
        else if (a == "--sets" && i + 1 < argc) cfg.num_sets = ival(i);
        else if (a == "--weights-gib" && i + 1 < argc) cfg.weights_gib = std::atof(argv[++i]);
        else if (a == "--warm-ms" && i + 1 < argc) g_warm_ms = std::atof(argv[++i]);
        else if (a == "--no-validate") cfg.validate = false;
        else if (a == "--distinct-sets") cfg.distinct_sets = true;
        else if (a == "--sgm" && i + 1 < argc) cfg.sgm = ival(i);
        else if (a == "--nsg" && i + 1 < argc) cfg.nsg = ival(i);
        else if (a == "--wgn" && i + 1 < argc) cfg.nsg = ival(i) / 16;
        else if (a == "--ls" && i + 1 < argc) cfg.ls = ival(i);
        else if (a == "--u" && i + 1 < argc) cfg.u = ival(i);
        else if (a == "--mt-m" && i + 1 < argc) cfg.mt_m = ival(i);
        else if (a == "--mt-n" && i + 1 < argc) cfg.mt_n = ival(i);
        else if (a == "--wg-m" && i + 1 < argc) cfg.wg_m = ival(i);
        else if (a == "--wg-n" && i + 1 < argc) cfg.wg_n = ival(i);
        else if (a == "--cl" && i + 1 < argc) cfg.cl_path = argv[++i];
        else if (a == "--opts" && i + 1 < argc) cfg.extra_opts = argv[++i];
        else if (a == "--postop" && i + 1 < argc) {
            cfg.epi.postop = ival(i);
            if (cfg.epi.postop < 0 || cfg.epi.postop > 4) { std::cerr << "--postop 0..4\n"; return 1; }
        }
        else if (a == "--out-f32") cfg.epi.out_f32 = true;
        else if (a == "--build-log") cfg.print_build_log = true;
        else {
            std::cout << "Usage: " << argv[0]
                      << " [--m M] [--n N] [--k K] [--iters N] [--no-validate] [--distinct-sets]\n"
                         "       [--sets N | --weights-gib G] [--sgm 1|2|4|8] [--wgn W | --nsg S] [--ls L] [--u U]\n"
                         "       [--mt-m MT_M (> 0: prefill GEMM) --mt-n 32 --wg-m 4 --wg-n 4]\n"
                         "       [--cl file.cl] [--opts \"-D... -cl-...\"] [--build-log]\n"
                         "       [--postop 0|1|2|3|4] [--out-f32]\n";
            return a == "-h" || a == "--help" ? 0 : 1;
        }
    }
    run(cfg);
    return 0;
}
