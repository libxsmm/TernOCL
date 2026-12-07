// Standalone OpenCL driver for q5_fp16_upcvt.cl: 5-bit weights with the numbers of ggml's Q5_0, fp16 activations.
//   - inputs: random ggml block_q5_0 blocks (fp16 d, 32-bit qh, 16 qs bytes per 32 weights of an output row n),
//     repacked at load time into the kernel layout by pack_q5_0() (the reference for integrations);
//   - host gold: ggml's dequantize_row_q5_0 numbers (w = d * (q - 16)), fp32 accumulation per 32-group;
//   - --fp8s: scales as E4M3 [K/128, N] words (generated E4M3-exact, so the gold is unchanged), --scale-mul P: a
//     per-tensor power of two (Q5_0 d of real weights sits below the E4M3 normal range);
//   - cache defeat, warm-up, device-event timing and pass rule as the other TernOCL drivers: rotate distinct buffer
//     sets until the distinct weights reach --weights-gib (default 2 GiB), >= 1 s warm-up over all sets, fp16
//     (ulp_tol=64, abs_tol=8) or rel <= 1e-3 per element, fp32 output by relative error.
// Tile parameters are OpenCL -D options: a sweep needs no rebuild.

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

// ggml block_q5_0: 32 weights of one output row n (K 32 kb .. 32 kb + 31)
struct BlockQ5_0 {
    uint16_t d;     // fp16
    uint8_t qh[4];  // bit j = bit 4 of q[j]
    uint8_t qs[16]; // low nibble = q[j] & 15, high nibble = q[j + 16] & 15
};
static_assert(sizeof(BlockQ5_0) == 22, "block_q5_0 is 22 bytes");

static int q5_q(const BlockQ5_0 &b, int j) {
    uint32_t qh;
    std::memcpy(&qh, b.qh, 4);
    const int lo = j < 16 ? (b.qs[j] & 15) : (b.qs[j - 16] >> 4);
    return lo | (int)((qh >> j) & 1u) << 4;
}

static float e4m3_to_f(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return (b & 0x80) ? -v : v;
}
// round to nearest even, saturating at 448
static uint8_t f_to_e4m3(float f) {
    const uint8_t s = std::signbit(f) ? 0x80 : 0;
    f = std::fabs(f);
    if (!(f > 0.0f)) return s;
    if (f >= 448.0f) return s | 0x7E;
    int e;
    std::frexp(f, &e);
    int E = e - 1 + 7;
    if (E < 1) {
        const int m = (int)std::nearbyint(std::ldexp(f, 9));
        return s | (uint8_t)std::min(m, 8);
    }
    int m = (int)std::nearbyint((std::ldexp(f, 7 - E) - 1.0f) * 8.0f);
    if (m == 8) m = 0, ++E;
    if (E > 15 || (E == 15 && m == 7)) return s | 0x7E;
    return s | (uint8_t)(E << 3 | m);
}

// Load-time repack of a [N][K/32] block_q5_0 matrix (ggml row n = output column n) into the kernel layout:
//   B4 [K/8, N]: word (k8, n) bits 4i.. = q(row 8 k8 + 2i) & 15, bits 16+4i.. = q(row 8 k8 + 2i + 1) & 15
//   B1 [K/32, N]: word (kb, n), register pair p (rows 32 kb + 4p .. 4p + 3), rho = p < 4 ? p : p + 4: bit 4 of q of
//                 rows 4p, 4p + 1, 4p + 2, 4p + 3 at bits (4, 20, 8, 24) + rho mod 32 (one rotate serves two registers)
//   D: fp16 [K/32, N] = d, or (fp8s) uint32 [K/128, N] with byte g = E4M3(d / scale_mul) of group 4 s + g
static void pack_q5_0(const BlockQ5_0 *blk, int K, int N, uint32_t *B4, uint32_t *B1, uint16_t *D16, uint32_t *D8,
        float scale_mul) {
    const int KB = K / 32;
#pragma omp parallel for collapse(2)
    for (int kb = 0; kb < KB; ++kb)
        for (int n = 0; n < N; ++n) {
            const BlockQ5_0 &b = blk[(size_t)n * KB + kb];
            int q[32];
            for (int j = 0; j < 32; ++j) q[j] = q5_q(b, j);
            for (int k8 = 0; k8 < 4; ++k8) {
                uint32_t w = 0;
                for (int i = 0; i < 4; ++i)
                    w |= (uint32_t)(q[8 * k8 + 2 * i] & 15) << (4 * i) | (uint32_t)(q[8 * k8 + 2 * i + 1] & 15) << (16 + 4 * i);
                B4[(size_t)(4 * kb + k8) * N + n] = w;
            }
            uint32_t w1 = 0;
            for (int p = 0; p < 8; ++p) {
                const int rho = p < 4 ? p : p + 4;
                static const int pos[4] = {4, 20, 8, 24};
                for (int t = 0; t < 4; ++t) w1 |= (uint32_t)(q[4 * p + t] >> 4) << ((pos[t] + rho) % 32);
            }
            B1[(size_t)kb * N + n] = w1;
            if (D16) D16[(size_t)kb * N + n] = b.d;
        }
    if (D8)
#pragma omp parallel for
        for (int n = 0; n < N; ++n)
            for (int s = 0; s < K / 128; ++s) {
                uint32_t w = 0;
                for (int g = 0; g < 4; ++g)
                    w |= (uint32_t)f_to_e4m3(tof(blk[(size_t)n * KB + 4 * s + g].d) / scale_mul) << (8 * g);
                D8[(size_t)s * N + n] = w;
            }
}

struct RunConfig {
    int m = 1, n = 4096, k = 4096, iters = 50, batch = 1;
    bool validate = true, distinct_sets = false, fp8s = false;
    float scale_mul = 1.0f;
    int num_sets = 0;
    double weights_gib = 2.0;
    int sgm = 0, nsg = 0, ls = 0, u = 0;  // GEMV, 0 = default
    int mt_m = 0, mt_n = 32, wg_m = 4, wg_n = 4;  // GEMM, used when mt_m > 0 or M >= 64
    std::string cl_path, extra_opts;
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

// fp32 accumulator gold from the ggml blocks; the epilogue and output cast follow in epilogue_ref()
static void compute_gold(const dt16 *A, const BlockQ5_0 *blk, float *C, int M, int K, int N) {
    const int KB = K / 32;
#pragma omp parallel for collapse(2)
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int kb = 0; kb < KB; ++kb) {
                const BlockQ5_0 &b = blk[(size_t)n * KB + kb];
                float p = 0.0f;
                for (int j = 0; j < 32; ++j) p += tof(A[(size_t)i * K + 32 * kb + j]) * (float)(q5_q(b, j) - 16);
                acc += p * tof(b.d);
            }
            C[(size_t)i * N + n] = acc;
        }
}

static bool compare(const dt16 *C, const dt16 *G, size_t n, const std::string &label, double abs_tol, uint32_t ulp_tol) {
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
            if (++bad <= 10) std::cout << "\tidx " << i << " data " << act << " gold " << des << "\n";
        }
    }
    std::cout << label << ": max abs diff " << max_abs << " (idx " << abs_idx << "), max ULP diff " << max_ulp
              << " (idx " << ulp_idx << "), pass rate " << 100.0 * (n - bad) / n << "%\n";
    return bad == 0;
}

static std::string read_file(const std::string &p) {
    std::ifstream f(p);
    if (!f) { std::cerr << "cannot open " << p << "\n"; std::exit(1); }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void default_tiles(RunConfig &c) {
    if (c.sgm == 0) c.sgm = c.m == 1 ? 1 : (c.m <= 2 ? 2 : (c.m <= 4 ? 4 : 8));
    if (c.nsg == 0) c.nsg = 2;
    if (c.ls == 0) c.ls = c.n <= 8192 ? 4 : 2;
    c.ls = std::max(1, std::min(c.ls, c.k / 128));
    if (c.u == 0) c.u = 2;
}

static void run(RunConfig cfg) {
    const int M = cfg.m, N = cfg.n, K = cfg.k, Bn = cfg.batch;
    if (K % 128 || N % 16) { std::cerr << "need K % 128 == 0 and N % 16 == 0\n"; std::exit(1); }
    if (Bn < 1 || (Bn > 1 && cfg.epi.needs_other())) { std::cerr << "--batch B >= 1, not with --postop 1|2\n"; std::exit(1); }
    const bool mt = cfg.mt_m > 0 || M >= 64;
    if (mt && cfg.mt_m == 0) cfg.mt_m = 32;
    default_tiles(cfg);
    if (dt_is_bf16()) { std::cerr << "fp16 activations only\n"; std::exit(1); }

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

    std::cout << "Device: " << name << "\nProblem: M=" << M << " N=" << N << " K=" << K << " batch=" << Bn
              << " Q5_0 numbers, scales "
              << (cfg.fp8s ? "E4M3" : "fp16") << " (group 32), epilogue=" << cfg.epi.name() << "\n";
    if (mt)
        std::cout << "Tile (mt): sg " << cfg.mt_m << "x" << cfg.mt_n << ", wg " << cfg.wg_m << "x" << cfg.wg_n
                  << " sub-groups, 256 GRF\n";
    else
        std::cout << "Tile: sg_m=" << cfg.sgm << " wg_n=" << 16 * cfg.nsg << " (nsg=" << cfg.nsg << ") ls=" << cfg.ls
                  << " u=" << cfg.u << "\n";

    std::string src = read_file(cfg.cl_path);
    const char *srcp = src.c_str();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &srcp, nullptr, &err);
    CL_CHECK(err);
    std::ostringstream sm;
    sm << std::scientific << std::setprecision(9) << cfg.scale_mul;
    std::string opts = std::string("-cl-std=CL3.0") + (cfg.fp8s ? " -DFP8S -DSCALE_MUL=" + sm.str() + "f" : "")
            + " -DSGM=" + std::to_string(cfg.sgm) + " -DNSG_N=" + std::to_string(cfg.nsg) + " -DLS="
            + std::to_string(cfg.ls) + " -DU=" + std::to_string(cfg.u) + " -DMT_M=" + std::to_string(cfg.mt_m ? cfg.mt_m : 32)
            + " -DMT_N=" + std::to_string(cfg.mt_n) + " -DWG_M=" + std::to_string(cfg.wg_m) + " -DWG_N="
            + std::to_string(cfg.wg_n) + (mt ? " -cl-intel-256-GRF-per-thread" : "") + cfg.epi.opts() + " -I "
            + cfg.cl_path.substr(0, cfg.cl_path.find_last_of('/') + 1) + ". " + cfg.extra_opts;
    err = clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS || cfg.print_build_log) {
        size_t len = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
        std::string log(len, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
        std::cout << "Build options: " << opts << "\nBuild log:\n" << log << "\n";
        CL_CHECK(err);
    }
    cl_kernel kern = clCreateKernel(prog, mt ? "q5_fp16_upcvt_gemm_mt" : "q5_fp16_upcvt_gemv", &err);
    CL_CHECK(err);

    const Epilogue &ep = cfg.epi;
    const size_t os = ep.out_size();
    // per matrix (1) and per set of Bn matrices laid back to back
    const size_t KB = K / 32, size_a1 = (size_t)M * K, size_c1 = (size_t)M * N;
    const size_t n_b41 = (size_t)(K / 8) * N, n_b11 = KB * N, nblk1 = KB * N;
    const size_t d_bytes1 = cfg.fp8s ? (size_t)(K / 128) * N * 4 : KB * N * 2;
    const size_t size_a = size_a1 * Bn, size_c = size_c1 * Bn, n_b4 = n_b41 * Bn, n_b1 = n_b11 * Bn, d_bytes = d_bytes1 * Bn;
    const double wbytes_set = n_b4 * 4.0 + n_b1 * 4.0 + d_bytes;
    const double bytes_set = size_a * 2.0 + wbytes_set + size_c * (double)os
            + (ep.needs_other() ? size_c * 2.0 : 0.0) + (ep.needs_bias() ? N * (double)os : 0.0);
    const int sets = cfg.num_sets > 0 ? cfg.num_sets : std::max(1, (int)std::ceil(cfg.weights_gib * (1 << 30) / wbytes_set));
    std::cout << "Per-set bytes: " << bytes_set / (1 << 20) << " MiB (weights " << wbytes_set / (1 << 20) << " MiB, "
              << std::setprecision(3) << 8.0 * wbytes_set / ((double)K * N) << " bits/weight); using " << sets
              << " distinct sets -> weights " << std::fixed << wbytes_set * sets / (1 << 30) << " GiB\n";

    std::vector<dt16> A(size_a), Oth;
    std::vector<BlockQ5_0> blk(nblk1 * Bn);
    std::vector<uint32_t> B4(n_b4), B1(n_b1), D8(cfg.fp8s ? d_bytes / 4 : 0);
    std::vector<uint16_t> D16(cfg.fp8s ? 0 : KB * N * Bn);
    std::vector<unsigned char> Bias, Ch(size_c * os);
    static std::mt19937 egen(std::random_device{}());
    auto fill = [&] {
#pragma omp parallel for
        for (size_t i = 0; i < size_a; ++i) A[i] = fromf(rnd_f(-1.0f, 1.0f));
#pragma omp parallel for
        for (size_t i = 0; i < blk.size(); ++i) {
            BlockQ5_0 &b = blk[i];
            const uint32_t qh = rnd_u32();
            std::memcpy(b.qh, &qh, 4);
            for (int j = 0; j < 16; j += 4) {
                const uint32_t r = rnd_u32();
                std::memcpy(&b.qs[j], &r, 4);
            }
            // fp16: d in [2^-8, 2^-4); fp8s: E4M3 codes 0x08..0x2F (2^-6 .. 0.94) x scale_mul, so E4M3-exact
            b.d = cfg.fp8s ? fromf(e4m3_to_f((uint8_t)(0x08 + rnd_u32() % 0x28)) * cfg.scale_mul)
                           : fromf(std::ldexp(rnd_f(1.0f, 16.0f), -8));
        }
        for (int b = 0; b < Bn; ++b)
            pack_q5_0(blk.data() + b * nblk1, K, N, B4.data() + b * n_b41, B1.data() + b * n_b11,
                    cfg.fp8s ? nullptr : D16.data() + b * KB * N, cfg.fp8s ? D8.data() + b * d_bytes1 / 4 : nullptr,
                    cfg.scale_mul);
        fill_epilogue_inputs(ep, Oth, Bias, M, N, egen);
    };
    fill();

    const int ngold = (cfg.validate && cfg.distinct_sets) ? sets : 1;
    std::vector<std::vector<unsigned char>> gold(cfg.validate ? ngold : 0);
    std::vector<float> acc_gold;
    auto make_gold = [&](std::vector<unsigned char> &g) {
        acc_gold.resize(size_c);
        g.resize(size_c * os);
        for (int b = 0; b < Bn; ++b) {
            compute_gold(A.data() + b * size_a1, blk.data() + b * nblk1, acc_gold.data() + b * size_c1, M, K, N);
            epilogue_ref(ep, acc_gold.data() + b * size_c1, Oth.data(), Bias.data(), g.data() + b * size_c1 * os, M, N);
        }
    };
    if (cfg.validate) make_gold(gold[0]);

    cl_mem dummy = clCreateBuffer(ctx, CL_MEM_READ_ONLY, 64, nullptr, &err);
    CL_CHECK(err);
    std::vector<cl_mem> dA(sets), dB4(sets), dB1(sets), dD(sets), dC(sets), dO(sets, dummy), dBias(sets, dummy);
    auto mk = [&](const void *p, size_t bytes) {
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, const_cast<void *>(p), &err);
        CL_CHECK(err);
        return m;
    };
    for (int s = 0; s < sets; ++s) {
        if (cfg.distinct_sets && s > 0) {
            fill();
            if (cfg.validate) make_gold(gold[s]);
        }
        dA[s] = mk(A.data(), size_a * 2);
        dB4[s] = mk(B4.data(), n_b4 * 4);
        dB1[s] = mk(B1.data(), n_b1 * 4);
        dD[s] = mk(cfg.fp8s ? (const void *)D8.data() : (const void *)D16.data(), d_bytes);
        dC[s] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_c * os, nullptr, &err);
        CL_CHECK(err);
        if (ep.needs_other()) dO[s] = mk(Oth.data(), size_c * 2);
        if (ep.needs_bias()) dBias[s] = mk(Bias.data(), Bias.size());
        const cl_uchar zero = 0;
        CL_CHECK(clEnqueueFillBuffer(q, dC[s], &zero, 1, 0, size_c * os, 0, nullptr, nullptr));
    }
    CL_CHECK(clFinish(q));

    const size_t wg_n = 16 * cfg.nsg;
    size_t local[3] = {wg_n * cfg.ls, 1, 1};
    size_t global[3] = {((N + wg_n - 1) / wg_n) * local[0], (size_t)((M + cfg.sgm - 1) / cfg.sgm), (size_t)Bn};
    if (mt) {
        const size_t tn = (size_t)cfg.mt_n * cfg.wg_n, tm = (size_t)cfg.mt_m * cfg.wg_m;
        local[0] = 16 * cfg.wg_n * cfg.wg_m;
        global[0] = ((N + tn - 1) / tn) * local[0];
        global[1] = (M + tm - 1) / tm;
    }
    std::cout << "Global: {" << global[0] << ", " << global[1] << ", " << global[2] << "} Local: {" << local[0] << ", "
              << local[1] << ", 1}\n";

    double dev_ns = 0.0, host_ms = 0.0;
    int timed = 0;
    // BKM: warm up in rounds over all sets for >= g_warm_ms before timing
    const auto w0 = std::chrono::steady_clock::now();
    int warm = sets;
    for (int it = 0; it < warm + cfg.iters; ++it) {
        if (it == warm && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < g_warm_ms)
            warm += sets;
        const int s = it % sets;
        const cl_mem args[7] = {dA[s], dB4[s], dB1[s], dD[s], dC[s], dO[s], dBias[s]};
        for (int a = 0; a < 7; ++a) CL_CHECK(clSetKernelArg(kern, a, sizeof(cl_mem), &args[a]));
        CL_CHECK(clSetKernelArg(kern, 7, sizeof(int), &M));
        CL_CHECK(clSetKernelArg(kern, 8, sizeof(int), &N));
        CL_CHECK(clSetKernelArg(kern, 9, sizeof(int), &K));
        cl_event e;
        auto t0 = std::chrono::high_resolution_clock::now();
        CL_CHECK(clEnqueueNDRangeKernel(q, kern, 3, nullptr, global, local, 0, nullptr, &e));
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
        const double bytes = ((double)M * K * 2 + (double)M * N * os + (ep.needs_other() ? (double)M * N * 2 : 0.0)) * Bn
                + wbytes_set + (ep.needs_bias() ? (double)N * os : 0.0);
        const double gib = 1024.0 * 1024.0 * 1024.0, flop = 2.0 * M * N * K * Bn;
        std::cout << std::fixed << std::setprecision(5) << "Avg host  time: " << hms << " ms\n"
                  << "Avg dev   time: " << dms << " ms (" << flop / (dms * 1e-3) / 1e9 << " GFLOPS, "
                  << bytes / (dms * 1e-3) / gib << " GiB/s)\n"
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
            if (!cfg.distinct_sets && s > 0 && std::memcmp(Ch.data(), C0.data(), size_c * os) == 0)
                ok = true;
            else if (ep.out_f32)
                ok = compare_f32((const float *)Ch.data(), (const float *)g.data(), size_c, label);
            else
                ok = compare((const dt16 *)Ch.data(), (const dt16 *)g.data(), size_c, label, ep.abs_tol(), ep.ulp_tol());
            if (s == 0) C0 = Ch;
            passed += ok;
            if (!ok) std::cout << "FAILED at set " << s << "\n";
            if (!cfg.distinct_sets && s == 0 && !ok) break;
        }
        std::cout << "Validation summary: " << passed << "/" << sets << " sets PASSED\n";
    }

    for (int s = 0; s < sets; ++s) {
        clReleaseMemObject(dA[s]); clReleaseMemObject(dB4[s]); clReleaseMemObject(dB1[s]);
        clReleaseMemObject(dD[s]); clReleaseMemObject(dC[s]);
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
    cfg.cl_path = cfg.cl_path.substr(0, cfg.cl_path.find_last_of('/') + 1) + "q5_fp16_upcvt.cl";
    auto ival = [&](int &i) { return std::atoi(argv[++i]); };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--m" && i + 1 < argc) cfg.m = ival(i);
        else if (a == "--n" && i + 1 < argc) cfg.n = ival(i);
        else if (a == "--k" && i + 1 < argc) cfg.k = ival(i);
        else if (a == "--batch" && i + 1 < argc) cfg.batch = ival(i);
        else if (a == "--fp8s") cfg.fp8s = true;
        else if (a == "--scale-mul" && i + 1 < argc) cfg.scale_mul = (float)std::atof(argv[++i]);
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
                      << " [--m M] [--n N] [--k K] [--batch B] [--fp8s [--scale-mul P]] [--iters N] [--no-validate] [--distinct-sets]\n"
                         "       [--sets N | --weights-gib G] [--sgm 1|2|4|8] [--wgn W | --nsg S] [--ls L] [--u U]\n"
                         "       [--mt-m 8k --mt-n 16k --wg-m W --wg-n W] [--cl file.cl] [--opts \"-D...\"] [--build-log]\n"
                         "       [--postop 0|1|2|3|4] [--out-f32]   epilogue: 0 none, 1 silu(acc)*other,\n"
                         "       2 acc+other, 3 acc+bias[n], 4 sigmoid(acc); --out-f32 = fp32 C/bias (logits)\n";
            return a == "-h" || a == "--help" ? 0 : 1;
        }
    }
    run(cfg);
    return 0;
}
