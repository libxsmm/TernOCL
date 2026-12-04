// Standalone OpenCL driver for bitcos_panel_f16.cl: BITCOS ternary weights decoded panel by panel into an
// L3-sized int2 scratch, each panel multiplied by the fp16/bf16 DPAS GEMM (int2_fp16_upcvt_gemm_mt).
//   - A (--dtype fp16|bf16) in [-5, 5], weights random ternary at zero density --z packed as pack_bitcos +
//     sign interleave (common/bitcos.hpp), SB DT in [0.75, 15.75];
//   - panel width: --panel N, else the widest multiple of the work-group tile width whose int2 panel fits
//     --panel-mib, balanced over the panels;
//   - host gold: fp32 accumulate per 128-group x scale, epilogue, cast to DT; the last panel's B2 of set 0
//     is also checked word for word against the host-encoded int2 codes;
//   - A, the weights (BITCOS buffer + SB + slice ranks), C and the epilogue inputs rotate over enough sets to
//     reach --weights-gib, so all of them stream from memory; only the int2 panel scratch is shared. Device-event
//     timing of the decode and GEMM kernels separately;
//   - xetla_buff_cmp pass rule: fp16 (ulp 64, abs 8), bf16 (32, 16), or rel <= 1e-3.

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bitcos.hpp"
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
    int m = 1024, n = 5120, k = 17408, iters = 20;
    double z = 0.40;
    bool validate = true, distinct_sets = false, fp8s = false;
    int num_sets = 0;
    double weights_gib = 2.0;
    int mt_m = 32, mt_n = 32, wg_m = 4, wg_n = 4;
    int panel = 0, ks = 8, dwg = 4;
    double panel_mib = 6.0;
    Epilogue epi;
    std::string cl_path, extra_opts;
    bool print_build_log = false;
};

static float rnd_f(float lo, float hi) {
    static thread_local std::mt19937 gen(std::random_device{}());
    return std::uniform_real_distribution<float>(lo, hi)(gen);
}

// fp32 accumulator gold from the decoded codes; epilogue_ref() follows
static void compute_gold(const dt16 *A, const Bitcos &b, const dt16 *S, float *C, int M) {
    const int K = b.K, N = b.N;
#pragma omp parallel
    {
        std::vector<int8_t> codes(K);
#pragma omp for schedule(dynamic, 16)
        for (int j = 0; j < N; ++j) {
            bitcos_decode_col(b, j, codes.data());
            for (int i = 0; i < M; ++i) {
                float acc = 0.0f;
                for (int g = 0; g < K / kGS; ++g) {
                    float partial = 0.0f;
                    for (int p = 0; p < kGS; ++p) {
                        const int k = g * kGS + p;
                        if (codes[k]) partial += tof(A[(size_t)i * K + k]) * (float)codes[k];
                    }
                    acc += partial * tof(S[(size_t)g * N + j]);
                }
                C[(size_t)i * N + j] = acc;
            }
        }
    }
}

// non-zeros of column n above each K-slice boundary sl * ss * 128, sl = 1 .. ks - 1
static std::vector<uint32_t> slice_ranks(const Bitcos &b, int ks, int ss) {
    std::vector<uint32_t> r((size_t)std::max(ks - 1, 1) * b.N);
#pragma omp parallel for
    for (int n = 0; n < b.N; ++n) {
        uint32_t c = 0;
        int kp = 0;
        for (int sl = 1; sl < ks; ++sl) {
            for (; kp < sl * ss * kGS / 32; ++kp) c += __builtin_popcount(b.buf[(size_t)kp * b.N + n]);
            r[(size_t)(sl - 1) * b.N + n] = c;
        }
    }
    return r;
}

// XeTLA int2 words of panel columns [p0, p0 + np): row 16 kp + j of column n at bits 2j, +1 -> 1, -1 -> 3
static std::vector<uint32_t> encode_panel(const Bitcos &b, int p0, int np) {
    const int K = b.K;
    std::vector<uint32_t> w((size_t)(K / 16) * np, 0u);
#pragma omp parallel
    {
        std::vector<int8_t> codes(K);
#pragma omp for
        for (int c = 0; c < np; ++c) {
            bitcos_decode_col(b, p0 + c, codes.data());
            for (int k = 0; k < K; ++k)
                if (codes[k]) w[(size_t)(k / 16) * np + c] |= (codes[k] > 0 ? 1u : 3u) << (2 * (k % 16));
        }
    }
    return w;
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

static double ev_ns(cl_event e) {
    cl_ulong st, en;
    CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof st, &st, nullptr));
    CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof en, &en, nullptr));
    return (double)(en - st);
}

static void run(RunConfig cfg) {
    const int M = cfg.m, N = cfg.n, K = cfg.k;
    if (K % kGS || N % 16 || cfg.mt_m % 8 || cfg.mt_n % 16 || cfg.panel % 16) {
        std::cerr << "need K % 128 == 0, N % 16 == 0, mt_m % 8 == 0, mt_n % 16 == 0, panel % 16 == 0\n";
        std::exit(1);
    }
    const int tn = cfg.mt_n * cfg.wg_n, tm = cfg.mt_m * cfg.wg_m;
    int np = cfg.panel;
    if (np == 0) {
        const double col_bytes = K / 4.0;
        const int npmax = std::max(tn, (int)(cfg.panel_mib * (1 << 20) / col_bytes) / tn * tn);
        const int panels = (N + npmax - 1) / npmax;
        np = ((N + panels - 1) / panels + tn - 1) / tn * tn;
    }
    np = std::min(np, N);
    const int npanels = (N + np - 1) / np;
    const int nsteps = K / kGS, ss = (nsteps + cfg.ks - 1) / cfg.ks, ks = (nsteps + ss - 1) / ss;

    cl_platform_id plats[8];
    cl_uint nplat = 0;
    CL_CHECK(clGetPlatformIDs(8, plats, &nplat));
    cl_device_id dev = nullptr;
    for (cl_uint i = 0; i < nplat && !dev; ++i)
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) dev = nullptr;
    if (!dev) { std::cerr << "no OpenCL GPU\n"; std::exit(1); }
    char name[256];
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr));
    cl_ulong l3 = 0;
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof l3, &l3, nullptr));
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CL_CHECK(err);
    const size_t size_b2 = (size_t)(K / 16) * np;
    std::cout << "Device: " << name << " (L3 " << (l3 >> 20) << " MiB)\n"
              << "Problem: M=" << M << " N=" << N << " K=" << K << " z=" << cfg.z << " dtype=" << dt_name()
              << " epilogue=" << cfg.epi.name() << "\n"
              << "Panels: " << npanels << " x " << np << " columns, int2 panel " << std::setprecision(4)
              << size_b2 * 4.0 / (1 << 20) << " MiB; decode " << ks << " K slices x " << ss << " steps\n"
              << "Tile (mt): sg " << cfg.mt_m << "x" << cfg.mt_n << ", wg " << cfg.wg_m << "x" << cfg.wg_n
              << " sub-groups, 256 GRF\n";

    std::string src = read_file(cfg.cl_path);
    const char *srcp = src.c_str();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &srcp, nullptr, &err);
    CL_CHECK(err);
    std::string opts = std::string("-cl-std=CL3.0 -DSIGN_IL") + (dt_is_bf16() ? " -DBF16" : "") + (cfg.fp8s ? " -DFP8S" : "") + " -DMT_M="
            + std::to_string(cfg.mt_m) + " -DMT_N=" + std::to_string(cfg.mt_n) + " -DWG_M=" + std::to_string(cfg.wg_m)
            + " -DWG_N=" + std::to_string(cfg.wg_n) + " -cl-intel-256-GRF-per-thread" + cfg.epi.opts() + " -I "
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
    cl_kernel kd = clCreateKernel(prog, "bitcos_to_int2_panel", &err);
    CL_CHECK(err);
    cl_kernel kg = clCreateKernel(prog, "bitcos_panel_gemm_mt", &err);
    CL_CHECK(err);

    const Epilogue &ep = cfg.epi;
    const size_t os = ep.out_size();
    const size_t size_a = (size_t)M * K, size_c = (size_t)M * N, size_sb = (size_t)(K / kGS) * N;
    // --fp8s: E4M3 step pairs [ceil(K/256), N, 2] on the device; SB keeps their exact DT values for the gold
    const size_t size_s8 = (size_t)((K / kGS + 1) / 2) * N * 2;
    std::vector<uint8_t> S8(cfg.fp8s ? size_s8 : 0);
    const size_t sb_dev = cfg.fp8s ? size_s8 : size_sb * 2;
    std::vector<dt16> A(size_a), SB(size_sb), Oth;
    std::vector<unsigned char> Bias, Ch(size_c * os);
    static std::mt19937 egen(std::random_device{}());
    Bitcos B, BI;  // BI: sign-interleaved device copy (gold decodes B)
    std::vector<uint32_t> SR;
    uint64_t seed = std::random_device{}();
    auto fill = [&] {
#pragma omp parallel for
        for (size_t i = 0; i < size_a; ++i) A[i] = fromf(rnd_f(-5.0f, 5.0f));
        fill_epilogue_inputs(ep, Oth, Bias, M, N, egen);
        for (size_t i = 0; i < size_sb; ++i) SB[i] = fromf(rnd_f(0.0f, 15.0f) + 0.75f);
        if (cfg.fp8s)
            for (size_t g = 0; g < (size_t)(K / kGS); ++g)
                for (size_t n = 0; n < (size_t)N; ++n) {
                    // positive E4M3 codes 0x30..0x57: 0.5 .. 15
                    const uint8_t b = (uint8_t)(0x30 + (uint32_t)rnd_f(0.0f, 40.0f) % 0x28);
                    S8[((g / 2) * N + n) * 2 + g % 2] = b;
                    const int e = (b >> 3) & 15, m = b & 7;
                    SB[g * N + n] = fromf(e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6));
                }
        B = bitcos_random(K, N, cfg.z, seed++);
        BI = bitcos_interleave_signs(B);
        SR = slice_ranks(B, ks, ss);
    };
    fill();
    const double wbytes_set = (double)BI.bytes() + sb_dev + SR.size() * 4.0;
    const double sbytes_set = wbytes_set + size_a * 2.0 + size_c * os + Oth.size() * 2.0 + Bias.size();
    const int sets = cfg.num_sets > 0 ? cfg.num_sets
                                      : std::max(1, (int)std::ceil(cfg.weights_gib * (1 << 30) / sbytes_set));
    std::cout << "BITCOS: measured z " << bitcos_zero_density(B) << ", " << 8.0 * BI.bytes() / ((double)K * N)
              << " bits/weight (+scales); weights " << wbytes_set / (1 << 20) << " MiB/set, A+B+C+epilogue "
              << sbytes_set / (1 << 20) << " MiB/set, " << sets << " rotating sets\n";

    const int ngold = (cfg.validate && cfg.distinct_sets) ? sets : 1;
    std::vector<std::vector<unsigned char>> gold(cfg.validate ? ngold : 0);
    std::vector<float> acc_gold;
    std::vector<uint32_t> b2_gold;
    auto make_gold = [&](std::vector<unsigned char> &g) {
        acc_gold.resize(size_c);
        compute_gold(A.data(), B, SB.data(), acc_gold.data(), M);
        g.resize(size_c * os);
        epilogue_ref(ep, acc_gold.data(), Oth.data(), Bias.data(), g.data(), M, N);
    };
    if (cfg.validate) {
        make_gold(gold[0]);
        const int pl = (npanels - 1) * np;
        b2_gold = encode_panel(B, pl, std::min(np, N - pl));
    }

    cl_mem dummy = clCreateBuffer(ctx, CL_MEM_READ_ONLY, 64, nullptr, &err);
    CL_CHECK(err);
    // the int2 panel scratch is the only buffer shared across sets
    cl_mem dB2 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_b2 * 4, nullptr, &err);
    CL_CHECK(err);
    const cl_uchar junk = 0x5a;
    std::vector<cl_mem> dA(sets), dC(sets), dO(sets, dummy), dBias(sets, dummy), dB(sets), dSB(sets), dSR(sets);
    for (int s = 0; s < sets; ++s) {
        if (cfg.distinct_sets && s > 0) {
            fill();
            if (cfg.validate) make_gold(gold[s]);
        }
        dA[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size_a * 2, A.data(), &err);
        CL_CHECK(err);
        dC[s] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_c * os, nullptr, &err);
        CL_CHECK(err);
        CL_CHECK(clEnqueueFillBuffer(q, dC[s], &junk, 1, 0, size_c * os, 0, nullptr, nullptr));
        if (ep.needs_other()) {
            dO[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size_c * 2, Oth.data(), &err);
            CL_CHECK(err);
        }
        if (ep.needs_bias()) {
            dBias[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Bias.size(), Bias.data(), &err);
            CL_CHECK(err);
        }
        dB[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, BI.bytes(), (void *)BI.buf.data(), &err);
        CL_CHECK(err);
        dSB[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sb_dev,
                cfg.fp8s ? (void *)S8.data() : (void *)SB.data(), &err);
        CL_CHECK(err);
        dSR[s] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, SR.size() * 4, SR.data(), &err);
        CL_CHECK(err);
    }
    CL_CHECK(clEnqueueFillBuffer(q, dB2, &junk, 1, 0, size_b2 * 4, 0, nullptr, nullptr));
    CL_CHECK(clFinish(q));

    const size_t dlocal[2] = {(size_t)16 * cfg.dwg, 1};
    const size_t glocal[2] = {(size_t)16 * cfg.wg_n * cfg.wg_m, 1};
    // one pass over all panels; adds the decode / GEMM device times
    auto pass = [&](int s, double &dec_ns, double &gemm_ns) {
        std::vector<cl_event> ev;
        for (int p = 0; p < npanels; ++p) {
            const int p0 = p * np, pn = std::min(np, N - p0);
            const size_t dglobal[2] = {(size_t)((pn / 16 + cfg.dwg - 1) / cfg.dwg) * dlocal[0], (size_t)ks};
            const size_t gglobal[2] = {(size_t)((pn + tn - 1) / tn) * glocal[0], (size_t)((M + tm - 1) / tm)};
            CL_CHECK(clSetKernelArg(kd, 0, sizeof(cl_mem), &dB[s]));
            CL_CHECK(clSetKernelArg(kd, 1, sizeof(cl_mem), &dSR[s]));
            CL_CHECK(clSetKernelArg(kd, 2, sizeof(cl_mem), &dB2));
            CL_CHECK(clSetKernelArg(kd, 3, sizeof(int), &N));
            CL_CHECK(clSetKernelArg(kd, 4, sizeof(int), &K));
            CL_CHECK(clSetKernelArg(kd, 5, sizeof(int), &p0));
            CL_CHECK(clSetKernelArg(kd, 6, sizeof(int), &pn));
            CL_CHECK(clSetKernelArg(kd, 7, sizeof(int), &ss));
            cl_event e1, e2;
            CL_CHECK(clEnqueueNDRangeKernel(q, kd, 2, nullptr, dglobal, dlocal, 0, nullptr, &e1));
            const cl_mem args[6] = {dA[s], dB2, dSB[s], dC[s], dO[s], dBias[s]};
            for (int a = 0; a < 6; ++a) CL_CHECK(clSetKernelArg(kg, a, sizeof(cl_mem), &args[a]));
            const int iargs[5] = {M, N, K, p0, pn};
            for (int a = 0; a < 5; ++a) CL_CHECK(clSetKernelArg(kg, 6 + a, sizeof(int), &iargs[a]));
            CL_CHECK(clEnqueueNDRangeKernel(q, kg, 2, nullptr, gglobal, glocal, 0, nullptr, &e2));
            ev.push_back(e1);
            ev.push_back(e2);
        }
        CL_CHECK(clWaitForEvents((cl_uint)ev.size(), ev.data()));
        for (size_t i = 0; i < ev.size(); ++i) {
            (i % 2 ? gemm_ns : dec_ns) += ev_ns(ev[i]);
            clReleaseEvent(ev[i]);
        }
    };

    double dec_ns = 0.0, gemm_ns = 0.0, d0, g0;
    // BKM: warm up in rounds over all sets for >= g_warm_ms before timing
    for (const auto w0 = std::chrono::steady_clock::now();
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < g_warm_ms;)
        for (int s = 0; s < sets; ++s) pass(s, d0, g0);
    for (int it = 0; it < cfg.iters; ++it) pass(it % sets, dec_ns, gemm_ns);
    if (cfg.iters) {
        const double dms = dec_ns / 1e6 / cfg.iters, gms = gemm_ns / 1e6 / cfg.iters, tms = dms + gms;
        const double flop = 2.0 * M * N * K;
        std::cout << std::fixed << std::setprecision(5) << "Avg dev   decode: " << dms << " ms\n"
                  << "Avg dev   gemm  : " << gms << " ms (" << flop / (gms * 1e-3) / 1e9 << " GFLOPS)\n"
                  << "Avg dev   time  : " << tms << " ms (" << flop / (tms * 1e-3) / 1e9 << " GFLOPS)\n";
    }

    if (cfg.validate) {
        int passed = 0;
        std::vector<unsigned char> C0;
        for (int s = 0; s < sets; ++s) {  // every set was run in the warm-up
            if (s == 0) {
                pass(0, d0, g0);
                std::vector<uint32_t> b2(b2_gold.size());
                CL_CHECK(clEnqueueReadBuffer(q, dB2, CL_TRUE, 0, b2.size() * 4, b2.data(), 0, nullptr, nullptr));
                const size_t bad = b2.size() - std::inner_product(b2.begin(), b2.end(), b2_gold.begin(), (size_t)0,
                        std::plus<>(), std::equal_to<>());
                std::cout << "B2 (last panel, set 0): " << bad << " / " << b2.size() << " words differ\n";
                if (bad) { std::cout << "FAILED decode\n"; break; }
            }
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
        clReleaseMemObject(dB[s]); clReleaseMemObject(dSB[s]); clReleaseMemObject(dSR[s]);
        clReleaseMemObject(dA[s]); clReleaseMemObject(dC[s]);
        if (dO[s] != dummy) clReleaseMemObject(dO[s]);
        if (dBias[s] != dummy) clReleaseMemObject(dBias[s]);
    }
    clReleaseMemObject(dB2);
    clReleaseMemObject(dummy);
    clReleaseKernel(kd); clReleaseKernel(kg); clReleaseProgram(prog);
    clReleaseCommandQueue(q); clReleaseContext(ctx);
}

int main(int argc, char **argv) {
    RunConfig cfg;
    cfg.cl_path = std::string(argv[0]);
    cfg.cl_path = cfg.cl_path.substr(0, cfg.cl_path.find_last_of('/') + 1) + "bitcos_panel_f16.cl";
    auto ival = [&](int &i) { return std::atoi(argv[++i]); };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--m" && i + 1 < argc) cfg.m = ival(i);
        else if (a == "--n" && i + 1 < argc) cfg.n = ival(i);
        else if (a == "--k" && i + 1 < argc) cfg.k = ival(i);
        else if (a == "--z" && i + 1 < argc) cfg.z = std::atof(argv[++i]);
        else if (a == "--dtype" && i + 1 < argc) {
            const std::string d = argv[++i];
            if (d != "fp16" && d != "bf16") { std::cerr << "--dtype fp16|bf16\n"; return 1; }
            dt_is_bf16() = d == "bf16";
        }
        else if (a == "--postop" && i + 1 < argc) {
            cfg.epi.postop = ival(i);
            if (cfg.epi.postop < 0 || cfg.epi.postop > 4) { std::cerr << "--postop 0..4\n"; return 1; }
        }
        else if (a == "--out-f32") cfg.epi.out_f32 = true;
        else if (a == "--iters" && i + 1 < argc) cfg.iters = ival(i);
        else if (a == "--sets" && i + 1 < argc) cfg.num_sets = ival(i);
        else if (a == "--weights-gib" && i + 1 < argc) cfg.weights_gib = std::atof(argv[++i]);
        else if (a == "--warm-ms" && i + 1 < argc) g_warm_ms = std::atof(argv[++i]);
        else if (a == "--no-validate") cfg.validate = false;
        else if (a == "--distinct-sets") cfg.distinct_sets = true;
        else if (a == "--fp8s") cfg.fp8s = true;
        else if (a == "--mt-m" && i + 1 < argc) cfg.mt_m = ival(i);
        else if (a == "--mt-n" && i + 1 < argc) cfg.mt_n = ival(i);
        else if (a == "--wg-m" && i + 1 < argc) cfg.wg_m = ival(i);
        else if (a == "--wg-n" && i + 1 < argc) cfg.wg_n = ival(i);
        else if (a == "--panel" && i + 1 < argc) cfg.panel = ival(i);
        else if (a == "--panel-mib" && i + 1 < argc) cfg.panel_mib = std::atof(argv[++i]);
        else if (a == "--ks" && i + 1 < argc) cfg.ks = ival(i);
        else if (a == "--dwg" && i + 1 < argc) cfg.dwg = ival(i);
        else if (a == "--cl" && i + 1 < argc) cfg.cl_path = argv[++i];
        else if (a == "--opts" && i + 1 < argc) cfg.extra_opts = argv[++i];
        else if (a == "--build-log") cfg.print_build_log = true;
        else {
            std::cout << "usage: " << argv[0]
                      << " [--m M] [--n N] [--k K] [--z Z] [--dtype fp16|bf16] [--postop 0..4] [--out-f32]\n"
                         "  [--iters I] [--sets S | --weights-gib G] [--no-validate] [--distinct-sets] [--fp8s (E4M3 scales)]\n"
                         "  [--mt-m 32] [--mt-n 32] [--wg-m 4] [--wg-n 4]\n"
                         "  [--panel NP | --panel-mib 6] [--ks 8 (decode K slices)] [--dwg 4 (decode sub-groups/WG)]\n"
                         "  [--cl path] [--opts \"...\"] [--build-log]\n";
            return a == "-h" || a == "--help" ? 0 : 1;
        }
    }
    run(cfg);
    return 0;
}
