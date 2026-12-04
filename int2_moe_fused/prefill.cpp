// Driver for the fused int2 MoE prefill (int2_moe_fused.cl): T tokens routed to TOPK of E random ternary int2
// experts (int2_moe/prefill.cpp's experts, skewed routing and host reference on the first --check tokens),
// X / O and the weights rotated over SETS layers, device-event timing of route / gate_up / down_combine /
// finalize.
//
//   make CXX=g++ && cd build && ./int2_moe_fused_ocl --t 1024
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "dt16.hpp"

#define CL_CHECK(x)                                                                         \
    do {                                                                                    \
        cl_int e_ = (x);                                                                    \
        if (e_ != CL_SUCCESS) {                                                             \
            std::cerr << #x << " failed: " << e_ << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

constexpr int kGS = 128;

struct Tile {
    int mt_m = 32, mt_n = 32, wg_m = 2, wg_n = 4;
    std::string opts() const {
        return " -DMT_M=" + std::to_string(mt_m) + " -DMT_N=" + std::to_string(mt_n) + " -DWG_M=" + std::to_string(wg_m) +
               " -DWG_N=" + std::to_string(wg_n) + " -cl-intel-256-GRF-per-thread";
    }
};

static std::string read_file(const std::string &p) {
    std::ifstream f(p);
    if (!f) {
        std::cerr << "cannot read " << p << "\n";
        std::exit(1);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static int code_to_value(uint32_t c) { return (int)(int8_t)((int8_t)(c << 6) >> 6); }

struct Proj {
    int E, K, N;
    std::vector<uint32_t> B;
    std::vector<dt16> S;
    size_t b_words() const { return (size_t)E * (K / 16) * N; }
    size_t s_elems() const { return (size_t)E * (K / kGS) * N; }
    float w(int e, int k, int n) const {
        const uint32_t word = B[((size_t)e * (K / 16) + k / 16) * N + n];
        return code_to_value((word >> (2 * (k % 16))) & 3u) * tof(S[((size_t)e * (K / kGS) + k / kGS) * N + n]);
    }
};

static void fill_proj(Proj &p, std::mt19937 &rng) {
    p.B.resize(p.b_words());
    p.S.resize(p.s_elems());
    std::uniform_int_distribution<uint32_t> u32;
    std::uniform_real_distribution<float> us(0.005f, 0.05f);
    for (auto &w : p.B) {
        const uint32_t r1 = u32(rng), r2 = u32(rng);
        w = (r1 & 0x55555555u) | (((r1 & r2) & 0x55555555u) << 1);
    }
    for (auto &s : p.S) s = fromf(us(rng));
}

static bool parse_tile(const std::string &s, Tile &t) {
    return std::sscanf(s.c_str(), "%d,%d,%d,%d", &t.mt_m, &t.mt_n, &t.wg_m, &t.wg_n) == 4;
}

int main(int argc, char **argv) {
    int T = 1024, E = 128, TOPK = 8, H = 2048, I = 768, sets = 8, iters = 10, check = 4;
    Tile tgu{32, 16, 2, 2}, tdn{32, 32, 2, 4};
    std::string dir = ".", xopts;
    // gate_up on the gathered Xs (int2_moe_gather + 2D block reads); --gather-in-gemm loads X rows by token
    // in the GEMM instead (no Xs, but per-row loads: +1.1-1.4 ms at T=1024)
    bool pregather = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--t") T = std::stoi(next());
        else if (a == "--e") E = std::stoi(next());
        else if (a == "--topk") TOPK = std::stoi(next());
        else if (a == "--h") H = std::stoi(next());
        else if (a == "--i") I = std::stoi(next());
        else if (a == "--sets") sets = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--check") check = std::stoi(next());
        else if (a == "--tile-gu" && parse_tile(next(), tgu)) {}
        else if (a == "--tile-dn" && parse_tile(next(), tdn)) {}
        else if (a == "--dir") dir = next();
        else if (a == "--pregather") pregather = true;
        else if (a == "--gather-in-gemm") pregather = false;
        else if (a == "--opts") xopts = " " + next();
        else {
            std::cerr << "usage: " << argv[0]
                      << " [--t T] [--e E] [--topk K] [--h H] [--i I] [--sets S] [--iters N] [--check C]"
                         " [--tile-gu mt_m,mt_n,wg_m,wg_n (32,16,2,2)] [--tile-dn ... (32,32,2,4)] [--gather-in-gemm]"
                         " [--dir kernel_dir] [--opts \"-D...\"]\n";
            return 1;
        }
    }
    const int RPT = tgu.mt_m * tgu.wg_m, G = T * TOPK;
    if (tdn.mt_m * tdn.wg_m != RPT) {
        std::cerr << "--tile-gu and --tile-dn need the same row tile (mt_m * wg_m)\n";
        return 1;
    }

    cl_platform_id plats[8];
    cl_uint np = 0;
    CL_CHECK(clGetPlatformIDs(8, plats, &np));
    cl_device_id dev = nullptr;
    for (cl_uint i = 0; i < np && !dev; ++i)
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) dev = nullptr;
    if (!dev) {
        std::cerr << "no OpenCL GPU\n";
        return 1;
    }
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CL_CHECK(err);
    std::cout << "Fused prefill: T=" << T << " E=" << E << " topk=" << TOPK << " H=" << H << " I=" << I << " gate_up tile "
              << tgu.mt_m << "x" << tgu.mt_n << " wg " << tgu.wg_m << "x" << tgu.wg_n << ", down tile " << tdn.mt_m << "x"
              << tdn.mt_n << " wg " << tdn.wg_m << "x" << tdn.wg_n << xopts << "\n";

    const std::string src = read_file(dir + "/int2_moe_fused.cl");
    auto build = [&](const Tile &t, const std::string &extra) {
        const char *p = src.c_str();
        cl_program prog = clCreateProgramWithSource(ctx, 1, &p, nullptr, &err);
        CL_CHECK(err);
        const std::string opts = "-cl-std=CL3.0 -I " + dir + " -DTOPK=" + std::to_string(TOPK) + " -DNUM_EXPERTS=" +
                                 std::to_string(E) + t.opts() + extra + xopts;
        err = clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t len = 0;
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
            std::string log(len, '\0');
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
            std::cout << "Build options: " << opts << "\n" << log << "\n";
            CL_CHECK(err);
        }
        return prog;
    };
    cl_program p_gu = build(tgu, pregather ? " -DPREGATHER" : ""), p_dn = build(tdn, "");
    auto kern = [&](cl_program p, const char *n) {
        cl_kernel k = clCreateKernel(p, n, &err);
        CL_CHECK(err);
        return k;
    };
    cl_kernel k_route = kern(p_gu, "int2_moe_route"), k_gat = kern(p_gu, "int2_moe_gather"), k_gu = kern(p_gu, "moe_gate_up"),
              k_dn = kern(p_dn, "moe_down_combine"), k_fin = kern(p_dn, "moe_finalize");

    std::mt19937 rng(42);
    Proj gate0{E, H, I}, up0{E, H, I}, down0{E, I, H};
    fill_proj(gate0, rng);
    fill_proj(up0, rng);
    fill_proj(down0, rng);
    auto mk = [&](const void *p, size_t bytes) {
        cl_mem m = clCreateBuffer(ctx, p ? CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR : CL_MEM_READ_WRITE, bytes,
                                  const_cast<void *>(p), &err);
        CL_CHECK(err);
        return m;
    };
    struct Dev { cl_mem B, S; };
    auto upload = [&](const Proj &p) { return Dev{mk(p.B.data(), p.b_words() * 4), mk(p.S.data(), p.s_elems() * 2)}; };
    std::vector<Dev> gate(sets), up(sets), down(sets);
    for (int l = 0; l < sets; ++l) gate[l] = upload(gate0), up[l] = upload(up0), down[l] = upload(down0);

    std::vector<dt16> X((size_t)T * H), RW(G);
    std::vector<int> ids(G);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), ur(0.05f, 1.0f);
    for (auto &x : X) x = fromf(ux(rng));
    // skewed routing, as real models: expert e drawn with weight 1 / (1 + e / 8)
    std::vector<double> pw(E);
    for (int e = 0; e < E; ++e) pw[e] = 1.0 / (1.0 + e / 8.0);
    for (int t = 0; t < T; ++t) {
        std::vector<double> w = pw;
        float sum = 0.0f;
        std::vector<float> rw(TOPK);
        for (int j = 0; j < TOPK; ++j) {
            std::discrete_distribution<int> d(w.begin(), w.end());
            const int e = d(rng);
            w[e] = 0.0;
            ids[t * TOPK + j] = e;
            sum += (rw[j] = ur(rng));
        }
        for (int j = 0; j < TOPK; ++j) RW[t * TOPK + j] = fromf(rw[j] / sum);
    }
    std::vector<cl_mem> dX(sets), dO(sets);
    for (int l = 0; l < sets; ++l) dX[l] = mk(X.data(), X.size() * 2), dO[l] = mk(nullptr, (size_t)T * H * 2);
    cl_mem dRW = mk(RW.data(), RW.size() * 2), dIds = mk(ids.data(), ids.size() * 4);
    cl_mem dMeta = mk(nullptr, (2 * E + 2) * 4), dPerm = mk(nullptr, G * 4), dInv = mk(nullptr, G * 4);
    cl_mem dH = mk(nullptr, (size_t)G * I * 2), dO32 = mk(nullptr, (size_t)T * H * 4);
    cl_mem dXs = pregather ? mk(nullptr, (size_t)G * H * 2) : nullptr;
    const float zero = 0.0f;
    CL_CHECK(clEnqueueFillBuffer(q, dO32, &zero, sizeof zero, 0, (size_t)T * H * 4, 0, nullptr, nullptr));

    const size_t max_tiles = (size_t)(G + RPT - 1) / RPT + E;
    auto set = [&](cl_kernel k, int i, auto v) { CL_CHECK(clSetKernelArg(k, i, sizeof(v), &v)); };
    auto enq = [&](cl_kernel k, int dims, std::array<size_t, 2> g, std::array<size_t, 2> l, cl_event *ev) {
        CL_CHECK(clEnqueueNDRangeKernel(q, k, dims, nullptr, g.data(), l.data(), 0, nullptr, ev));
    };
    auto grid = [&](const Tile &t, int N) {
        const size_t wg = 16 * t.wg_m * t.wg_n, tn = t.mt_n * t.wg_n;
        return std::array<size_t, 2>{(N + tn - 1) / tn * wg, max_tiles};
    };
    // events: route, gather (pregather only, else empty slot), gate_up, down_combine, finalize
    auto run_layer = [&](int l, cl_event *ev) {
        set(k_route, 0, dIds), set(k_route, 1, dMeta), set(k_route, 2, dPerm), set(k_route, 3, dInv), set(k_route, 4, G);
        enq(k_route, 2, {1024, 1}, {1024, 1}, ev ? &ev[0] : nullptr);
        if (pregather) {
            set(k_gat, 0, dX[l]), set(k_gat, 1, dPerm), set(k_gat, 2, dXs), set(k_gat, 3, H);
            enq(k_gat, 2, {256, (size_t)G}, {256, 1}, ev ? &ev[1] : nullptr);
        }
        set(k_gu, 0, dMeta), set(k_gu, 1, dPerm), set(k_gu, 2, pregather ? dXs : dX[l]), set(k_gu, 3, gate[l].B),
            set(k_gu, 4, gate[l].S), set(k_gu, 5, up[l].B), set(k_gu, 6, up[l].S), set(k_gu, 7, dH), set(k_gu, 8, I),
            set(k_gu, 9, H);
        enq(k_gu, 2, grid(tgu, I), {(size_t)16 * tgu.wg_m * tgu.wg_n, 1}, ev ? &ev[2] : nullptr);
        set(k_dn, 0, dMeta), set(k_dn, 1, dPerm), set(k_dn, 2, dRW), set(k_dn, 3, dH), set(k_dn, 4, down[l].B),
            set(k_dn, 5, down[l].S), set(k_dn, 6, dO32), set(k_dn, 7, H), set(k_dn, 8, I);
        enq(k_dn, 2, grid(tdn, H), {(size_t)16 * tdn.wg_m * tdn.wg_n, 1}, ev ? &ev[3] : nullptr);
        set(k_fin, 0, dO32), set(k_fin, 1, dO[l]);
        enq(k_fin, 1, {(size_t)T * H, 1}, {256, 1}, ev ? &ev[4] : nullptr);
    };

    run_layer(0, nullptr);
    std::vector<dt16> O((size_t)T * H);
    CL_CHECK(clEnqueueReadBuffer(q, dO[0], CL_TRUE, 0, O.size() * 2, O.data(), 0, nullptr, nullptr));
    double max_err = 0.0, max_ref = 0.0;
    for (int t = 0; t < std::min(T, check); ++t) {
        std::vector<double> o(H, 0.0);
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j, e = ids[g];
            std::vector<float> h(I);
            for (int n = 0; n < I; ++n) {
                double sg = 0.0, su = 0.0;
                for (int k = 0; k < H; ++k) {
                    const double x = tof(X[(size_t)t * H + k]);
                    sg += x * gate0.w(e, k, n);
                    su += x * up0.w(e, k, n);
                }
                h[n] = tof(fromf((float)(sg / (1.0 + std::exp(-sg)) * su)));
            }
            for (int n = 0; n < H; ++n) {
                double s = 0.0;
                for (int k = 0; k < I; ++k) s += h[k] * down0.w(e, k, n);
                o[n] += s * tof(RW[g]);
            }
        }
        for (int n = 0; n < H; ++n) {
            max_ref = std::max(max_ref, std::fabs(o[n]));
            max_err = std::max(max_err, std::fabs(o[n] - tof(O[(size_t)t * H + n])));
        }
    }
    const double rel = max_err / std::max(max_ref, 1e-30);
    std::cout << "check (" << std::min(T, check) << " tokens): max_abs_err " << std::scientific << std::setprecision(3)
              << max_err << " (max |ref| " << max_ref << ", rel " << rel << ") " << (rel < 1e-2 ? "PASS" : "FAIL")
              << std::fixed << "\n";

    // warm up for WARM_MS of back-to-back layers: the GPU clock ramps slowly after the idle host setup
    const double warm_ms = std::getenv("WARM_MS") ? std::atof(std::getenv("WARM_MS")) : 1000.0;
    for (const auto w0 = std::chrono::steady_clock::now();
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < warm_ms;) {
        for (int l = 0; l < sets; ++l) run_layer(l, nullptr);
        CL_CHECK(clFinish(q));
    }
    const char *names[] = {"route", "gather", "gate_up", "down_combine", "finalize"};
    std::vector<std::vector<double>> t(5);
    for (int it = 0; it < iters; ++it)
        for (int l = 0; l < sets; ++l) {
            cl_event ev[5] = {};
            run_layer(l, ev);
            for (int k = 0; k < 5; ++k) {
                if (!ev[k]) {
                    t[k].push_back(0.0);
                    continue;
                }
                CL_CHECK(clWaitForEvents(1, &ev[k]));
                cl_ulong s0, s1;
                clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_START, sizeof s0, &s0, nullptr);
                clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_END, sizeof s1, &s1, nullptr);
                t[k].push_back((s1 - s0) * 1e-3);
                clReleaseEvent(ev[k]);
            }
        }
    double total = 0.0;
    std::cout << std::setprecision(1);
    for (int k = 0; k < 5; ++k) {
        std::sort(t[k].begin(), t[k].end());
        const double m = t[k][t[k].size() / 2];
        total += m;
        std::cout << names[k] << " " << m << " us  ";
    }
    const double flops = 2.0 * G * (2.0 * H * I + (double)I * H);
    std::cout << "| layer " << total << " us, " << flops / (total * 1e-6) / 1e12 << " TFLOPS, x48 = " << 48 * total / 1e3
              << " ms\n";
    return 0;
}
