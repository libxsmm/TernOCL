// Driver for the BITCOS MoE prefill as L3-resident int2 expert groups (bitcos_panel_moe.cl): the experts,
// routing, host reference and per-stage device-event timing of bitcos_moe/prefill.cpp, plus per-layer X / O
// rotation. Each of up / gate / down runs, per group of --eg experts, decode -> grouped fp16 DPAS GEMM on the
// int2 scratch (one scratch buffer for all groups, projections and layers).
//
//   make CXX=g++ && cd build && ./bitcos_panel_moe_ocl --t 1024 --z 0.40 --eg 16 --tile 32,32,2,4
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "bitcos_moe.hpp"

#define CL_CHECK(x)                                                                         \
    do {                                                                                    \
        cl_int e_ = (x);                                                                    \
        if (e_ != CL_SUCCESS) {                                                             \
            std::cerr << #x << " failed: " << e_ << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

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

int main(int argc, char **argv) {
    int T = 1024, E = 128, TOPK = 8, H = 2048, I = 768, sets = 8, iters = 10, check = 4, eg = 16, dwg = 4;
    int mt_m = 32, mt_n = 32, wg_m = 2, wg_n = 4;
    std::string dir = ".", xopts;
    double z = 0.40;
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
        else if (a == "--eg") eg = std::stoi(next());
        else if (a == "--dwg") dwg = std::stoi(next());
        else if (a == "--tile") {
            const std::string s = next();
            if (std::sscanf(s.c_str(), "%d,%d,%d,%d", &mt_m, &mt_n, &wg_m, &wg_n) != 4) return 1;
        } else if (a == "--dir") dir = next();
        else if (a == "--z") z = std::stod(next());
        else if (a == "--opts") xopts = " " + next();
        else {
            std::cerr << "usage: " << argv[0]
                      << " [--t T] [--e E] [--topk K] [--h H] [--i I] [--z Z] [--sets S] [--iters N] [--check C]"
                         " [--eg experts/group] [--dwg 4] [--tile mt_m,mt_n,wg_m,wg_n] [--dir kernel_dir] [--opts \"-D...\"]\n";
            return 1;
        }
    }
    const int G = T * TOPK, RPT = mt_m * wg_m;
    eg = std::min(eg, E);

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
    const size_t b2_words = (size_t)eg * std::max((size_t)(H / 16) * I, (size_t)(I / 16) * H);
    std::cout << "Prefill: T=" << T << " E=" << E << " topk=" << TOPK << " H=" << H << " I=" << I << " tile " << mt_m
              << "x" << mt_n << " wg " << wg_m << "x" << wg_n << " BITCOS z=" << z << ", int2 groups of " << eg
              << " experts (" << std::setprecision(3) << b2_words * 4.0 / (1 << 20) << " MiB)" << xopts << "\n";

    const std::string src = read_file(dir + "/bitcos_panel_moe.cl");
    auto build = [&](const std::string &extra) {
        const char *p = src.c_str();
        cl_program prog = clCreateProgramWithSource(ctx, 1, &p, nullptr, &err);
        CL_CHECK(err);
        const std::string opts = "-cl-std=CL3.0 -DSIGN_IL -I " + dir + " -DTOPK=" + std::to_string(TOPK) +
                                 " -DNUM_EXPERTS=" + std::to_string(E) + " -DMT_M=" + std::to_string(mt_m) +
                                 " -DMT_N=" + std::to_string(mt_n) + " -DWG_M=" + std::to_string(wg_m) + " -DWG_N=" +
                                 std::to_string(wg_n) + " -cl-intel-256-GRF-per-thread" + extra + xopts;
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
    cl_program p_up = build(""), p_gate = build(" -DPOSTOP=1"), p_down = build(" -DOUT_F32");
    auto kern = [&](cl_program p, const char *n) {
        cl_kernel k = clCreateKernel(p, n, &err);
        CL_CHECK(err);
        return k;
    };
    cl_kernel k_route = kern(p_up, "int2_moe_route"), k_gather = kern(p_up, "int2_moe_gather"),
              k_dec = kern(p_up, "bitcos_moe_to_int2"), k_up = kern(p_up, "bitcos_pmoe_gemm_mt"),
              k_gate = kern(p_gate, "bitcos_pmoe_gemm_mt"), k_down = kern(p_down, "bitcos_pmoe_gemm_mt"),
              k_comb = kern(p_down, "int2_moe_combine");

    // layer 0 is packed (and kept for the reference); the other layers upload the same words
    std::mt19937 rng(42);
    Proj gate0{E, H, I}, up0{E, H, I}, down0{E, I, H};
    fill_proj(gate0, z, 1, rng, 1);
    fill_proj(up0, z, 1, rng, 2);
    fill_proj(down0, z, 1, rng, 3);
    struct Dev { cl_mem B, O, S; };
    auto mk = [&](const void *p, size_t bytes) {
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, const_cast<void *>(p), &err);
        CL_CHECK(err);
        return m;
    };
    auto upload = [&](const Proj &p) {
        return Dev{mk(p.buf.data(), p.buf.size() * 4), mk(p.off.data(), p.off.size() * 4), mk(p.S.data(), p.S.size() * 2)};
    };
    std::vector<Dev> gate(sets), up(sets), down(sets);
    for (int l = 0; l < sets; ++l) {
        gate[l] = upload(gate0);
        up[l] = upload(up0);
        down[l] = upload(down0);
    }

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
    auto buf = [&](size_t bytes, const void *host = nullptr) {
        cl_mem m = clCreateBuffer(ctx, host ? CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR : CL_MEM_READ_WRITE, bytes,
                                  (void *)host, &err);
        CL_CHECK(err);
        return m;
    };
    std::vector<cl_mem> dX(sets), dO(sets);
    for (int l = 0; l < sets; ++l) dX[l] = buf(X.size() * 2, X.data()), dO[l] = buf((size_t)T * H * 2);
    cl_mem dRW = buf(RW.size() * 2, RW.data()), dIds = buf(ids.size() * 4, ids.data());
    cl_mem dMeta = buf((2 * E + 2) * 4), dPerm = buf(G * 4), dInv = buf(G * 4);
    cl_mem dXs = buf((size_t)G * H * 2), dU = buf((size_t)G * I * 2), dH = buf((size_t)G * I * 2),
           dY = buf((size_t)G * H * 4), dB2 = buf(b2_words * 4);

    const size_t group_tiles = (size_t)(G + RPT - 1) / RPT + eg;
    const size_t wg = 16 * wg_m * wg_n;
    auto set = [&](cl_kernel k, int i, auto v) { CL_CHECK(clSetKernelArg(k, i, sizeof(v), &v)); };
    auto enq = [&](cl_kernel k, std::array<size_t, 2> g, std::array<size_t, 2> l, std::vector<cl_event> *ev) {
        cl_event e;
        CL_CHECK(clEnqueueNDRangeKernel(q, k, 2, nullptr, g.data(), l.data(), 0, nullptr, ev ? &e : nullptr));
        if (ev) ev->push_back(e);
    };
    // per expert group: decode, then the group's GEMM; events alternate decode / gemm
    auto proj = [&](cl_kernel k, cl_mem a, const Dev &p, cl_mem c, cl_mem other, int N, int K, std::vector<cl_event> *ev) {
        const int tn = mt_n * wg_n;
        for (int e0 = 0; e0 < E; e0 += eg) {
            const int e1 = std::min(E, e0 + eg);
            set(k_dec, 0, dMeta), set(k_dec, 1, p.B), set(k_dec, 2, p.O), set(k_dec, 3, dB2), set(k_dec, 4, N),
                set(k_dec, 5, K), set(k_dec, 6, e0);
            enq(k_dec, {(size_t)(N / 16 + dwg - 1) / dwg * 16 * dwg, (size_t)(e1 - e0)}, {(size_t)16 * dwg, 1}, ev);
            set(k, 0, dMeta), set(k, 1, a), set(k, 2, dB2), set(k, 3, p.S), set(k, 4, c), set(k, 5, other), set(k, 6, N),
                set(k, 7, K), set(k, 8, e0), set(k, 9, e1);
            enq(k, {(size_t)((N + tn - 1) / tn) * wg, group_tiles}, {wg, 1}, ev);
        }
    };
    // events: route, gather, [up], [gate], [down], combine
    auto run_layer = [&](int l, std::vector<cl_event> *ev) {
        set(k_route, 0, dIds), set(k_route, 1, dMeta), set(k_route, 2, dPerm), set(k_route, 3, dInv), set(k_route, 4, G);
        enq(k_route, {1024, 1}, {1024, 1}, ev);
        set(k_gather, 0, dX[l]), set(k_gather, 1, dPerm), set(k_gather, 2, dXs), set(k_gather, 3, H);
        enq(k_gather, {256, (size_t)G}, {256, 1}, ev);
        proj(k_up, dXs, up[l], dU, dXs, I, H, ev);
        proj(k_gate, dXs, gate[l], dH, dU, I, H, ev);
        proj(k_down, dH, down[l], dY, dXs, H, I, ev);
        set(k_comb, 0, dY), set(k_comb, 1, dInv), set(k_comb, 2, dRW), set(k_comb, 3, dO[l]), set(k_comb, 4, H);
        enq(k_comb, {(size_t)(H + 63) / 64 * 64, (size_t)T}, {64, 1}, ev);
    };

    run_layer(0, nullptr);
    std::vector<dt16> O((size_t)T * H);
    CL_CHECK(clEnqueueReadBuffer(q, dO[0], CL_TRUE, 0, O.size() * 2, O.data(), 0, nullptr, nullptr));
    double max_err = 0.0, max_ref = 0.0;
    for (int t = 0; t < std::min(T, check); ++t) {
        std::vector<double> o(H, 0.0);
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j, e = ids[g];
            const auto cg = gate0.decode(e), cu = up0.decode(e), cd = down0.decode(e);
            std::vector<float> h(I);
            for (int n = 0; n < I; ++n) {
                double sg = 0.0, su = 0.0;
                for (int k = 0; k < H; ++k) {
                    const double x = tof(X[(size_t)t * H + k]);
                    const size_t si = ((size_t)e * (H / kGS) + k / kGS) * I + n;
                    sg += x * cg[(size_t)n * H + k] * tof(gate0.S[si]);
                    su += x * cu[(size_t)n * H + k] * tof(up0.S[si]);
                }
                h[n] = tof(fromf((float)(sg / (1.0 + std::exp(-sg)) * tof(fromf((float)su)))));
            }
            for (int n = 0; n < H; ++n) {
                double s = 0.0;
                for (int k = 0; k < I; ++k)
                    s += h[k] * cd[(size_t)n * I + k] * tof(down0.S[((size_t)e * (I / kGS) + k / kGS) * H + n]);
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
    const int ngroups = (E + eg - 1) / eg;
    const char *names[] = {"route", "gather", "up", "gate", "down", "combine"};
    // per stage: [decode, gemm] (route / gather / combine: gemm slot only)
    std::vector<std::array<std::vector<double>, 2>> t(6);
    for (int it = 0; it < iters; ++it)
        for (int l = 0; l < sets; ++l) {
            std::vector<cl_event> ev;
            run_layer(l, &ev);
            CL_CHECK(clWaitForEvents((cl_uint)ev.size(), ev.data()));
            auto us = [](cl_event e) {
                cl_ulong s0, s1;
                clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof s0, &s0, nullptr);
                clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof s1, &s1, nullptr);
                return (s1 - s0) * 1e-3;
            };
            size_t x = 0;
            for (int s = 0; s < 6; ++s) {
                double d = 0.0, g = 0.0;
                if (s >= 2 && s <= 4)
                    for (int p = 0; p < ngroups; ++p) d += us(ev[x++]), g += us(ev[x++]);
                else
                    g = us(ev[x++]);
                t[s][0].push_back(d);
                t[s][1].push_back(g);
            }
            for (auto e : ev) clReleaseEvent(e);
        }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    double total = 0.0, dec = 0.0;
    std::cout << std::setprecision(1);
    for (int s = 0; s < 6; ++s) {
        const double d = med(t[s][0]), g = med(t[s][1]);
        total += d + g;
        dec += d;
        std::cout << names[s] << " " << d + g;
        if (s >= 2 && s <= 4) std::cout << " (dec " << d << ")";
        std::cout << " us  ";
    }
    std::vector<int> uniq(ids);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    double wbytes = 0.0;
    for (int e : uniq) wbytes += gate0.expert_bytes(e, 1) + up0.expert_bytes(e, 1) + down0.expert_bytes(e, 1);
    const double flops = 2.0 * G * (2.0 * H * I + (double)I * H);
    std::cout << "| layer " << total << " us (decode " << dec << "), " << flops / (total * 1e-6) / 1e12
              << " TFLOPS, x48 = " << 48 * total / 1e3 << " ms | weights " << uniq.size() << " experts "
              << wbytes / (1 << 20) << " MiB, " << wbytes / (total * 1e-6) / 1e9 << " GB/s\n";
    return 0;
}
