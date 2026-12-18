// Driver for the E4M3-scale MoE experts of fp8s_moe/: binary (native 1-bit, int1_fp8s_moe.cl) or ternary (BITCOS,
// bitcos_fp8s_moe_fused.cl) gate/up, ternary BITCOS down. One MoE block per call:
//   decode  (T < 16):  gate_up (SiLU * up fused) -> down (x routing weight) -> reduce, or down_sum (--down-sum)
//   prefill (T >= 16): moe_route -> moe_gather -> gate_up_fused -> down_combine (fp32 atomics) -> fp8s_moe_finalize
// Random experts (binary: P(-1) = 1/2; ternary: zero density --z), E4M3 scales, --routes rotating routing sets
// (distinct top-k experts per token, routing weights sum to 1), fp64 host reference on --check tokens of route 0,
// a negative control (up scales on gate must fail the check), then device-event timing after a --warm-ms warm-up.
//
//   make CXX=g++ && cd build && ./fp8s_moe_ocl --t 1 --pin-cpu 4
#include <CL/cl.h>
#include <dirent.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bitcos_fp8s_moe.hpp"

#define CL_CHECK(x)                                                                                   \
    do {                                                                                              \
        cl_int e_ = (x);                                                                              \
        if (e_ != CL_SUCCESS) {                                                                       \
            std::cerr << #x << " failed: " << e_ << " (" << __FILE__ << ":" << __LINE__ << ")\n";     \
            std::exit(1);                                                                             \
        }                                                                                             \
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

static void parse_ints(const std::string &s, int *v, int n) {
    std::stringstream ss(s);
    std::string x;
    for (int i = 0; i < n && std::getline(ss, x, ','); ++i) v[i] = std::stoi(x);
}

// all threads of the process (host and OpenCL runtime) to one core, like taskset -c, but after the threaded setup
static bool pin_all_threads(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    DIR *d = opendir("/proc/self/task");
    if (!d) return false;
    bool ok = true;
    while (dirent *e = readdir(d))
        if (e->d_name[0] != '.') ok &= sched_setaffinity(std::atoi(e->d_name), sizeof set, &set) == 0;
    closedir(d);
    return ok;
}

// binary experts: int1_fp8s_upcvt select masks [E, K/32, N] + E4M3 step-pair scales per expert
struct Int1Proj {
    int E, K, N;
    std::vector<uint32_t> B;
    std::vector<uint8_t> S;
    size_t s_per_expert() const { return (size_t)((K / kGS + 1) / 2) * N * 2; }
    size_t s_idx(int e, int g, int n) const { return e * s_per_expert() + ((size_t)(g / 2) * N + n) * 2 + g % 2; }
    double expert_bytes() const { return (double)K * N / 8 + (double)(K / kGS) * N; }
    // weight (k, n) of expert e: word (kp, n0 + p) bit j = (row 32 kp + 2p + (j & 1), column n0 + j / 2)
    int w(int e, int k, int n) const {
        const int r = k % 32, p = r / 2, j = 2 * (n % 16) + (r & 1);
        return (B[((size_t)e * (K / 32) + k / 32) * N + n / 16 * 16 + p] >> j) & 1u ? -1 : 1;
    }
};

static void fill_int1(Int1Proj &p, uint64_t seed) {
    p.B.resize((size_t)p.E * (p.K / 32) * p.N);
    p.S.resize((size_t)p.E * p.s_per_expert());
#pragma omp parallel
    {
        std::mt19937 g((uint32_t)(seed * 7919u + omp_get_thread_num()));
#pragma omp for schedule(static)
        for (long long i = 0; i < (long long)p.B.size(); ++i) p.B[i] = g();
    }
    std::mt19937 g((uint32_t)seed);
    for (auto &s : p.S) s = (uint8_t)(0x08 + g() % 16);  // E4M3 0.0156 .. 0.0547, as the BITCOS drivers
}

int main(int argc, char **argv) {
    int T = 1, E = 288, TOPK = 8, H = 4096, I = 2048, routes = 16, iters = 20, check = 4, pin = -1;
    double z = 0.375, peak = 0.0, warm_ms = 1000.0;
    std::string gu_fmt = "int1", path = "auto", dir = ".";
    int gu[3] = {2, 8, 1}, dn[3] = {2, 1, 2}, tgu[4] = {32, 16, 1, 2}, tdn[4] = {32, 32, 1, 2};
    bool down_sum = false, neg = true;
    int panel = 0;  // prefill: BITCOS projections as int2 panels of this many experts + s8 x s2 DPAS (0 = fused)
    std::string pfk = "fused";  // BITCOS prefill kernels: fused | wg (work-group-shared decode) | i8wg (+ s8 x s2)
    bool rank_tab = false;       // wg: per-step sign ranks from a table instead of the running popcount
    bool down_y = false;         // i8wg: down writes Y (fp16 sorted rows) + a combine kernel instead of fp32 atomics
    bool gu_i8 = false;          // i8wg, int1: binary gate/up on s8 x s2 DPAS (../int1_via_int2_x_int8_dpas/int1_i8_moe.cl)
    bool gu_pc = false;          // int1: per-column weight layout (fp16 kernels -DSHL; --gu-i8 reads it via a permuted gather)
    std::string cl_xopts;        // extra OpenCL build options (all programs)
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--t") T = std::stoi(next());
        else if (a == "--e") E = std::stoi(next());
        else if (a == "--topk") TOPK = std::stoi(next());
        else if (a == "--h") H = std::stoi(next());
        else if (a == "--i") I = std::stoi(next());
        else if (a == "--z") z = std::stod(next());
        else if (a == "--gu-fmt") gu_fmt = next();
        else if (a == "--path") path = next();
        else if (a == "--routes") routes = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--warm-ms") warm_ms = std::stod(next());
        else if (a == "--check") check = std::stoi(next());
        else if (a == "--no-neg") neg = false;
        else if (a == "--peak") peak = std::stod(next());
        else if (a == "--pin-cpu") pin = std::stoi(next());
        else if (a == "--gu") parse_ints(next(), gu, 3);
        else if (a == "--dn") parse_ints(next(), dn, 3);
        else if (a == "--down-sum") down_sum = true;
        else if (a == "--tile-gu") parse_ints(next(), tgu, 4);
        else if (a == "--tile-dn") parse_ints(next(), tdn, 4);
        else if (a == "--dir") dir = next();
        else if (a == "--panel") panel = std::stoi(next());
        else if (a == "--pf-kernel") pfk = next();
        else if (a == "--rank-tab") rank_tab = true;
        else if (a == "--down-y") down_y = true;
        else if (a == "--gu-i8") gu_i8 = true;
        else if (a == "--gu-pc") gu_pc = true;
        else if (a == "--cl-opts") cl_xopts = next();
        else {
            std::cerr << "usage: " << argv[0]
                      << " [--t T] [--e E] [--topk K] [--h H] [--i I] [--z Z] [--gu-fmt int1|bitcos] [--path auto|decode|prefill]\n"
                         "  [--routes R] [--iters N] [--warm-ms MS] [--check TOKENS] [--no-neg] [--peak GB/s] [--pin-cpu CPU]\n"
                         "  [--gu nsg,ls,u] [--dn nsg,ls,u] [--down-sum] [--tile-gu mt_m,mt_n,wg_m,wg_n] [--tile-dn ...]\n"
                         "  [--panel EG] [--pf-kernel fused|wg|i8wg] [--rank-tab] [--down-y] [--gu-i8] [--gu-pc] [--cl-opts \"-D..\"] [--dir kernel_dir]\n";
            return 1;
        }
    }
    const bool bc_gu = gu_fmt == "bitcos";
    const bool prefill = path == "prefill" || (path == "auto" && T >= 16);
    const int G = T * TOPK;
    const bool pnl = prefill && panel > 0;
    const bool wg = prefill && !pnl && pfk == "wg", i8wg = prefill && !pnl && pfk == "i8wg";
    const bool i8act = pnl || i8wg;  // int8 activations (quant_a, gather_q scratch)
    const double tol = i8act ? 5e-2 : 1e-2;  // int8 activations per (row, 128-group)
    if (pfk != "fused" && pfk != "wg" && pfk != "i8wg") {
        std::cerr << "--pf-kernel fused|wg|i8wg\n";
        return 1;
    }
    panel = std::min(panel, E);
    if (gu_fmt != "int1" && gu_fmt != "bitcos") {
        std::cerr << "--gu-fmt int1|bitcos\n";
        return 1;
    }
    if (gu_i8 && (bc_gu || !i8wg)) {
        std::cerr << "--gu-i8: --gu-fmt int1 --pf-kernel i8wg (prefill)\n";
        return 1;
    }
    if (gu_pc && bc_gu) {
        std::cerr << "--gu-pc: --gu-fmt int1\n";
        return 1;
    }
    if (H % 128 || I % 128 || H % 16 || I % 16 || (!prefill && (H % (64 * (bc_gu ? gu[1] : 1)) || I % (64 * dn[1])))) {
        std::cerr << "need H, I % 128 == 0 and (decode, BITCOS) K % (64 * ls) == 0\n";
        return 1;
    }
    if (prefill && ((!gu_i8 && tgu[0] * tgu[2] != tdn[0] * tdn[2]) || tgu[0] % 8 || tdn[0] % 8)) {
        std::cerr << "--tile-gu / --tile-dn: same row tile mt_m * wg_m, mt_m % 8 == 0\n";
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
    char name[256];
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr));
    size_t max_wg = 0;
    CL_CHECK(clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof max_wg, &max_wg, nullptr));
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CL_CHECK(err);
    std::cout << "Device: " << name << "\nProblem: T=" << T << " E=" << E << " topk=" << TOPK << " H=" << H << " I=" << I
              << " | gate/up " << (bc_gu ? "BITCOS" : "int1") << ", down BITCOS, z=" << z << ", E4M3 scales | "
              << (prefill ? "prefill" : "decode") << " | routes=" << routes << "\n";

    // ---- programs
    auto build = [&](const std::string &file, const std::string &opts) {
        const std::string src = read_file(dir + "/" + file);
        const char *p = src.c_str();
        cl_program prog = clCreateProgramWithSource(ctx, 1, &p, nullptr, &err);
        CL_CHECK(err);
        const std::string o = "-cl-std=CL3.0 -I " + dir + " -DSIGN_IL -DTOPK=" + std::to_string(TOPK) + " " + opts + (gu_pc ? " -DSHL" : "") + " " + cl_xopts;
        err = clBuildProgram(prog, 1, &dev, (o + cl_env_opts()).c_str(), nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t len = 0;
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
            std::string log(len, '\0');
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
            std::cout << "Build options: " << o << "\n" << log << "\n";
            CL_CHECK(err);
        }
        return prog;
    };
    auto kern = [&](cl_program p, const char *n) {
        cl_kernel k = clCreateKernel(p, n, &err);
        if (err != CL_SUCCESS) std::cerr << "kernel " << n << ": ";
        CL_CHECK(err);
        return k;
    };
    auto dopt = [](const int *t) {
        return "-DNSG_N=" + std::to_string(t[0]) + " -DLS=" + std::to_string(t[1]) + " -DU=" + std::to_string(t[2]);
    };
    auto popt = [&](const int *t) {
        return "-DNUM_EXPERTS=" + std::to_string(E) + " -DMT_M=" + std::to_string(t[0]) + " -DMT_N=" + std::to_string(t[1]) +
               " -DWG_M=" + std::to_string(t[2]) + " -DWG_N=" + std::to_string(t[3]) + " -cl-intel-256-GRF-per-thread";
    };
    const std::string gu_file = bc_gu ? "bitcos_fp8s_moe_fused.cl" : "int1_fp8s_moe.cl";
    cl_kernel k_gu, k_dn = nullptr, k_rd = nullptr, k_route = nullptr, k_gather = nullptr, k_fin = nullptr;
    cl_kernel k_quant = nullptr, k_gather_q = nullptr, k_dec = nullptr, k_pup = nullptr, k_pgate = nullptr,
              k_pdn = nullptr, k_comb = nullptr, k_tiles = nullptr;
    if (wg || i8wg) {
        const std::string f = wg ? "bitcos_fp8s_moe_wg.cl" : "bitcos_i8_moe_wg.cl";
        const std::string xo = wg ? (rank_tab ? " -DRANK_TAB" : "") : " -DFP8S -DQMODE=0 -DWRITE_Q";
        cl_program pgu = build(gu_i8 ? "int1_i8_moe.cl" : bc_gu ? f : gu_file, popt(tgu) + (bc_gu || gu_i8 ? xo : "")),
                   pdn = build(f, popt(tdn) + xo + (i8wg && down_y ? " -DY16" : ""));
        if (i8wg) {
            k_route = kern(pdn, "int2_moe_route");
            k_quant = kern(pdn, "quant_a");
            k_gather_q = kern(pdn, "int2_moe_gather_q");
            k_fin = kern(pdn, "bitcos_i8_moe_finalize");
            k_dn = kern(pdn, down_y ? "bitcos_i8_moe_down_y_wg" : "bitcos_i8_moe_down_combine_wg");
            if (down_y) k_comb = kern(pdn, "int2_moe_combine");
            if (bc_gu) k_gu = kern(pgu, "bitcos_i8_moe_gate_up_wg");
        } else {
            k_route = kern(pgu, "moe_route");
            k_fin = kern(pdn, "fp8s_moe_finalize");
            k_dn = kern(pdn, "bitcos_fp8s_moe_down_combine_wg");
            if (bc_gu) k_gu = kern(pgu, "bitcos_fp8s_moe_gate_up_wg");
        }
        if (gu_i8) k_gu = kern(pgu, "int1_i8_moe_gate_up"), k_tiles = kern(pgu, "int1_i8_moe_tiles");
        else if (!bc_gu) k_gu = kern(pgu, "int1_fp8s_moe_gate_up_fused");
        if (gu_i8 && gu_pc) k_gather_q = kern(pgu, "int1_i8_moe_gather_q_pc");
        if (wg || (!bc_gu && !gu_i8)) k_gather = kern(pgu, "moe_gather");
        std::cout << "Prefill (" << pfk << (rank_tab && wg ? ", rank table" : "") << (gu_i8 ? ", gate/up s8 x s2" : "")
                  << "): tiles gate_up " << tgu[0] << ","
                  << tgu[1] << "," << tgu[2] << "," << tgu[3] << " down " << tdn[0] << "," << tdn[1] << "," << tdn[2] << ","
                  << tdn[3] << "\n";
    } else if (pnl) {
        const std::string po = " -DFP8S -DQMODE=0 -DWRITE_Q";
        cl_program pup = build("bitcos_panel_i8_moe.cl", popt(tgu) + po),
                   pgate = build("bitcos_panel_i8_moe.cl", popt(tgu) + po + " -DPOSTOP=1"),
                   pdn = build("bitcos_panel_i8_moe.cl", popt(tdn) + po + " -DOUT_F32");
        k_route = kern(pup, "int2_moe_route");
        k_quant = kern(pup, "quant_a");
        k_gather_q = kern(pup, "int2_moe_gather_q");
        k_dec = kern(pup, "bitcos_moe_to_int2");
        k_pup = kern(pup, "bitcos_pmoe_gemm_i8");
        k_pgate = kern(pgate, "bitcos_pmoe_gemm_i8");
        k_pdn = kern(pdn, "bitcos_pmoe_gemm_i8");
        k_comb = kern(pdn, "int2_moe_combine");
        if (!bc_gu) {
            cl_program pgu = build(gu_file, popt(tgu));
            k_gather = kern(pgu, "moe_gather");
            k_gu = kern(pgu, "int1_fp8s_moe_gate_up_fused");
        }
        std::cout << "Prefill: " << (bc_gu ? "gate/up and down" : "down") << " as int2 panels of " << panel
                  << " experts + s8 x s2 DPAS" << (bc_gu ? "" : ", gate/up int1 fused") << " | tiles gate_up " << tgu[0]
                  << "," << tgu[1] << "," << tgu[2] << "," << tgu[3] << " down " << tdn[0] << "," << tdn[1] << "," << tdn[2]
                  << "," << tdn[3] << "\n";
    } else if (!prefill) {
        cl_program pgu = build(gu_file, dopt(gu)), pdn = build("bitcos_fp8s_moe_fused.cl", dopt(dn));
        k_gu = kern(pgu, bc_gu ? "bitcos_fp8s_moe_gate_up" : "int1_fp8s_moe_gate_up");
        k_dn = kern(pdn, down_sum ? "bitcos_fp8s_moe_down_sum" : "bitcos_fp8s_moe_down");
        k_rd = kern(pdn, "bitcos_fp8s_moe_reduce");
        std::cout << "Decode tiles: gate_up nsg,ls,u " << gu[0] << "," << gu[1] << "," << gu[2] << " | down " << dn[0] << ","
                  << dn[1] << (down_sum ? " (down_sum)" : "") << "\n";
    } else {
        cl_program pgu = build(gu_file, popt(tgu)), pdn = build("bitcos_fp8s_moe_fused.cl", popt(tdn));
        k_route = kern(pgu, "moe_route");
        k_gather = kern(pgu, "moe_gather");
        k_gu = kern(pgu, bc_gu ? "bitcos_fp8s_moe_gate_up_fused" : "int1_fp8s_moe_gate_up_fused");
        k_dn = kern(pdn, "bitcos_fp8s_moe_down_combine");
        k_fin = kern(pdn, "fp8s_moe_finalize");
        std::cout << "Prefill tiles: gate_up mt_m,mt_n,wg_m,wg_n " << tgu[0] << "," << tgu[1] << "," << tgu[2] << "," << tgu[3]
                  << " | down " << tdn[0] << "," << tdn[1] << "," << tdn[2] << "," << tdn[3] << "\n";
    }

    // ---- weights (all E experts resident; every call touches the distinct experts of its route)
    std::mt19937 rng(42);
    const auto t0 = std::chrono::steady_clock::now();
    Int1Proj ig{E, H, I}, iu{E, H, I};
    Proj bg{E, H, I}, bu{E, H, I}, bd{E, I, H};
    const int ls_gu = prefill ? 1 : gu[1], ls_dn = prefill ? 1 : dn[1];
    if (bc_gu) {
        fill_proj(bg, z, ls_gu, rng, 1);
        fill_proj(bu, z, ls_gu, rng, 2);
    } else {
        fill_int1(ig, 1);
        fill_int1(iu, 2);
    }
    fill_proj(bd, z, ls_dn, rng, 3);
    std::cout << "Setup " << std::setprecision(1) << std::fixed
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    static const char zeros[64] = {};
    auto mk = [&](const void *p, size_t bytes) {
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | (p ? CL_MEM_COPY_HOST_PTR : 0), std::max<size_t>(bytes, 64),
                                  p ? const_cast<void *>(bytes ? p : (const void *)zeros) : nullptr, &err);
        CL_CHECK(err);
        return m;
    };
    struct Dev { cl_mem B, O = nullptr, S, SR = nullptr, RT = nullptr; };
    // per-64-K-step sign ranks [E][K/64, N] (ushort): non-zeros of the column above the step
    auto rank_table = [&](const Proj &p) {
        std::vector<uint16_t> rt((size_t)p.E * (p.K / 64) * p.N);
#pragma omp parallel for
        for (int e = 0; e < p.E; ++e)
            for (int n = 0; n < p.N; ++n) {
                uint32_t r = 0;
                for (int s = 0; s < p.K / 64; ++s) {
                    rt[((size_t)e * (p.K / 64) + s) * p.N + n] = (uint16_t)r;
                    r += __builtin_popcount(p.raw[e].buf[(size_t)(2 * s) * p.N + n]) +
                         __builtin_popcount(p.raw[e].buf[(size_t)(2 * s + 1) * p.N + n]);
                }
            }
        return rt;
    };
    auto up_bc = [&](const Proj &p) {
        Dev d{mk(p.buf.data(), p.buf.size() * 4), mk(p.off.data(), p.off.size() * 4), mk(p.S.data(), p.S.size()),
              mk(p.SR.data(), p.SR.size() * 4)};
        if (wg) {
            const auto rt = rank_tab ? rank_table(p) : std::vector<uint16_t>(1, 0);
            d.RT = mk(rt.data(), rt.size() * 2);
        }
        return d;
    };
    // --gu-i8 layout (int1_i2.clh): word (kp, n) bit 2j + 1 = row 32 kp + j, bit 2j = row 32 kp + 16 + j; 1 -> -1
    auto i2_layout = [](const Int1Proj &p) {
        std::vector<uint32_t> b(p.B.size());
#pragma omp parallel for collapse(2)
        for (int e = 0; e < p.E; ++e)
            for (int kp = 0; kp < p.K / 32; ++kp)
                for (int n = 0; n < p.N; ++n) {
                    uint32_t v = 0;
                    for (int j = 0; j < 16; ++j)
                        v |= (uint32_t)(p.w(e, 32 * kp + j, n) < 0) << (2 * j + 1) |
                             (uint32_t)(p.w(e, 32 * kp + 16 + j, n) < 0) << (2 * j);
                    b[((size_t)e * (p.K / 32) + kp) * p.N + n] = v;
                }
        return b;
    };
    // --gu-pc layout (int1_fp8s_upcvt.cl -DSHL): word (kp, n) bit i = row 32 kp + 2i, bit 16 + i = row 32 kp + 2i + 1
    auto pc_layout = [](const Int1Proj &p) {
        std::vector<uint32_t> b(p.B.size());
#pragma omp parallel for collapse(2)
        for (int e = 0; e < p.E; ++e)
            for (int kp = 0; kp < p.K / 32; ++kp)
                for (int n = 0; n < p.N; ++n) {
                    uint32_t v = 0;
                    for (int i = 0; i < 16; ++i)
                        v |= (uint32_t)(p.w(e, 32 * kp + 2 * i, n) < 0) << i |
                             (uint32_t)(p.w(e, 32 * kp + 2 * i + 1, n) < 0) << (16 + i);
                    b[((size_t)e * (p.K / 32) + kp) * p.N + n] = v;
                }
        return b;
    };
    auto up_i1 = [&](const Int1Proj &p) {
        if (gu_pc || gu_i8) {
            const auto b = gu_pc ? pc_layout(p) : i2_layout(p);
            return Dev{mk(b.data(), b.size() * 4), nullptr, mk(p.S.data(), p.S.size())};
        }
        return Dev{mk(p.B.data(), p.B.size() * 4), nullptr, mk(p.S.data(), p.S.size())};
    };
    const Dev dg = bc_gu ? up_bc(bg) : up_i1(ig), du = bc_gu ? up_bc(bu) : up_i1(iu), dd = up_bc(bd);

    // ---- routing sets and activations
    struct Route { std::vector<int> ids; std::vector<dt16> rw; cl_mem d_ids, d_rw; int distinct; };
    std::vector<Route> R(routes);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), ur(0.05f, 1.0f);
    for (auto &r : R) {
        r.ids.resize(G);
        r.rw.resize(G);
        for (int t = 0; t < T; ++t) {
            std::vector<int> perm(E);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<float> w(TOPK);
            float sum = 0.0f;
            for (auto &x : w) sum += (x = ur(rng));
            for (int j = 0; j < TOPK; ++j) {
                r.ids[t * TOPK + j] = perm[j];
                r.rw[t * TOPK + j] = fromf(w[j] / sum);
            }
        }
        std::vector<int> u(r.ids);
        std::sort(u.begin(), u.end());
        r.distinct = (int)(std::unique(u.begin(), u.end()) - u.begin());
        r.d_ids = mk(r.ids.data(), G * 4);
        r.d_rw = mk(r.rw.data(), G * 2);
    }
    std::vector<dt16> X((size_t)T * H);
    for (auto &x : X) x = fromf(ux(rng));
    cl_mem dX = mk(X.data(), X.size() * 2), dH = mk(nullptr, (size_t)G * I * 2), dO = mk(nullptr, (size_t)T * H * 2);
    cl_mem dY = mk(nullptr, prefill && !pnl && !down_y ? 4 : (size_t)G * H * 4), dXs = mk(nullptr, prefill ? (size_t)G * H * 2 : 4);
    cl_mem d_meta = mk(nullptr, (2 * (size_t)E + 2) * 4), d_perm = mk(nullptr, (size_t)G * 4), d_inv = mk(nullptr, (size_t)G * 4);
    cl_mem d_meta_gu = mk(nullptr, (2 * (size_t)E + 2) * 4);  // --gu-i8: gate/up's own row tiling
    std::vector<float> zf(prefill ? (size_t)T * H : 1, 0.0f);
    cl_mem dO32 = mk(zf.data(), zf.size() * 4);
    // panel scratch: int2 group panel, up output, int8 activations and their (row, 128-group) scales
    auto ldsa = [](int m) { return (size_t)(m + 31) & ~size_t{31}; };
    const size_t pnl_words = (size_t)std::max(panel, 1) * std::max((size_t)(H / 16) * I, (size_t)(I / 16) * H);
    cl_mem dB2 = mk(nullptr, pnl ? pnl_words * 4 : 4), dU = mk(nullptr, pnl ? (size_t)G * I * 2 : 4);
    cl_mem dXq = mk(nullptr, i8act ? (size_t)T * H : 4), dSAt = mk(nullptr, i8act ? H / kGS * ldsa(T) * 2 : 4);
    cl_mem dXsq = mk(nullptr, i8act ? (size_t)G * H : 4), dSA1 = mk(nullptr, i8act ? H / kGS * ldsa(G) * 2 : 4);
    cl_mem dHq = mk(nullptr, i8act ? (size_t)G * I : 4), dSA2 = mk(nullptr, i8act ? I / kGS * ldsa(G) * 2 : 4);

    // ---- one MoE block; gate scales can be swapped (negative control)
    cl_mem sg_used = dg.S;
    auto set = [&](cl_kernel k, std::initializer_list<cl_mem> m, std::initializer_list<int> v) {
        cl_uint i = 0;
        for (cl_mem x : m) CL_CHECK(clSetKernelArg(k, i++, sizeof(cl_mem), &x));
        for (int x : v) CL_CHECK(clSetKernelArg(k, i++, sizeof(int), &x));
    };
    // the route kernel's own limit: 512 in a 256-GRF program on Xe2 (LNL), the device's 1024 on Xe3
    auto route_wg = [&](cl_kernel k) {
        size_t w = 0;
        CL_CHECK(clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof w, &w, nullptr));
        return std::min<size_t>(1024, std::min(w, max_wg));
    };
    std::vector<std::string> *lab = nullptr;  // label of every timed launch (set by the timing loop)
    auto enq = [&](cl_kernel k, std::vector<size_t> g, std::vector<size_t> l, std::vector<cl_event> *ev,
                   const char *name) {
        for (size_t d = 0; d < g.size(); ++d) g[d] = (g[d] + l[d] - 1) / l[d] * l[d];
        cl_event e = nullptr;
        CL_CHECK(clEnqueueNDRangeKernel(q, k, (cl_uint)g.size(), nullptr, g.data(), l.data(), 0, nullptr, ev ? &e : nullptr));
        if (ev) ev->push_back(e), lab->push_back(name);
    };
    auto run = [&](const Route &r, std::vector<cl_event> *ev) {
        if (wg || i8wg) {
            const size_t rwg = route_wg(k_route);
            auto grid = [&](int N, const int *t) {
                const size_t rpt = (size_t)t[0] * t[2], tiles = (G + rpt - 1) / rpt + E;
                return std::vector<size_t>{(size_t)((N + t[1] * t[3] - 1) / (t[1] * t[3])) * 16 * t[2] * t[3], tiles};
            };
            set(k_route, {r.d_ids, d_meta, d_perm, d_inv}, {G});
            enq(k_route, {rwg}, {rwg}, ev, "route");
            if (gu_i8) {
                set(k_tiles, {d_meta, d_meta_gu}, {});
                enq(k_tiles, {64}, {64}, ev, "route");
            }
            auto quant = [&](cl_mem a, cl_mem sa, cl_mem aq, int M, int K, const char *n) {
                set(k_quant, {a, sa, aq}, {M, K});
                enq(k_quant, {(size_t)K / kGS * 16, (size_t)M}, {16, 1}, ev, n);
            };
            if (i8wg && (bc_gu || gu_i8)) {
                quant(dX, dSAt, dXq, T, H, "quant_x");
                set(k_gather_q, {dXq, dSAt, d_perm, dXsq, dSA1}, {T, G, H});
                enq(k_gather_q, {256, (size_t)G}, {256, 1}, ev, "gather_q");
                if (gu_i8) set(k_gu, {d_meta_gu, dXsq, dSA1, dg.B, sg_used, du.B, du.S, dH}, {G, I, H});
                else set(k_gu, {d_meta, dXsq, dSA1, dg.B, dg.O, sg_used, du.B, du.O, du.S, dH}, {G, I, H});
            } else {
                set(k_gather, {dX, d_perm, dXs}, {H});
                enq(k_gather, {256, (size_t)G}, {256, 1}, ev, "gather");
                if (!bc_gu) set(k_gu, {d_meta, dXs, dg.B, sg_used, du.B, du.S, dH}, {I, H});
                else set(k_gu, {d_meta, dXs, dg.B, dg.O, sg_used, dg.RT, du.B, du.O, du.S, du.RT, dH}, {I, H});
            }
            enq(k_gu, grid(I, tgu), {(size_t)16 * tgu[2] * tgu[3], 1}, ev, "gate_up");
            if (i8wg) {
                quant(dH, dSA2, dHq, G, I, "quant_h");
                if (down_y) {
                    set(k_dn, {d_meta, dHq, dSA2, dd.B, dd.O, dd.S, dY}, {G, H, I});
                    enq(k_dn, grid(H, tdn), {(size_t)16 * tdn[2] * tdn[3], 1}, ev, "down");
                    set(k_comb, {dY, d_inv, r.d_rw, dO}, {H});
                    enq(k_comb, {(size_t)(H + 63) / 64 * 64, (size_t)T}, {64, 1}, ev, "combine");
                    return;
                }
                set(k_dn, {d_meta, d_perm, r.d_rw, dHq, dSA2, dd.B, dd.O, dd.S, dO32}, {G, H, I});
            } else {
                set(k_dn, {d_meta, d_perm, r.d_rw, dH, dd.B, dd.O, dd.S, dd.RT, dO32}, {H, I});
            }
            enq(k_dn, grid(H, tdn), {(size_t)16 * tdn[2] * tdn[3], 1}, ev, "down_combine");
            set(k_fin, {dO32, dO}, {});
            enq(k_fin, {(size_t)T * H}, {256}, ev, "finalize");
            return;
        }
        if (pnl) {
            const size_t rwg = route_wg(k_route), rpt = (size_t)tgu[0] * tgu[2];
            const size_t gtiles = (G + rpt - 1) / rpt + panel;
            set(k_route, {r.d_ids, d_meta, d_perm, d_inv}, {G});
            enq(k_route, {rwg}, {rwg}, ev, "route");
            auto quant = [&](cl_mem a, cl_mem sa, cl_mem aq, int M, int K, const char *n) {
                set(k_quant, {a, sa, aq}, {M, K});
                enq(k_quant, {(size_t)K / kGS * 16, (size_t)M}, {16, 1}, ev, n);
            };
            // per group of experts: decode the BITCOS projection into the int2 panel, then the group's GEMM
            auto proj = [&](cl_kernel k, const Dev &p, cl_mem s, cl_mem aq, cl_mem sa, cl_mem c, cl_mem other, int N, int K,
                            const int *t, const char *dn, const char *gn) {
                for (int e0 = 0; e0 < E; e0 += panel) {
                    const int e1 = std::min(E, e0 + panel);
                    set(k_dec, {d_meta, p.B, p.O, dB2}, {N, K, e0});
                    enq(k_dec, {(size_t)(N / 16 + 3) / 4 * 64, (size_t)(e1 - e0)}, {64, 1}, ev, dn);
                    set(k, {d_meta, aq, sa, dB2, s, c, other}, {G, N, K, e0, e1});
                    enq(k, {(size_t)((N + t[1] * t[3] - 1) / (t[1] * t[3])) * 16 * t[2] * t[3], gtiles},
                        {(size_t)16 * t[2] * t[3], 1}, ev, gn);
                }
            };
            if (bc_gu) {
                quant(dX, dSAt, dXq, T, H, "quant_x");
                set(k_gather_q, {dXq, dSAt, d_perm, dXsq, dSA1}, {T, G, H});
                enq(k_gather_q, {256, (size_t)G}, {256, 1}, ev, "gather_q");
                proj(k_pup, du, du.S, dXsq, dSA1, dU, dU, I, H, tgu, "decode_up", "gemm_up");
                proj(k_pgate, dg, sg_used, dXsq, dSA1, dH, dU, I, H, tgu, "decode_gate", "gemm_gate");
            } else {
                set(k_gather, {dX, d_perm, dXs}, {H});
                enq(k_gather, {256, (size_t)G}, {256, 1}, ev, "gather");
                set(k_gu, {d_meta, dXs, dg.B, sg_used, du.B, du.S, dH}, {I, H});
                enq(k_gu, {(size_t)((I + tgu[1] * tgu[3] - 1) / (tgu[1] * tgu[3])) * 16 * tgu[2] * tgu[3],
                           (G + rpt - 1) / rpt + E}, {(size_t)16 * tgu[2] * tgu[3], 1}, ev, "gate_up");
            }
            quant(dH, dSA2, dHq, G, I, "quant_h");
            proj(k_pdn, dd, dd.S, dHq, dSA2, dY, dY, H, I, tdn, "decode_down", "gemm_down");
            set(k_comb, {dY, d_inv, r.d_rw, dO}, {H});
            enq(k_comb, {(size_t)(H + 63) / 64 * 64, (size_t)T}, {64, 1}, ev, "combine");
            return;
        }
        if (!prefill) {
            const size_t gw = 16 * gu[0], dw = 16 * dn[0];
            if (bc_gu) set(k_gu, {r.d_ids, dX, dg.B, dg.O, sg_used, dg.SR, du.B, du.O, du.S, du.SR, dH}, {I, H});
            else set(k_gu, {r.d_ids, dX, dg.B, sg_used, du.B, du.S, dH}, {I, H});
            enq(k_gu, {(I + gw - 1) / gw * gw * gu[1], (size_t)G}, {gw * gu[1], 1}, ev, "gate_up");
            set(k_dn, {r.d_ids, dH, r.d_rw, dd.B, dd.O, dd.S, dd.SR, down_sum ? dO : dY}, {H, I});
            enq(k_dn, {(H + dw - 1) / dw * dw * dn[1], (size_t)(down_sum ? T : G)}, {dw * dn[1], 1}, ev,
                down_sum ? "down_sum" : "down");
            if (!down_sum) {
                set(k_rd, {dY, dO}, {H});
                enq(k_rd, {(size_t)(H + 63) / 64 * 64, (size_t)T}, {64, 1}, ev, "reduce");
            }
            return;
        }
        const size_t tiles = (G + tgu[0] * tgu[2] - 1) / (tgu[0] * tgu[2]) + E;
        auto grid = [&](int N, const int *t) {
            return std::vector<size_t>{(size_t)((N + t[1] * t[3] - 1) / (t[1] * t[3])) * 16 * t[2] * t[3], tiles};
        };
        const size_t rwg = route_wg(k_route);
        set(k_route, {r.d_ids, d_meta, d_perm, d_inv}, {G});
        enq(k_route, {rwg}, {rwg}, ev, "route");
        set(k_gather, {dX, d_perm, dXs}, {H});
        enq(k_gather, {256, (size_t)G}, {256, 1}, ev, "gather");
        if (bc_gu) set(k_gu, {d_meta, dXs, dg.B, dg.O, sg_used, du.B, du.O, du.S, dH}, {I, H});
        else set(k_gu, {d_meta, dXs, dg.B, sg_used, du.B, du.S, dH}, {I, H});
        enq(k_gu, grid(I, tgu), {(size_t)16 * tgu[2] * tgu[3], 1}, ev, "gate_up");
        set(k_dn, {d_meta, d_perm, r.d_rw, dH, dd.B, dd.O, dd.S, dO32}, {H, I});
        enq(k_dn, grid(H, tdn), {(size_t)16 * tdn[2] * tdn[3], 1}, ev, "down_combine");
        set(k_fin, {dO32, dO}, {});
        enq(k_fin, {(size_t)T * H}, {256}, ev, "finalize");
    };

    // ---- fp64 reference on route 0 (check tokens spread over T)
    std::vector<int> ct;
    for (int i = 0; i < std::min(check, T); ++i)
        ct.push_back(T <= check ? i : (int)((long long)i * (T - 1) / std::max(1, check - 1)));
    auto check_out = [&](const char *who) {
        run(R[0], nullptr);
        std::vector<dt16> O((size_t)T * H);
        CL_CHECK(clEnqueueReadBuffer(q, dO, CL_TRUE, 0, O.size() * 2, O.data(), 0, nullptr, nullptr));
        double max_err = 0.0, max_ref = 0.0;
        for (int t : ct) {
            std::vector<double> o(H, 0.0);
            for (int j = 0; j < TOPK; ++j) {
                const int g = t * TOPK + j, e = R[0].ids[g];
                std::vector<float> h(I);
#pragma omp parallel for
                for (int n = 0; n < I; ++n) {
                    std::vector<int8_t> cg(H), cu(H);
                    if (bc_gu) {
                        bitcos_decode_col(bg.raw[e], n, cg.data());
                        bitcos_decode_col(bu.raw[e], n, cu.data());
                    } else
                        for (int k = 0; k < H; ++k) cg[k] = (int8_t)ig.w(e, k, n), cu[k] = (int8_t)iu.w(e, k, n);
                    double sg = 0.0, su = 0.0;
                    for (int k = 0; k < H; ++k) {
                        const double x = tof(X[(size_t)t * H + k]);
                        const double s_g = bc_gu ? e4m3_to_f(bg.S[bg.s_idx(e, k / kGS, n)]) : e4m3_to_f(ig.S[ig.s_idx(e, k / kGS, n)]);
                        const double s_u = bc_gu ? e4m3_to_f(bu.S[bu.s_idx(e, k / kGS, n)]) : e4m3_to_f(iu.S[iu.s_idx(e, k / kGS, n)]);
                        sg += x * cg[k] * s_g;
                        su += x * cu[k] * s_u;
                    }
                    h[n] = tof(fromf((float)(sg / (1.0 + std::exp(-sg)) * su)));
                }
                const double rw = tof(R[0].rw[g]);
#pragma omp parallel for
                for (int n = 0; n < H; ++n) {
                    std::vector<int8_t> cd(I);
                    bitcos_decode_col(bd.raw[e], n, cd.data());
                    double s = 0.0;
                    for (int k = 0; k < I; ++k) s += h[k] * cd[k] * e4m3_to_f(bd.S[bd.s_idx(e, k / kGS, n)]);
#pragma omp atomic
                    o[n] += s * rw;
                }
            }
            for (int n = 0; n < H; ++n) {
                max_ref = std::max(max_ref, std::fabs(o[n]));
                max_err = std::max(max_err, std::fabs(o[n] - tof(O[(size_t)t * H + n])));
            }
        }
        const double rel = max_err / std::max(max_ref, 1e-30);
        std::cout << "check " << who << " vs fp64 reference (" << ct.size() << " tokens): max_abs_err " << std::scientific
                  << std::setprecision(3) << max_err << " max|ref| " << max_ref << " rel " << rel << " (gate " << tol << ") -> "
                  << (rel <= tol ? "PASS" : "FAIL") << std::fixed << "\n";
        return rel <= tol;
    };
    bool ok = check_out("kernels");
    if (neg) {
        sg_used = du.S;
        const bool passed = check_out("NEG-CONTROL (up scales on gate, must FAIL)");
        std::cout << "negative control: " << (passed ? "BROKEN (the check did not catch it)" : "OK (caught)") << "\n";
        ok &= !passed;
        sg_used = dg.S;
    }

    // ---- timing: warm-up, then iters x routes calls; per-kernel and block (first start -> last end) medians
    if (pin >= 0) std::cout << "pin: all threads -> cpu " << pin << (pin_all_threads(pin) ? "" : " FAILED") << "\n";
    for (const auto w0 = std::chrono::steady_clock::now();
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < warm_ms;) {
        for (const auto &r : R) run(r, nullptr);
        CL_CHECK(clFinish(q));
    }
    // per label: summed over the call's launches of that label (panel mode launches per expert group)
    std::vector<std::string> names;
    std::vector<std::vector<double>> per;
    std::vector<double> blk;
    double bytes_sum = 0.0;
    std::vector<double> ebytes_gu(E), ebytes_dn(E);
    for (int e = 0; e < E; ++e) {
        ebytes_gu[e] = bc_gu ? bg.expert_bytes(e, ls_gu) + bu.expert_bytes(e, ls_gu) : 2 * ig.expert_bytes();
        ebytes_dn[e] = bd.expert_bytes(e, ls_dn);
    }
    for (int it = 0; it < iters; ++it)
        for (const auto &r : R) {
            std::vector<cl_event> ev;
            std::vector<std::string> evl;
            lab = &evl;
            run(r, &ev);
            CL_CHECK(clWaitForEvents((cl_uint)ev.size(), ev.data()));
            cl_ulong first = ~0ull, last = 0;
            std::vector<double> sum(names.size(), 0.0);
            for (size_t k = 0; k < ev.size(); ++k) {
                cl_ulong s0, s1;
                clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_START, sizeof s0, &s0, nullptr);
                clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_END, sizeof s1, &s1, nullptr);
                const size_t li = std::find(names.begin(), names.end(), evl[k]) - names.begin();
                if (li == names.size()) names.push_back(evl[k]), per.emplace_back(), sum.push_back(0.0);
                sum[li] += (s1 - s0) * 1e-3;
                first = std::min(first, s0), last = std::max(last, s1);
                clReleaseEvent(ev[k]);
            }
            for (size_t li = 0; li < names.size(); ++li) per[li].push_back(sum[li]);
            blk.push_back((last - first) * 1e-3);
        }
    for (const auto &r : R) {
        std::vector<int> u(r.ids);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        for (int e : u) bytes_sum += ebytes_gu[e] + ebytes_dn[e];
    }
    const double bytes = bytes_sum / routes;  // weight bytes per call (distinct experts, mean over routes)
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::cout << std::setprecision(1);
    for (size_t k = 0; k < names.size(); ++k) std::cout << "  " << std::left << std::setw(14) << names[k] << std::right
                                                        << std::setw(10) << med(per[k]) << " us\n";
    const double us = med(blk), gbs = bytes / (us * 1e3), flops = 2.0 * G * 3.0 * H * I;
    std::cout << "bits/weight (incl. scales, BITCOS pad and ranks): gate/up "
              << std::setprecision(3) << 8.0 * (ebytes_gu[0] / 2) / ((double)H * I) << ", down "
              << 8.0 * ebytes_dn[0] / ((double)H * I) << "\n";
    std::cout << std::setprecision(1) << "RESULT T=" << T << " "
              << (prefill ? (pnl ? "prefill-panel" : (wg || i8wg ? "prefill-" + pfk + (wg && rank_tab ? "-rt" : "") : "prefill"))
                          : "decode")
              << " gu=" << gu_fmt << (gu_i8 ? "-i8" : "") << (gu_pc ? "-pc" : "")
              << ": block " << us << " us, weights " << std::setprecision(2) << bytes / 1e6 << " MB/call -> "
              << std::setprecision(1) << gbs << " GB/s";
    if (peak > 0) std::cout << " (" << 100.0 * gbs / peak << "% of " << peak << ")";
    std::cout << ", " << std::setprecision(2) << flops / (us * 1e6) << " TFLOPS effective"
              << (ok ? "" : "  [CHECK FAILED: do not use]") << "\n";
    return ok ? 0 : 2;
}
