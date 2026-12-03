// Driver for the BITCOS MoE expert GEMVs (bitcos_moe.cl): random ternary experts at zero density --z, packed
// per expert as pack_bitcos + sign interleave (common/bitcos.hpp), a host reference on one layer, and
// device-event timing over SETS distinct layers of weights (nothing is reused from cache between layers).
// CLI and output match int2_moe_ocl; the third tile field is the bitmap prefetch distance (<= 1: none).
//
//   source /swtools/intel/2026.0/oneapi-vars.sh --force
//   make && cd build && ./bitcos_moe_ocl --t 1 --z 0.40 --gu 1,1,1 --dn 1,1,1
#include <CL/cl.h>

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

#include "bitcos_moe.hpp"

#define CL_CHECK(x)                                                                         \
    do {                                                                                    \
        cl_int e_ = (x);                                                                    \
        if (e_ != CL_SUCCESS) {                                                             \
            std::cerr << #x << " failed: " << e_ << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct Tile {
    int nsg = 1, ls = 1, pfd = 0;
    std::string opts() const {
        return " -DNSG_N=" + std::to_string(nsg) + " -DLS=" + std::to_string(ls) + (pfd > 1 ? " -DPFD=" + std::to_string(pfd) : "");
    }
    std::string str() const { return "nsg=" + std::to_string(nsg) + " ls=" + std::to_string(ls) + " pfd=" + std::to_string(pfd); }
};

static Tile parse_tile(const std::string &s) {
    Tile t;
    char c;
    std::istringstream in(s);
    in >> t.nsg >> c >> t.ls >> c >> t.pfd;
    return t;
}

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
    int T = 1, E = 128, TOPK = 8, H = 2048, I = 768, sets = 48, iters = 20;
    double z = 0.40;
    int il_pad = 0;
    bool fused = false, int8 = false;
    Tile gu, dn;
    std::string dir = ".";
    std::string xopts = "-DSIGN_IL -DLUT_HB -DU2 -DA2D -DNPS -DSLM32 -DLB0 -DSGP -DW16 -DLUT_T";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--t") T = std::stoi(next());
        else if (a == "--e") E = std::stoi(next());
        else if (a == "--topk") TOPK = std::stoi(next());
        else if (a == "--h") H = std::stoi(next());
        else if (a == "--i") I = std::stoi(next());
        else if (a == "--z") z = std::stod(next());
        else if (a == "--sets") sets = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--gu") gu = parse_tile(next());
        else if (a == "--dn") dn = parse_tile(next());
        else if (a == "--dir") dir = next();
        else if (a == "--fused") fused = true;
        else if (a == "--opts") xopts = next();
        else if (a == "--add") xopts += " " + next();
        else if (a == "--int8") int8 = true;
        else if (a == "--il-pad") il_pad = std::stoi(next());
        else {
            std::cerr << "usage: " << argv[0]
                      << " [--t T] [--e E] [--topk K] [--h H] [--i I] [--z Z] [--sets S] [--iters N]"
                         " [--gu nsg,ls,pfd] [--dn nsg,ls,pfd] [--dir kernel_dir] [--fused] [--opts \"-D...\"] [--il-pad 0|2] [--int8]\n";
            return 1;
        }
    }
    if (H % (128 * gu.ls) || I % (128 * dn.ls) || H % 16 || I % 16) {
        std::cerr << "need H % (128 * gu.ls) == 0, I % (128 * dn.ls) == 0\n";
        return 1;
    }
    const int G = T * TOPK;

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
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    CL_CHECK(err);
    std::cout << "Device: " << name << "\nProblem: T=" << T << " E=" << E << " topk=" << TOPK << " H=" << H
              << " I=" << I << " sets=" << sets << " BITCOS z=" << z << "\nTiles: gate_up " << gu.str() << ", down "
              << dn.str() << "\nOpts: " << xopts << "\n";

    const std::string src = read_file(dir + (int8 ? "/bitcos_moe_i8.cl" : "/bitcos_moe.cl"));
    auto build = [&](const Tile &t) {
        const char *p = src.c_str();
        cl_program prog = clCreateProgramWithSource(ctx, 1, &p, nullptr, &err);
        CL_CHECK(err);
        const std::string opts = "-cl-std=CL3.0 -I " + dir + " -DTOPK=" + std::to_string(TOPK) + t.opts() + " " + xopts;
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
    cl_program pgu = build(gu), pdn = build(dn);
    auto kern = [&](cl_program p, const char *n) {
        cl_kernel k = clCreateKernel(p, n, &err);
        CL_CHECK(err);
        return k;
    };
    const std::string kp = int8 ? "bitcos_moe_i8_" : "bitcos_moe_";
    cl_kernel k_gu = kern(pgu, (kp + "gate_up").c_str()), k_dn = kern(pdn, (kp + "down").c_str()),
              k_rd = kern(pdn, (kp + "reduce").c_str()), k_ds = kern(pdn, (kp + "down_sum").c_str());

    // layer 0 is packed (and kept for the reference); the other layers upload the same words into their own buffers
    std::mt19937 rng(42);
    Proj gate{E, H, I}, up{E, H, I}, down{E, I, H};
    fill_proj(gate, z, gu.ls, rng, 1, il_pad);
    fill_proj(up, z, gu.ls, rng, 2, il_pad);
    fill_proj(down, z, dn.ls, rng, 3, il_pad);
    struct Dev { cl_mem B, O, S, SR; };
    static const char zeros[64] = {};
    auto mk = [&](const void *p, size_t bytes) {
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, std::max<size_t>(bytes, 64),
                                  const_cast<void *>(bytes ? p : (const void *)zeros), &err);
        CL_CHECK(err);
        return m;
    };
    auto upload = [&](const Proj &p) {
        return Dev{mk(p.buf.data(), p.buf.size() * 4), mk(p.off.data(), p.off.size() * 4), mk(p.S.data(), p.S.size() * 2),
                   mk(p.SR.data(), p.SR.size() * 4)};
    };
    std::vector<Dev> dg(sets), du(sets), dd(sets);
    for (int l = 0; l < sets; ++l) {
        dg[l] = upload(gate);
        du[l] = upload(up);
        dd[l] = upload(down);
    }

    std::vector<dt16> X((size_t)T * H), RW(G);
    std::vector<int> ids(G);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), ur(0.05f, 1.0f);
    for (auto &x : X) x = fromf(ux(rng));
    for (int t = 0; t < T; ++t) {
        std::vector<int> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        float sum = 0.0f;
        std::vector<float> w(TOPK);
        for (int j = 0; j < TOPK; ++j) sum += (w[j] = ur(rng));
        for (int j = 0; j < TOPK; ++j) {
            ids[t * TOPK + j] = perm[j];
            RW[t * TOPK + j] = fromf(w[j] / sum);
        }
    }
    cl_mem dX = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, X.size() * 2, X.data(), &err);
    cl_mem dRW = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, RW.size() * 2, RW.data(), &err);
    cl_mem dIds = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ids.size() * 4, ids.data(), &err);
    cl_mem dH = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)G * I * 2, nullptr, &err);
    cl_mem dY = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)G * H * 4, nullptr, &err);
    cl_mem dO = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)T * H * 2, nullptr, &err);
    CL_CHECK(err);

    const size_t gu_global[2] = {(size_t)((I + 16 * gu.nsg - 1) / (16 * gu.nsg)) * 16 * gu.nsg * gu.ls, (size_t)G};
    const size_t gu_local[2] = {(size_t)16 * gu.nsg * gu.ls, 1};
    const size_t dn_global[2] = {(size_t)((H + 16 * dn.nsg - 1) / (16 * dn.nsg)) * 16 * dn.nsg * dn.ls, (size_t)G};
    const size_t dn_local[2] = {(size_t)16 * dn.nsg * dn.ls, 1};
    const size_t rd_global[2] = {(size_t)(H + 63) / 64 * 64, (size_t)T};
    const size_t rd_local[2] = {64, 1};
    const size_t ds_global[2] = {dn_global[0], (size_t)T};
    const int n_ev = fused ? 2 : 3;

    auto set = [&](cl_kernel k, int i, auto v) { CL_CHECK(clSetKernelArg(k, i, sizeof(v), &v)); };
    auto run_layer = [&](int l, cl_event *ev) {
        set(k_gu, 0, dIds), set(k_gu, 1, dX), set(k_gu, 2, dg[l].B), set(k_gu, 3, dg[l].O), set(k_gu, 4, dg[l].S),
            set(k_gu, 5, dg[l].SR), set(k_gu, 6, du[l].B), set(k_gu, 7, du[l].O), set(k_gu, 8, du[l].S),
            set(k_gu, 9, du[l].SR), set(k_gu, 10, dH), set(k_gu, 11, I), set(k_gu, 12, H);
        CL_CHECK(clEnqueueNDRangeKernel(q, k_gu, 2, nullptr, gu_global, gu_local, 0, nullptr, ev ? &ev[0] : nullptr));
        cl_kernel k = fused ? k_ds : k_dn;
        set(k, 0, dIds), set(k, 1, dH), set(k, 2, dRW), set(k, 3, dd[l].B), set(k, 4, dd[l].O), set(k, 5, dd[l].S),
            set(k, 6, dd[l].SR), set(k, 7, fused ? dO : dY), set(k, 8, H), set(k, 9, I);
        CL_CHECK(clEnqueueNDRangeKernel(q, k, 2, nullptr, fused ? ds_global : dn_global, dn_local, 0, nullptr,
                                        ev ? &ev[1] : nullptr));
        if (fused) return;
        set(k_rd, 0, dY), set(k_rd, 1, dO), set(k_rd, 2, H);
        CL_CHECK(clEnqueueNDRangeKernel(q, k_rd, 2, nullptr, rd_global, rd_local, 0, nullptr, ev ? &ev[2] : nullptr));
    };

    // correctness on layer 0
    run_layer(0, nullptr);
    std::vector<dt16> O((size_t)T * H);
    CL_CHECK(clEnqueueReadBuffer(q, dO, CL_TRUE, 0, O.size() * 2, O.data(), 0, nullptr, nullptr));
    double max_err = 0.0, max_ref = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> o(H, 0.0);
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j, e = ids[g];
            const auto cg = gate.decode(e), cu = up.decode(e), cd = down.decode(e);
            std::vector<float> h(I);
            for (int n = 0; n < I; ++n) {
                double sg = 0.0, su = 0.0;
                for (int k = 0; k < H; ++k) {
                    const double x = tof(X[(size_t)t * H + k]);
                    const size_t si = ((size_t)e * (H / kGS) + k / kGS) * I + n;
                    sg += x * cg[(size_t)n * H + k] * tof(gate.S[si]);
                    su += x * cu[(size_t)n * H + k] * tof(up.S[si]);
                }
                h[n] = tof(fromf((float)(sg / (1.0 + std::exp(-sg)) * su)));
            }
            for (int n = 0; n < H; ++n) {
                double s = 0.0;
                for (int k = 0; k < I; ++k)
                    s += h[k] * cd[(size_t)n * I + k] * tof(down.S[((size_t)e * (I / kGS) + k / kGS) * H + n]);
                o[n] += s * tof(RW[g]);
            }
        }
        for (int n = 0; n < H; ++n) {
            max_ref = std::max(max_ref, std::fabs(o[n]));
            max_err = std::max(max_err, std::fabs(o[n] - tof(O[(size_t)t * H + n])));
        }
    }
    const double rel = max_err / std::max(max_ref, 1e-30);
    std::cout << "check: max_abs_err " << std::scientific << std::setprecision(3) << max_err << " (max |ref| "
              << max_ref << ", rel " << rel << ") " << (rel < (int8 ? 5e-2 : 1e-2) ? "PASS" : "FAIL") << std::fixed << "\n";

    // warm up for WARM_MS of back-to-back layers: the GPU clock ramps slowly after the idle host setup
    const double warm_ms = std::getenv("WARM_MS") ? std::atof(std::getenv("WARM_MS")) : 1000.0;
    for (const auto w0 = std::chrono::steady_clock::now();
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < warm_ms;) {
        for (int l = 0; l < sets; ++l) run_layer(l, nullptr);
        CL_CHECK(clFinish(q));
    }
    std::vector<double> t_gu, t_dn, t_rd;
    for (int it = 0; it < iters; ++it)
        for (int l = 0; l < sets; ++l) {
            cl_event ev[3];
            run_layer(l, ev);
            CL_CHECK(clWaitForEvents(n_ev, ev));
            double d[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < n_ev; ++k) {
                cl_ulong s0, s1;
                clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_START, sizeof s0, &s0, nullptr);
                clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_END, sizeof s1, &s1, nullptr);
                d[k] = (s1 - s0) * 1e-3;
                clReleaseEvent(ev[k]);
            }
            t_gu.push_back(d[0]);
            t_dn.push_back(d[1]);
            t_rd.push_back(d[2]);
        }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    // actual bytes of the distinct experts touched: BITCOS words (incl. sign-interleave pad) + scales + slice ranks
    std::vector<int> uniq(ids);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    auto pbytes = [&](const Proj &p, int ls) {
        double b = 0.0;
        for (int e : uniq) b += p.expert_bytes(e, ls);
        return b;
    };
    const double gu_bytes = pbytes(gate, gu.ls) + pbytes(up, gu.ls), dn_bytes = pbytes(down, dn.ls);
    const double i2_bytes = uniq.size() * 3.0 * ((double)H * I / 4 + (double)H / kGS * I * 2);
    const double a = med(t_gu), b = med(t_dn), c = med(t_rd);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::cout << std::setprecision(3) << "bits/weight (incl. scales): "
              << 8.0 * (gu_bytes + dn_bytes) / (uniq.size() * 3.0 * H * I) << " (int2: "
              << 8.0 * i2_bytes / (uniq.size() * 3.0 * H * I) << ")\n";
    std::cout << std::setprecision(2) << "gate_up " << a << " us (" << gu_bytes / (a * 1e-6) / gib << " GiB/s)  down " << b
              << " us (" << dn_bytes / (b * 1e-6) / gib << " GiB/s)  reduce " << c << " us  | layer " << a + b + c
              << " us, " << (gu_bytes + dn_bytes) / ((a + b + c) * 1e-6) / gib << " GiB/s, x48 layers = "
              << 48 * (a + b + c) * 1e-3 << " ms\n";
    return 0;
}
