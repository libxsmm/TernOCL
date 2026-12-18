// Megakernel micro-benchmarks on B70: grid barrier latency, persistent GEMV sequence bandwidth.
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>

#include "cl_util.hpp"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct gemv_op_t {
    cl_ulong B, S, a, out;
    cl_int N, K, nsgn, pad;
};

static int pick_nsgn(int N, int K, int G, int nsg) {
    double best = -1;
    int bn = 1;
    for (int n = 1; n <= nsg; n *= 2) {
        if (nsg % n) continue;
        int ls = nsg / n, ntask = (N / 16 + n - 1) / n, nsteps = K / 128;
        if (ntask < 1) break;
        double b1 = (double)ntask / (G * std::ceil((double)ntask / G));
        double b2 = (double)nsteps / (ls * std::ceil((double)nsteps / ls));
        double sc = b1 * b2;
        if (sc >= best - 1e-9) best = sc, bn = n;
    }
    return bn;
}

int main(int argc, char **argv) {
    Cl cl;
    cl.init();
    setvbuf(stdout, nullptr, _IOLBF, 0);
    cl_uint cu;
    size_t mwg;
    cl_ulong lmem, gmem;
    clGetDeviceInfo(cl.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, nullptr);
    clGetDeviceInfo(cl.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof mwg, &mwg, nullptr);
    clGetDeviceInfo(cl.dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lmem, &lmem, nullptr);
    clGetDeviceInfo(cl.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gmem, &gmem, nullptr);
    printf("device %s CUs %u maxWG %zu SLM %lu KB mem %.1f GB\n", cl.dev_name().c_str(), cu, mwg, lmem / 1024,
           gmem / 1e9);
    const char *dir = getenv("MK_DIR") ? getenv("MK_DIR") : ".";
    const char *tern = getenv("TERNOCL") ? getenv("TERNOCL") : ".";
    const char *mode = argc > 1 ? argv[1] : "all";
    std::vector<int> wgs = {256, 512, 1024};
    std::vector<int> grids = {16, 32, 64, 128};
    if (getenv("WGS")) wgs = {atoi(getenv("WGS"))};
    if (getenv("GRIDS")) {
        grids.clear();
        for (char *p = getenv("GRIDS"); *p;) {
            grids.push_back(strtol(p, &p, 10));
            if (*p) ++p;
        }
    }

    unsigned *ctr = (unsigned *)cl.dalloc(4096);
    unsigned *sink = (unsigned *)cl.dalloc(4096);

    // ---- GEMV weights: per layer qkv+z (16384x5120), ssm_out (5120x6144), gate_up (34816x5120), down (5120x17408)
    struct Shape { int N, K; };
    std::vector<Shape> layer = {{16384, 5120}, {5120, 6144}, {34816, 5120}, {5120, 17408}};
    const int L = getenv("LAYERS") ? atoi(getenv("LAYERS")) : 8;
    std::vector<gemv_op_t> ops;
    std::vector<uint32_t> b0;
    const bool tiled = getenv("MK_OPTS") && strstr(getenv("MK_OPTS"), "TILED");
    std::vector<void *> outs;
    size_t bytes_total = 0;
    std::mt19937 rng(1);
    std::vector<uint16_t> ah(17408);
    for (auto &v : ah) {
        float f = std::uniform_real_distribution<float>(-1, 1)(rng);
        // float -> half (normal range)
        uint32_t x;
        memcpy(&x, &f, 4);
        uint32_t s = (x >> 16) & 0x8000, e = ((x >> 23) & 0xff), m = x & 0x7fffff;
        v = e < 103 ? s : (uint16_t)(s | ((e - 112) << 10) | (m >> 13));
    }
    void *a_d = cl.dalloc(17408 * 2);
    cl.h2d(a_d, ah.data(), ah.size() * 2);
    if (!strcmp(mode, "all") || !strcmp(mode, "gemv")) {
        for (int l = 0; l < L; ++l)
            for (auto sh : layer) {
                size_t nb = (size_t)sh.K / 16 * sh.N * 4, ns = (size_t)sh.K / 128 * sh.N * 2;
                std::vector<uint32_t> b(nb / 4);
                for (auto &w : b) {
                    uint32_t x = 0;
                    for (int j = 0; j < 16; ++j) {
                        uint32_t c = rng() % 3;
                        x |= (c == 2 ? 3u : c) << (2 * j);
                    }
                    w = x;
                }
                std::vector<uint16_t> s(ns / 2, 0x2000);  // ~0.0078
                if (ops.empty()) b0 = b;
                if (tiled) {
                    std::vector<uint32_t> bt(b.size());
                    const int nst = sh.K / 128;
                    for (int cb = 0; cb < sh.N / 16; ++cb)
                        for (int st = 0; st < nst; ++st)
                            for (int r = 0; r < 8; ++r)
                                for (int l = 0; l < 16; ++l)
                                    bt[(((size_t)cb * nst + st) * 8 + r) * 16 + l] =
                                        b[(size_t)(st * 8 + r) * sh.N + cb * 16 + l];
                    b.swap(bt);
                }
                gemv_op_t op{};
                op.B = (cl_ulong)cl.dalloc(nb + (24 << 20));
                op.S = (cl_ulong)cl.dalloc(ns + (24 << 20));
                cl.h2d((void *)op.B, b.data(), nb);
                cl.h2d((void *)op.S, s.data(), ns);
                op.a = (cl_ulong)a_d;
                op.out = (cl_ulong)cl.dalloc(sh.N * 4);
                op.N = sh.N;
                op.K = sh.K;
                ops.push_back(op);
                bytes_total += nb + ns;
            }
        printf("gemv set: %d layers, %zu ops, %.1f MB weights\n", L, ops.size(), bytes_total / 1e6);
    }
    gemv_op_t *ops_d = ops.empty() ? nullptr : (gemv_op_t *)cl.dalloc(ops.size() * sizeof(gemv_op_t));

    for (int wg : wgs) {
        std::string opts = std::string("-cl-std=CL3.0 -I") + tern + " -I" + tern + "/../common -DWG=" + std::to_string(wg);
        if (getenv("MK_OPTS")) opts += std::string(" ") + getenv("MK_OPTS");
        cl_program p = cl.build(std::string(dir) + "/ubench.cl", opts);
        cl_kernel kb = cl.kernel(p, "barrier_bench");
        cl_kernel kg = cl.kernel(p, "gemv_seq");
        for (int G : grids) {
            if (!strcmp(mode, "all") || !strcmp(mode, "barrier")) {
                int iters = 20000;
                cl.zero(ctr, 4);
                CLCHK(cl.setptr(kb, 0, ctr));
                karg(kb, 1, iters);
                CLCHK(cl.setptr(kb, 2, sink));
                size_t gs = (size_t)G * wg, ls = wg;
                // warm-up
                {
                    int it0 = 100;
                    karg(kb, 1, it0);
                    CLCHK(clEnqueueNDRangeKernel(cl.q, kb, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
                    CLCHK(clFinish(cl.q));
                    karg(kb, 1, iters);
                    cl.zero(ctr, 4);
                }
                double t0 = now();
                CLCHK(clEnqueueNDRangeKernel(cl.q, kb, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
                CLCHK(clFinish(cl.q));
                double t = now() - t0;
                printf("barrier WG=%4d G=%4d : %.3f us/barrier\n", wg, G, t / iters * 1e6);
            }
            if (!ops.empty()) {
                const int nsg = wg / 16;
                for (auto &op : ops) {
                    op.nsgn = pick_nsgn(op.N, op.K, G, nsg);
                    if (getenv("NSGN")) op.nsgn = atoi(getenv("NSGN"));
                }
                cl.h2d(ops_d, ops.data(), ops.size() * sizeof(gemv_op_t));
                int nops = ops.size(), reps = 10;
                size_t gs = (size_t)G * wg, ls = wg;
                cl_kernel kf = cl.kernel(p, "gemv_flat_seq");
                cl_kernel kp = tiled ? cl.kernel(p, "gemv_pre_seq") : nullptr;
                std::vector<cl_kernel> ks = {kg, kf};
                if (kp) ks.push_back(kp);
                if (getenv("ONLY_PRE") && kp) ks = {kp};
                for (cl_kernel kk : ks) {
                const char *kname = kk == kg ? "tasks" : kk == kf ? "flat" : "pre";
                CLCHK(cl.setptr(kk, 0, ctr));
                CLCHK(cl.setptr(kk, 1, ops_d));
                karg(kk, 2, nops);
                // correctness pass: zeroed outputs, one rep
                {
                    for (auto &op : ops) cl.zero((void *)op.out, op.N * 4);
                    int r1 = 1, s1 = 1;
                    karg(kk, 3, r1);
                    karg(kk, 4, s1);
                    cl.zero(ctr, 4);
                    CLCHK(clEnqueueNDRangeKernel(cl.q, kk, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
                    CLCHK(clFinish(cl.q));
                    const auto &op = ops[0];
                    std::vector<float> o(op.N);
                    cl.d2h(o.data(), (void *)op.out, op.N * 4);
                    const std::vector<uint32_t> &b = b0;
                    auto h2f = [](uint16_t h) {
                        uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
                        uint32_t x = e ? (s | ((e + 112) << 23) | (m << 13)) : s;
                        float f;
                        memcpy(&f, &x, 4);
                        return f;
                    };
                    double maxe = 0;
                    for (int n = 0; n < op.N; n += 97) {
                        double acc = 0;
                        for (int k = 0; k < op.K; ++k) {
                            uint32_t c = (b[(size_t)(k / 16) * op.N + n] >> (2 * (k % 16))) & 3;
                            int v = c == 3 ? -1 : (int)c;
                            acc += v * h2f(ah[k]);
                        }
                        acc *= h2f(0x2000);
                        maxe = std::max(maxe, std::fabs(acc - o[n]));
                    }
                    printf("  [%s] check op0 max abs err %.3g\n", kname, maxe);
                }
                for (int sync = 1; sync >= 0; --sync) {
                    karg(kk, 4, sync);
                    karg(kk, 3, reps);
                    double t = 1e9;
                    for (int trial = 0; trial < 5; ++trial) {
                        cl.zero(ctr, 4);
                        CLCHK(clFinish(cl.q));
                        double t0 = now();
                        CLCHK(clEnqueueNDRangeKernel(cl.q, kk, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
                        CLCHK(clFinish(cl.q));
                        t = std::min(t, (now() - t0) / reps);
                    }
                    printf("gemv_%s WG=%4d G=%4d sync=%d : %.3f ms per pass, %.1f GB/s, per layer %.1f us "
                           "(nsgn %d/%d/%d/%d)\n",
                           kname, wg, G, sync, t * 1e3, bytes_total / t / 1e9, t / L * 1e6, ops[0].nsgn, ops[1].nsgn,
                           ops[2].nsgn, ops[3].nsgn);
                }
                }
                clReleaseKernel(kf);
            }
        }
        clReleaseKernel(kb);
        clReleaseKernel(kg);
        clReleaseProgram(p);
    }
    return 0;
}
