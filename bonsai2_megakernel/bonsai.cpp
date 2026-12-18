// Bonsai 2 27B megakernel host: GGUF (PQ2_0) loader, weight repack, decode loop on an Intel Xe2 GPU.
//   bonsai <model.gguf> <prompt_ids_file> [n_gen]
// prompt_ids_file: whitespace-separated token ids. Prints generated ids on stdout, timings on stderr.
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <type_traits>
#include <map>
#include <algorithm>
#include <string>
#include <vector>

#include "cl_util.hpp"
#include "model.h"
#include "pm.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ------------------------------------------------------------------ GGUF
struct Tensor {
    std::vector<uint64_t> dims;
    uint32_t type;
    const uint8_t *data;
};
struct Gguf {
    std::map<std::string, Tensor> t;
    std::map<std::string, std::vector<int32_t>> i32arr;
    std::map<std::string, double> num;
    std::map<std::string, std::string> str;
    const uint8_t *base = nullptr;
    size_t size = 0;

    void load(const char *path) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            perror(path);
            exit(1);
        }
        struct stat st;
        fstat(fd, &st);
        size = st.st_size;
        base = (const uint8_t *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            perror("mmap");
            exit(1);
        }
        const uint8_t *p = base;
        auto rd = [&](void *d, size_t n) { memcpy(d, p, n), p += n; };
        auto u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
        auto u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
        auto rstr = [&]() { uint64_t n = u64(); std::string s((const char *)p, n); p += n; return s; };
        if (memcmp(p, "GGUF", 4)) {
            fprintf(stderr, "not gguf\n");
            exit(1);
        }
        p += 4;
        u32();
        uint64_t nt = u64(), nkv = u64();
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        std::function<void(const std::string &, uint32_t, bool)> rval;
        rval = [&](const std::string &k, uint32_t ty, bool top) {
            if (ty == 8) {
                std::string s = rstr();
                if (top) str[k] = s;
            } else if (ty == 9) {
                uint32_t et = u32();
                uint64_t n = u64();
                if (et == 5 && top) {
                    std::vector<int32_t> v(n);
                    rd(v.data(), n * 4);
                    i32arr[k] = v;
                } else if (et != 8 && et != 9) {
                    p += n * sz[et];
                } else
                    for (uint64_t i = 0; i < n; ++i) rval(k, et, false);
            } else {
                double v = 0;
                switch (ty) {
                case 0: v = *(uint8_t *)p; break;
                case 1: v = *(int8_t *)p; break;
                case 2: v = *(uint16_t *)p; break;
                case 3: v = *(int16_t *)p; break;
                case 4: v = *(uint32_t *)p; break;
                case 5: v = *(int32_t *)p; break;
                case 6: v = *(float *)p; break;
                case 7: v = *(uint8_t *)p; break;
                case 10: v = (double)*(uint64_t *)p; break;
                case 11: v = (double)*(int64_t *)p; break;
                case 12: v = *(double *)p; break;
                }
                p += sz[ty];
                if (top) num[k] = v;
            }
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rstr();
            uint32_t ty = u32();
            rval(k, ty, true);
        }
        std::vector<std::pair<std::string, uint64_t>> offs;
        for (uint64_t i = 0; i < nt; ++i) {
            std::string name = rstr();
            uint32_t nd = u32();
            Tensor tt;
            for (uint32_t d = 0; d < nd; ++d) tt.dims.push_back(u64());
            tt.type = u32();
            offs.push_back({name, u64()});
            t[name] = tt;
        }
        uint64_t align = num.count("general.alignment") ? (uint64_t)num["general.alignment"] : 32;
        uint64_t data0 = ((p - base) + align - 1) / align * align;
        for (auto &o : offs) t[o.first].data = base + data0 + o.second;
    }
    const Tensor &get(const std::string &n) {
        auto it = t.find(n);
        if (it == t.end()) {
            fprintf(stderr, "missing tensor %s\n", n.c_str());
            exit(1);
        }
        return it->second;
    }
};

static uint16_t f2h(float f) {  // round to nearest even, subnormals kept
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t)(s | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t)(s | r);
}

static float h2f(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = s;
        else {
            int ee = -1;
            do { ++ee; m <<= 1; } while (!(m & 0x400));
            x = s | ((uint32_t)(112 - ee) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) x = s | 0x7f800000u | (m << 13);
    else x = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

// ------------------------------------------------------------------ engine
struct Engine {
    Cl cl;
    Gguf g;
    int G = 32, WGS = 1024, T = 0;
    size_t dev_bytes = 0;
    uint8_t lut[256];

    void *upload(const void *h, size_t n) {
        void *d = cl.dalloc(n);
        cl.h2d(d, h, n);
        dev_bytes += n;
        return d;
    }
    void *zalloc(size_t n) {
        void *d = cl.dalloc(n);
        cl.zero(d, n);
        dev_bytes += n;
        return d;
    }
    u64_t f32_tensor(const std::string &n, size_t expect) {
        const Tensor &t = g.get(n);
        size_t cnt = 1;
        for (auto d : t.dims) cnt *= d;
        if (t.type != 0 || cnt != expect) {
            fprintf(stderr, "%s: type %u count %zu (want f32 %zu)\n", n.c_str(), t.type, cnt, expect);
            exit(1);
        }
        return (u64_t)upload(t.data, cnt * 4);
    }
    std::vector<float> sign5120, gu_sign;
    u64_t signed_f32(const std::string &n) {
        const Tensor &t = g.get(n);
        if (t.type != 0 || t.dims[0] != E_DIM) {
            fprintf(stderr, "%s: bad norm\n", n.c_str());
            exit(1);
        }
        std::vector<float> v(E_DIM);
        for (int i = 0; i < E_DIM; ++i) v[i] = ((const float *)t.data)[i] * sign5120[i];
        return (u64_t)upload(v.data(), E_DIM * 4);
    }
    // bf16 [48][5120] with the 5120-sign folded into the columns (kernel multiplies by x*w*sign)
    u64_t signed_bf16(const std::string &n) {
        const Tensor &t = g.get(n);
        if (t.type != 30 || t.dims[0] != E_DIM || t.dims[1] != N_HV) {
            fprintf(stderr, "%s: bad bf16\n", n.c_str());
            exit(1);
        }
        std::vector<uint16_t> v((size_t)E_DIM * N_HV);
        memcpy(v.data(), t.data, v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i)
            if (sign5120[i % E_DIM] < 0) v[i] ^= 0x8000;
        return (u64_t)upload(v.data(), v.size() * 2);
    }
    u64_t raw_tensor(const std::string &n, uint32_t type, size_t bytes) {
        const Tensor &t = g.get(n);
        if (t.type != type) {
            fprintf(stderr, "%s: type %u\n", n.c_str(), t.type);
            exit(1);
        }
        return (u64_t)upload(t.data, bytes);
    }

    // Concatenate PQ2_0 matrices (rows = outputs) and repack into the tiled + swizzled layout.
    // row_sign: optional +-1 per output row of the merged matrix, folded into the fp16 scales
    mat_t matrix(const std::vector<std::string> &names, const std::vector<float> *row_sign = nullptr) {
        int K = -1;
        std::vector<std::pair<const uint8_t *, int>> parts;
        int N = 0;
        for (auto &n : names) {
            const Tensor &t = g.get(n);
            if (t.type != 142) {
                fprintf(stderr, "%s: type %u, want PQ2_0\n", n.c_str(), t.type);
                exit(1);
            }
            if (K < 0) K = (int)t.dims[0];
            if ((int)t.dims[0] != K) {
                fprintf(stderr, "K mismatch %s\n", n.c_str());
                exit(1);
            }
            parts.push_back({t.data, (int)t.dims[1]});
            N += (int)t.dims[1];
        }
        if (N % 16 || K % 128) {
            fprintf(stderr, "bad shape %d %d\n", N, K);
            exit(1);
        }
        std::vector<const uint8_t *> rows(N);
        {
            int n = 0;
            for (auto &pp : parts)
                for (int r = 0; r < pp.second; ++r) rows[n++] = pp.first + (size_t)r * (K / 128) * 34;
        }
        const int nsteps = K / 128;
        const long total = (long)(N / 16) * nsteps;
        const long maxlen = (total + T - 1) / T;
        const size_t ntiles = (size_t)maxlen * T;
        std::vector<uint32_t> B(ntiles * 128, 0);
        std::vector<uint16_t> S(ntiles * 16, 0);
#pragma omp parallel for schedule(dynamic, 16)
        for (int t = 0; t < T; ++t) {
            const long j0 = total * t / T, j1 = total * (t + 1) / T;
            for (long j = j0; j < j1; ++j) {
                const size_t ph = (size_t)(j - j0) * T + t;
                const int cb = (int)(j / nsteps), s = (int)(j % nsteps);
                for (int l = 0; l < 16; ++l) {
                    const uint8_t *blk = rows[cb * 16 + l] + (size_t)s * 34;
                    uint16_t sc;
                    memcpy(&sc, blk, 2);
                    if (row_sign && (*row_sign)[cb * 16 + l] < 0) sc ^= 0x8000;
                    S[ph * 16 + l] = sc;
                    for (int r = 0; r < 8; ++r) {
                        const uint8_t *c = blk + 2 + r * 4;
                        B[(ph * 8 + r) * 16 + l] = (uint32_t)lut[c[0]] | ((uint32_t)lut[c[1]] << 8) |
                                                   ((uint32_t)lut[c[2]] << 16) | ((uint32_t)lut[c[3]] << 24);
                    }
                }
            }
        }
        mat_t m{};
        m.B = (u64_t)upload(B.data(), B.size() * 4);
        m.S = (u64_t)upload(S.data(), S.size() * 2);
        m.N = N;
        m.K = K;
        if (prefill_on && N <= 34816) {
            // TernOCL layout for gemm_mt: codes [K/16][N] (same words), scales [K/128][N]
            std::vector<uint32_t> Bt((size_t)K / 16 * N);
            std::vector<uint16_t> St((size_t)K / 128 * N);
#pragma omp parallel for schedule(dynamic, 16)
            for (int t = 0; t < T; ++t) {
                const long j0 = total * t / T, j1 = total * (t + 1) / T;
                for (long j = j0; j < j1; ++j) {
                    const size_t ph = (size_t)(j - j0) * T + t;
                    const int cb = (int)(j / nsteps), s2 = (int)(j % nsteps);
                    for (int l = 0; l < 16; ++l) {
                        const int n = cb * 16 + l;
                        St[(size_t)s2 * N + n] = S[ph * 16 + l];
                        for (int r = 0; r < 8; ++r) Bt[(size_t)(s2 * 8 + r) * N + n] = B[(ph * 8 + r) * 16 + l];
                    }
                }
            }
            tern[m.B] = {upload(Bt.data(), Bt.size() * 4), upload(St.data(), St.size() * 2)};
        }
        return m;
    }

    model_t M{};
    void *Md = nullptr;
    bool prefill_on = !getenv("MK_PREFILL") || atoi(getenv("MK_PREFILL"));
    std::map<u64_t, std::pair<void *, void *>> tern;  // decode B -> TernOCL (B, S)
    uint32_t *io = nullptr;
    cl_program prog{};
    cl_kernel kern{};
    int maxpos = 4096;

    void init(const char *path) {
        cl.init();
        if (getenv("MK_G")) G = atoi(getenv("MK_G"));
        if (getenv("MK_WG")) WGS = atoi(getenv("MK_WG"));
        if (getenv("MK_MAXPOS")) maxpos = atoi(getenv("MK_MAXPOS"));
        T = G * WGS / 16;
        for (int b = 0; b < 256; ++b) {
            int o = 0;
            for (int f = 0; f < 4; ++f) o |= (((b >> (2 * f)) + 3) & 3) << (2 * f);
            lut[b] = (uint8_t)o;
        }
        double t0 = now();
        g.load(path);
        fprintf(stderr, "[bonsai] %s: %zu tensors, device %s, G=%d WG=%d T=%d\n", path, g.t.size(),
                cl.dev_name().c_str(), G, WGS, T);
        if (g.str["general.architecture"] != "qwen35" || (int)g.num["qwen35.block_count"] != N_LAYERS ||
            (int)g.num["prism.hadamard.block_size"] != 1024) {
            fprintf(stderr, "unexpected model\n");
            exit(1);
        }
        // Hadamard signs
        {
            auto &w = g.i32arr["prism.hadamard.sign_widths"];
            auto &v = g.i32arr["prism.hadamard.sign_values"];
            size_t off = 0;
            for (int width : w) {
                std::vector<float> s(width);
                for (int i = 0; i < width; ++i) s[i] = (float)v[off + i];
                off += width;
                u64_t d = (u64_t)upload(s.data(), width * 4);
                if (width == 5120) M.sign5120 = d, sign5120 = s;
                if (width == 17408) {
                    gu_sign.assign(FF_DIM, 1.0f);
                    gu_sign.insert(gu_sign.end(), s.begin(), s.end());  // up rows carry the down-input signs
                    M.sign17408 = d;
                }
                else if (width == 6144) M.sign6144 = d;
                else if (width == 17408) M.sign17408 = d;
            }
            if (!M.sign5120 || !M.sign6144 || !M.sign17408) {
                fprintf(stderr, "missing sign widths\n");
                exit(1);
            }
        }
        const int interval = (int)g.num["qwen35.full_attention_interval"];
        int natt = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            layer_t &L = M.L[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.is_attn = (l % interval) == interval - 1;
            L.attn_norm = f32_tensor(p + "attn_norm.weight", E_DIM);
            L.post_norm = f32_tensor(p + "post_attention_norm.weight", E_DIM);
            L.attn_norm_s = signed_f32(p + "attn_norm.weight");
            L.post_norm_s = signed_f32(p + "post_attention_norm.weight");
            L.wgu = matrix({p + "ffn_gate.weight", p + "ffn_up.weight"}, &gu_sign);
            L.wd = matrix({p + "ffn_down.weight"});
            if (L.is_attn) {
                L.attn_idx = natt++;
                L.w1 = matrix({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
                L.wo = matrix({p + "attn_output.weight"});
                L.q_norm = f32_tensor(p + "attn_q_norm.weight", HEAD_D);
                L.k_norm = f32_tensor(p + "attn_k_norm.weight", HEAD_D);
                L.kcache = (u64_t)zalloc((size_t)maxpos * N_KV * HEAD_D * 2);
                L.vcache = (u64_t)zalloc((size_t)maxpos * N_KV * HEAD_D * 2);
            } else {
                L.w1 = matrix({p + "attn_qkv.weight", p + "attn_gate.weight"});
                L.wo = matrix({p + "ssm_out.weight"});
                L.alpha = signed_bf16(p + "ssm_alpha.weight");
                L.beta = signed_bf16(p + "ssm_beta.weight");
                if (prefill_on) {
                    wab.resize(N_LAYERS, nullptr);
                    std::vector<uint16_t> h((size_t)2 * N_HV * E_DIM);
                    for (int r = 0; r < 2 * N_HV; ++r) {
                        const uint16_t *src = (const uint16_t *)g.get(p + (r < N_HV ? "ssm_alpha.weight" : "ssm_beta.weight")).data;
                        for (int k = 0; k < E_DIM; ++k) {
                            uint32_t bits = (uint32_t)src[(size_t)(r % N_HV) * E_DIM + k] << 16;
                            float f;
                            memcpy(&f, &bits, 4);
                            h[(size_t)r * E_DIM + k] = f2h(sign5120[k] < 0 ? -f : f);
                        }
                    }
                    wab[l] = upload(h.data(), h.size() * 2);
                }
                L.conv_w = f32_tensor(p + "ssm_conv1d.weight", 4 * QKV_DIM);
                L.ssm_a = f32_tensor(p + "ssm_a", N_HV);
                L.dt_bias = f32_tensor(p + "ssm_dt.bias", N_HV);
                L.ssm_norm = f32_tensor(p + "ssm_norm.weight", D_S);
                L.state = (u64_t)zalloc((size_t)N_HV * D_S * D_S * 4);
                L.conv_state = (u64_t)zalloc((size_t)2 * 3 * QKV_DIM * 4);
            }
            if (l == 0 || l == 3) {
                const float *an = (const float *)g.get(p + "attn_norm.weight").data;
                double s = 0;
                for (int i = 0; i < E_DIM; ++i) s += an[i];
                fprintf(stderr, "[bonsai] layer %d attn_norm mean %.4f%s\n", l, s / E_DIM,
                        L.is_attn ? "" : "");
                if (!L.is_attn) {
                    const float *a = (const float *)g.get(p + "ssm_a").data;
                    fprintf(stderr, "[bonsai] layer %d ssm_a[0..2] %.4f %.4f %.4f\n", l, a[0], a[1], a[2]);
                }
            }
            if (l % 8 == 7) fprintf(stderr, "[bonsai] loaded %d layers, %.2f GB, %.1f s\n", l + 1, dev_bytes / 1e9, now() - t0);
        }
        M.head = matrix({"output.weight"});
        M.tok_embd = raw_tensor("token_embd.weight", 142, (size_t)VOCAB * PQ2_ROW_BYTES);
        M.out_norm = signed_f32("output_norm.weight");
        M.x = (u64_t)zalloc(E_DIM * 4);
        M.out1 = (u64_t)zalloc(16384 * 4);
        M.ab = (u64_t)zalloc(96 * 4);
        M.o_gdn = (u64_t)zalloc(VAL_DIM * 4);
        M.gu = (u64_t)zalloc(2 * FF_DIM * 4);
        M.logits = (u64_t)zalloc((size_t)VOCAB * 4);
        M.maxpos = maxpos;
        M.maxch = (maxpos + ATT_CH - 1) / ATT_CH;
        M.part = (u64_t)zalloc((size_t)N_Q * M.maxch * (2 + HEAD_D) * 4);
        M.amax = (u64_t)zalloc((size_t)G * 8);
        io = (uint32_t *)zalloc(8192 * 4 + 1202 * 64 * 8);
        M.io = (u64_t)io;
        Md = upload(&M, sizeof M);
        fprintf(stderr, "[bonsai] weights on device: %.2f GB, load %.1f s\n", dev_bytes / 1e9, now() - t0);

        const char *dir = getenv("MK_DIR") ? getenv("MK_DIR") : ".";
        const char *tern = getenv("TERNOCL") ? getenv("TERNOCL") : ".";
        std::string opts = std::string("-cl-std=CL3.0 -I") + tern + " -I" + tern + "/../common -I" + dir +
                           " -DWG=" + std::to_string(WGS);
        if (getenv("MK_OPTS")) opts += std::string(" ") + getenv("MK_OPTS");
        double tb = now();
        prog = cl.build(std::string(dir) + "/bonsai.cl", opts);
        kern = cl.kernel(prog, "bonsai_token");
        cl_bool yes = CL_TRUE;
        CLCHK(clSetKernelExecInfo(kern, CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL, sizeof yes, &yes));
        CLCHK(cl.setptr(kern, 0, Md));
        size_t pm = 0, spill = 0;
        clGetKernelWorkGroupInfo(kern, cl.dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, nullptr);
        clGetKernelWorkGroupInfo(kern, cl.dev, CL_KERNEL_SPILL_MEM_SIZE_INTEL, sizeof spill, &spill, nullptr);
        fprintf(stderr, "[bonsai] kernel built in %.1f s (private %zu B, spill %zu B)\n", now() - tb, pm, spill);
        // long contexts: a second token kernel with flash-decoding attention (its code would slow short contexts)
        if (getenv("MK_DEC_LONG_POS")) dec_long_pos = atoi(getenv("MK_DEC_LONG_POS"));
        if (dec_long_pos < maxpos) {
            kern_long = cl.kernel(cl.build(std::string(dir) + "/bonsai.cl", opts + " -DDEC_LONG"), "bonsai_token");
            CLCHK(clSetKernelExecInfo(kern_long, CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL, sizeof yes, &yes));
            CLCHK(cl.setptr(kern_long, 0, Md));
        }
        if (prefill_on) prefill_init(opts);
    }

    uint32_t bar_base = 0, tick_base = 0;
    cl_kernel kern_long{};
    int dec_long_pos = 3072;  // from this position the flash-decoding token kernel (MK_DEC_LONG_POS)
    void launch(int pos, int nlayers, int flags) {
        int nsync = 1 + 5 * nlayers + ((flags & 2) ? 0 : 1);
        if (pos / ATT_CH + 1 >= ATT_DIST_MIN)  // + P2b per attention layer
            for (int l = 0; l < nlayers; ++l) nsync += M.L[l].is_attn != 0;
        cl_kernel k = kern_long && pos >= dec_long_pos ? kern_long : kern;
        karg(k, 1, pos);
        karg(k, 2, bar_base);
        karg(k, 3, tick_base);
        karg(k, 4, nlayers);
        karg(k, 5, flags);
        size_t gs = (size_t)G * WGS, ls = WGS;
        CLCHK(clEnqueueNDRangeKernel(cl.q, k, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
        bar_base += (uint32_t)(G * nsync);
        if (!(flags & 2)) tick_base += G;
    }
    void set_token(uint32_t tok) { cl.h2d(io, &tok, 4); }
    void reset_state() {
        for (int l = 0; l < N_LAYERS; ++l)
            if (!M.L[l].is_attn) {
                cl.zero((void *)M.L[l].state, (size_t)N_HV * D_S * D_S * 4);
                cl.zero((void *)M.L[l].conv_state, (size_t)2 * 3 * QKV_DIM * 4);
            }
        CLCHK(clFinish(cl.q));
    }

    // ---------------------------------------------------------------- batched prefill
    static inline int PF_MAX = getenv("MK_PF_MAX") ? atoi(getenv("MK_PF_MAX")) : 2048;  // longest batched prompt
    // TernOCL gemm_mt tiles (mt_m, mt_n, wg_m, wg_n), best at M=60 on B70 per shape (K, N)
    struct MtCfg {
        int K, N, mt_m, mt_n, wg_m, wg_n;
        cl_kernel k;
    };
    std::vector<MtCfg> mt_cfgs = {{5120, 34816, 32, 16, 2, 2, nullptr}, {17408, 5120, 32, 16, 2, 2, nullptr},
                                  {5120, 16384, 32, 32, 2, 2, nullptr}, {6144, 5120, 32, 16, 2, 4, nullptr},
                                  {5120, 14336, 64, 16, 1, 16, nullptr}};
    // TernOCL int2 x int8 DPAS gemm_mt (activations quantized to int8 per 128-group); MK_PF_INT8=-1 disables,
    // 0 = upfront int8 A, 1 = quantize in the GEMM
    int pf_int8 = 0;
    struct I8Cfg {
        int K, N, mt_m, mt_n, wg_m, wg_n;
        cl_kernel k, kq;
    };
    std::vector<I8Cfg> i8_cfgs = {{5120, 34816, 32, 16, 2, 2, nullptr, nullptr}, {17408, 5120, 32, 16, 1, 8, nullptr, nullptr},
                                  {5120, 16384, 8, 128, 1, 8, nullptr, nullptr}, {6144, 5120, 32, 16, 1, 4, nullptr, nullptr},
                                  {5120, 14336, 8, 128, 4, 4, nullptr, nullptr}};
    // OV TernOCL int8 prefill tiles for M >= 64 (fully_connected_ternocl_int2.cpp int8_tile, Arc Pro B70 sweep)
    std::vector<I8Cfg> i8_cfgs_large = {{5120, 34816, 8, 128, 8, 2, nullptr, nullptr}, {17408, 5120, 8, 128, 8, 2, nullptr, nullptr},
                                        {5120, 16384, 8, 128, 16, 1, nullptr, nullptr}, {6144, 5120, 8, 128, 8, 2, nullptr, nullptr},
                                        {5120, 14336, 8, 128, 4, 2, nullptr, nullptr}};
    int pf_gcfg_l = 0, pf_wgcfg_l = 0;  // prefill_mk GEMM configs of the long-prompt (m > 512) kernel: the table above
    void *pSA{}, *pAq{};
    int pf_mk = 1;  // persistent prefill megakernel; MK_PF_MK=0: kernel train
    int pf_layers = N_LAYERS, pf_stop = -1;
    // prefill_mk GEMM tile cfg | map << 3 | stream-K << 5 per 6-bit field: GDN w1, wo, gate_up, down, attention w1 (M=60 sweep)
    int pf_wgcfg = 0;  // prefill_mk TernOCL work-group grid per GEMM (map 3), see MK_PF_TRAINCFG
    int pf_ksplit = 1 | 1 << 4;  // prefill_mk wo | down << 4: split-K slices, 1 = off, 15 = stream-K fix-up
    int pf_gcfg = (6 | 2 << 3) | (4 | 2 << 3) << 6 | (6 | 2 << 3) << 12 | (4 | 2 << 3) << 18 | (1 | 2 << 3) << 24;
    cl_kernel k_pm{}, k_pm_s{};
    int fattn_nt = getenv("MK_PF_FATTN_NT") ? atoi(getenv("MK_PF_FATTN_NT")) : 16;  // team: sub-groups, query tile 2x
    bool fattn_wg = !getenv("MK_PF_FATTN_SG");  // attention: work-group teams (default) or one sub-group per 8 queries
    void fattn(const layer_t &L, int m) {
        if (fattn_wg) run(k_fattn, (size_t)(m + 2 * fattn_nt - 1) / (2 * fattn_nt) * N_Q * fattn_nt * 16, fattn_nt * 16, pQ,
                          (void *)L.kcache, (void *)L.vcache, pO, m);
        else run(k_fattn, (size_t)((m + 7) / 8 * N_Q * 2 + 7) / 8 * 128, 128, pQ, (void *)L.kcache, (void *)L.vcache, pO, m);
    }
    bool pm_fattn_l = !getenv("MK_PF_OLDATTN"), pm_fattn_s = getenv("MK_PF_FATTN_SHORT") != nullptr;  // DPAS attention
    cl_program pm_prog{};
    int pm_wg = 512;  // prefill_mk work-group size: 512 at 256 GRF, 1024 at 128 GRF
    void *pm_ctr{}, *pPm{}, *pm_ts{}, *pm_sfcbuf{};
    int pm_dyn = 0, pm_sfc = 0, pm_sfc_m = -1;
    static constexpr size_t PM_CTR_BYTES = (64 + 1024) * 4;
    int pf_gnb = 1, pf_gmb = 4, pf_grf = 256, pf_minsg = 2048;
    cl_program pprog{}, pprog256{};
    cl_kernel k_gemm{}, k_reduce{}, k_embed{}, k_norm{}, k_gdn{}, k_gdn_out{}, k_qkv{}, k_attn{}, k_fattn{}, k_attn_out{}, k_swiglu{}, k_ab{}, k_gdn_prep{}, k_gdn_scan{};
    void *pX{}, *pA{}, *pOut1{}, *pGu{}, *pPart{}, *pAb{}, *pO{}, *pQ{}, *pToks{}, *pXS{}, *pQK{}, *pVv{}, *pDB{};
    std::vector<void *> wab;  // per layer: fp16 [96][5120] alpha|beta (signs folded), GDN layers only

    void prefill_init(const std::string &opts) {
        const char *dir = getenv("MK_DIR") ? getenv("MK_DIR") : ".";
        pprog = cl.build(std::string(dir) + "/prefill.cl", opts);
        if (getenv("MK_PF_GNB")) pf_gnb = atoi(getenv("MK_PF_GNB"));
        if (getenv("MK_PF_GMB")) pf_gmb = atoi(getenv("MK_PF_GMB"));
        if (getenv("MK_PF_GRF")) pf_grf = atoi(getenv("MK_PF_GRF"));
        if (getenv("MK_PF_MINSG")) pf_minsg = atoi(getenv("MK_PF_MINSG"));
        pprog256 = cl.build(std::string(dir) + "/prefill.cl",
                            opts + (pf_grf == 256 ? " -cl-intel-256-GRF-per-thread" : "") + " -DPF_GEMM_ONLY -DGNB=" +
                                std::to_string(pf_gnb) + " -DGMB=" + std::to_string(pf_gmb));
        k_gemm = cl.kernel(pprog256, "pf_gemm");
        k_reduce = cl.kernel(pprog, "pf_reduce");
        k_embed = cl.kernel(pprog, "pf_embed");
        k_norm = cl.kernel(pprog, "pf_norm");
        k_gdn = cl.kernel(pprog, "pf_gdn");
        k_gdn_out = cl.kernel(pprog, "pf_gdn_out");
        k_qkv = cl.kernel(pprog, "pf_attn_qkv");
        k_attn = cl.kernel(pprog, "pf_attn");
        k_attn_out = cl.kernel(pprog, "pf_attn_out");
        if (!getenv("MK_PF_OLDATTN"))
            k_fattn = cl.kernel(cl.build(std::string(dir) + "/fattn.cl", opts + " -cl-intel-256-GRF-per-thread -DFATTN_NT=" +
                                                                 std::to_string(fattn_nt) +
                                                                 (getenv("MK_PF_FATTN_PROBE") ? std::string(" -DFATTN_PROBE=") + getenv("MK_PF_FATTN_PROBE") : "")),
                                fattn_wg ? "pf_fattn_wg" : "pf_fattn");
        k_swiglu = cl.kernel(pprog, "pf_swiglu");
        k_ab = cl.kernel(pprog, "pf_ab");
        k_gdn_prep = cl.kernel(pprog, "pf_gdn_prep");
        k_gdn_scan = cl.kernel(pprog, "pf_gdn_scan");
        cl_bool yes = CL_TRUE;
        CLCHK(clSetKernelExecInfo(k_embed, CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL, sizeof yes, &yes));
        const char *tern_dir = getenv("TERNOCL") ? getenv("TERNOCL") : ".";
        for (auto &c : mt_cfgs) {
            std::string o = "-cl-std=CL3.0 -DOUT_F32 -DMT_M=" + std::to_string(c.mt_m) + " -DMT_N=" +
                            std::to_string(c.mt_n) + " -DWG_M=" + std::to_string(c.wg_m) + " -DWG_N=" +
                            std::to_string(c.wg_n) + " -cl-intel-256-GRF-per-thread -I" + tern_dir + " -I" +
                            tern_dir + "/../common";
            c.k = cl.kernel(cl.build(std::string(tern_dir) + "/int2_fp16_upcvt.cl", o), "int2_fp16_upcvt_gemm_mt");
        }
        if (getenv("MK_PF_INT8")) pf_int8 = atoi(getenv("MK_PF_INT8"));
        if (pf_int8 >= 0) {
            const std::string i8dir = std::string(tern_dir) + "/../int2_via_int2_x_int8_dpas";
            for (auto *tab : {&i8_cfgs, &i8_cfgs_large})
            for (auto &c : *tab) {
                if (getenv("MK_I8_TILE")) sscanf(getenv("MK_I8_TILE"), "%d,%d,%d,%d", &c.mt_m, &c.mt_n, &c.wg_m, &c.wg_n);
                std::string o = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DOUT_F32 -DQMODE=" +
                                std::to_string(pf_int8) + (pf_int8 == 0 ? " -DWRITE_Q" : "") + " -DMT_M=" +
                                std::to_string(c.mt_m) + " -DMT_N=" + std::to_string(c.mt_n) + " -DWG_M=" +
                                std::to_string(c.wg_m) + " -DWG_N=" + std::to_string(c.wg_n) +
                                // residual GEMMs (N = 5120) add into the fp32 stream in their epilogue (local epilogue.clh)
                                (c.N == E_DIM && !getenv("MK_PF_REDUCE") ? " -DPOSTOP=5 -I" + std::string(dir) + "/tern_epi" : "") +
                                " -cl-intel-256-GRF-per-thread -I" + i8dir + " -I" + tern_dir + "/../common";
                cl_program pr = cl.build(i8dir + "/int2_int8_dpas.cl", o);
                c.k = cl.kernel(pr, "int2_int8_gemm_mt");
                c.kq = cl.kernel(pr, "quant_a");
            }
            pSA = zalloc((size_t)(FF_DIM / 128) * PF_MAX * 2);
            pAq = zalloc((size_t)PF_MAX * FF_DIM);
        }
        const size_t R = PF_MAX;
        pX = zalloc(R * E_DIM * 4);
        pA = zalloc(R * FF_DIM * 2);
        pOut1 = zalloc(R * 16384 * 4);
        pGu = zalloc(R * 2 * FF_DIM * 4);
        pPart = zalloc((size_t)512 * 16 * E_DIM * 4);  // >= R rows of reduce partials, 16 split-K slices at 512 rows
        pAb = zalloc(R * 96 * 4);
        pO = zalloc(R * VAL_DIM * 4);
        pQ = zalloc(R * N_Q * HEAD_D * 6);  // fp32 Q rows, then their fp16 copy
        pToks = zalloc(R * 4);
        pXS = zalloc(R * E_DIM * 2);
        pQK = zalloc(R * 2 * KEY_DIM * 4);
        pVv = zalloc(R * VAL_DIM * 4);
        pDB = zalloc(R * 96 * 4);
        if (getenv("MK_PF_MK")) pf_mk = atoi(getenv("MK_PF_MK"));
        if (getenv("MK_PF_KSPLIT")) pf_ksplit = (int)strtol(getenv("MK_PF_KSPLIT"), nullptr, 16);
        if (getenv("MK_PF_TRAINCFG") && atoi(getenv("MK_PF_TRAINCFG"))) {
            // exactly the kernel train's int2_int8_gemm_mt configs (tile, work-group grid) for every GEMM
            const int KN[5][2] = {{E_DIM, 16384}, {VAL_DIM, E_DIM}, {E_DIM, 2 * FF_DIM}, {FF_DIM, E_DIM}, {E_DIM, 14336}};
            const int shapes[8][2] = {{32, 16}, {8, 128}, {32, 32}, {16, 32}, {8, 64}, {16, 16}, {16, 64}, {32, 64}};
            pf_gcfg = pf_wgcfg = 0;
            for (int i = 0; i < 5; ++i) {
                const I8Cfg *c = nullptr;
                for (auto &x : i8_cfgs)
                    if (x.K == KN[i][0] && x.N == KN[i][1]) c = &x;
                int cfg = -1;
                for (int j = 0; j < 8; ++j)
                    if (shapes[j][0] == c->mt_m && shapes[j][1] == c->mt_n) cfg = j;
                if (cfg < 0) {
                    fprintf(stderr, "no pm tile for %dx%d\n", c->mt_m, c->mt_n);
                    exit(1);
                }
                pf_gcfg |= (cfg | 3 << 3) << (6 * i);
                pf_wgcfg |= (__builtin_ctz(c->wg_m) | __builtin_ctz(c->wg_n) << 3) << (5 * i);
                fprintf(stderr, "[bonsai] prefill_mk GEMM %dx%d: tile %dx%d, grid %dx%d sub-groups (train config)\n", KN[i][0],
                        KN[i][1], c->mt_m, c->mt_n, c->wg_m, c->wg_n);
            }
        }
        if (getenv("MK_PF_WGCFG")) pf_wgcfg = (int)strtol(getenv("MK_PF_WGCFG"), nullptr, 16);
        if (getenv("MK_PF_GCFG")) pf_gcfg = (int)strtol(getenv("MK_PF_GCFG"), nullptr, 16);
        if (pf_mk) {
            if (!pSA) {
                pSA = zalloc((size_t)(FF_DIM / 128) * PF_MAX * 2);
                pAq = zalloc((size_t)PF_MAX * FF_DIM);
            }
            const char *dir = getenv("MK_DIR") ? getenv("MK_DIR") : ".";
            if (getenv("MK_PF_WG")) pm_wg = atoi(getenv("MK_PF_WG"));
            std::string o = std::string("-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt ") +
                            (pm_wg == 512 ? "-cl-intel-256-GRF-per-thread " : "") + "-DWG=" + std::to_string(pm_wg) +
                            " -I" +
                            tern_dir + " -I" + tern_dir + "/../common -I" + dir +
                            (getenv("MK_PF_TS") || getenv("MK_PF_TSBUILD") ? " -DTS" : "");
            const bool ts_short = o.find(" -DTS") != std::string::npos;
            {
                int cfgs = 0, sk = 0;
                for (int i = 0; i < 5; ++i) cfgs |= 1 << ((pf_gcfg >> (6 * i)) & 7), sk |= (pf_gcfg >> (6 * i + 5)) & 1;
                o += " -DPM_CFGS=" + std::to_string(cfgs) + " -DPM_SK=" + std::to_string(sk);
                if (pf_ksplit != 0x11) o += " -DPM_KSPLIT";
                if (getenv("MK_PF_NOROWS")) o += " -DPM_NOROWS";
                if (getenv("MK_PF_OLDROWS")) o += " -DPM_OLDROWS";
                if (getenv("MK_PF_SCANOLD")) o += " -DPM_SCAN_OLD";
                if (getenv("MK_PF_SCAN8X2")) o += " -DPM_SCAN_8X2";
                // row phases as subroutines keep the GEMM loops' codegen clean, but inlined is faster with the block rows
                if (getenv("MK_PF_ROWNOINLINE")) o += " -DPM_ROW_NOINLINE";
            }
            double tb = now();
            {  // long-prompt kernel: OV's M >= 64 tiles (8 x 128 sub-group tiles, TernOCL work-group grids)
                const int KN[5][2] = {{E_DIM, 16384}, {VAL_DIM, E_DIM}, {E_DIM, 2 * FF_DIM}, {FF_DIM, E_DIM}, {E_DIM, 14336}};
                for (int i = 0; i < 5; ++i)
                    for (auto &x : i8_cfgs_large)
                        if (x.K == KN[i][0] && x.N == KN[i][1]) {
                            pf_gcfg_l |= (1 | 3 << 3) << (6 * i);
                            pf_wgcfg_l |= (__builtin_ctz(x.wg_m) | __builtin_ctz(x.wg_n) << 3) << (5 * i);
                        }
                if (getenv("MK_PF_GCFG_L")) pf_gcfg_l = (int)strtol(getenv("MK_PF_GCFG_L"), nullptr, 16);
                if (getenv("MK_PF_WGCFG_L")) pf_wgcfg_l = (int)strtol(getenv("MK_PF_WGCFG_L"), nullptr, 16);
            }
            std::string os = o;
            {
                int cfgs = 0;
                for (int i = 0; i < 5; ++i) cfgs |= 1 << ((pf_gcfg_l >> (6 * i)) & 7);
                const size_t at = o.find(" -DPM_CFGS=");
                o = o.substr(0, at) + " -DPM_CFGS=" + std::to_string(cfgs) + o.substr(o.find(' ', at + 1));
            }
            if (pm_fattn_l) o += " -DPM_FATTN";
            // long prompts: GEMM virtual work-groups from a device queue (ctr[64 + sync index]) instead of round
            // robin, like hardware dispatch (8192 tok: 3611 -> 3408 ms, gate_up work-group spread 124 -> 3 ms)
            pm_dyn = getenv("MK_PF_DYN") ? atoi(getenv("MK_PF_DYN")) : 1;
            if (pm_dyn) o += " -DPM_DYN";
            // with the queue: hand out the virtual work-groups along a generalized Hilbert curve over the C blocks, so
            // the tiles in flight form a compact 2D patch that reuses A and B in L2 (8K: 3414 -> 3234 ms)
            pm_sfc = pm_dyn ? (getenv("MK_PF_SFC") ? atoi(getenv("MK_PF_SFC")) : 1) : 0;
            if (pm_sfc) o += " -DPM_SFC";
            // long prompts: row phases as subroutines keep the GEMM loops' codegen clean (2048 tok: GEMMs 549 -> 495 ms)
            if (!getenv("MK_PF_ROWINLINE_L") && o.find("PM_ROW_NOINLINE") == std::string::npos) o += " -DPM_ROW_NOINLINE";
            // the grid-barrier timestamp stores also speed up the long-prompt kernel (2048 tok: 817 -> 799 ms)
            if (!ts_short && !getenv("MK_PF_NOTS_L")) o += " -DTS";
            pm_prog = cl.build(std::string(dir) + "/prefill_mk.cl", o);
            k_pm = cl.kernel(pm_prog, "prefill_mk");
            cl_bool yes = CL_TRUE;
            CLCHK(clSetKernelExecInfo(k_pm, CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL, sizeof yes, &yes));
            // prompts <= 512: SLM two-pass attention variant (the online-softmax code slows the GEMMs ~2.5 ms)
            if (!getenv("MK_PF_ONLINE_ONLY")) {
                if (pm_fattn_s) os += " -DPM_FATTN";
                if (getenv("MK_PF_FATTN_NOINLINE")) os += " -DPM_FATTN_NOINLINE";
                if (getenv("MK_PF_FATTN_SG_SHORT")) os += " -DPM_FATTN -DPM_FATTN_SG";
                if (getenv("MK_PF_ATTN_HEAD")) os += " -DPM_ATTN_HEAD";  // (row, head) attention tasks + output phase
                k_pm_s = cl.kernel(cl.build(std::string(dir) + "/prefill_mk.cl", os + (pm_fattn_s ? "" : " -DPM_ATTN_SLM")), "prefill_mk");
                CLCHK(clSetKernelExecInfo(k_pm_s, CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL, sizeof yes, &yes));
            }
            pm_t P{};
            P.X = (u64_t)pX, P.Aq = (u64_t)pAq, P.SA = (u64_t)pSA, P.XS = (u64_t)pXS, P.out1 = (u64_t)pOut1;
            P.ab = (u64_t)pAb, P.QK = (u64_t)pQK, P.Vv = (u64_t)pVv, P.DB = (u64_t)pDB, P.O = (u64_t)pO;
            P.Q = (u64_t)pQ, P.gu = (u64_t)pGu, P.toks = (u64_t)pToks;
            P.part = (u64_t)pPart;
            pm_ctr = zalloc(PM_CTR_BYTES);
            P.ctr = (u64_t)pm_ctr;
            pm_ts = zalloc((size_t)1001 * 64 * 8), P.ts = (u64_t)pm_ts;
            pm_sfcbuf = zalloc((size_t)5 * PM_SFC_STRIDE * 4), P.sfc = (u64_t)pm_sfcbuf;
            for (int l = 0; l < N_LAYERS; ++l) {
                const layer_t &L = M.L[l];
                pm_layer_t &Q = P.L[l];
                auto tc = [&](const mat_t &w, u64_t &b, u64_t &sc) {
                    auto &t = tern.at(w.B);
                    b = (u64_t)t.first, sc = (u64_t)t.second;
                };
                tc(L.w1, Q.b1, Q.s1), tc(L.wo, Q.bo, Q.so), tc(L.wgu, Q.bgu, Q.sgu), tc(L.wd, Q.bd, Q.sd);
                Q.wab = L.is_attn ? 0 : (u64_t)wab[l];
            }
            pPm = upload(&P, sizeof P);
            {
                size_t pm = 0, sp = 0;
                clGetKernelWorkGroupInfo(k_pm, cl.dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, nullptr);
                clGetKernelWorkGroupInfo(k_pm, cl.dev, CL_KERNEL_SPILL_MEM_SIZE_INTEL, sizeof sp, &sp, nullptr);
                fprintf(stderr, "[bonsai] prefill megakernel: private %zu B, spill %zu B\n", pm, sp);
            }
            fprintf(stderr, "[bonsai] prefill megakernel built in %.1f s\n", now() - tb);
        }
    }
    template <class... A>
    void run(cl_kernel k, size_t gs, size_t ls, A... a) {
        int i = 0;
        auto set = [&](auto v) {
            using V = decltype(v);
            if constexpr (std::is_pointer_v<V>) CLCHK(cl.setptr(k, i, (const void *)v));
            else karg(k, i, v);
            ++i;
        };
        (set(a), ...);
        CLCHK(clEnqueueNDRangeKernel(cl.q, k, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
    }
    void gemm(void *Ain, const mat_t &w, int m, void *out, int accumulate) {
        auto it = tern.find(w.B);
        if (it != tern.end() && pf_int8 >= 0) {
            const I8Cfg *c = nullptr;
            for (auto &x : m >= 64 && !getenv("MK_PF_SMALLTILES") ? i8_cfgs_large : i8_cfgs)
                if (x.K == w.K && x.N == w.N) c = &x;
            if (c) {
                size_t qls[2] = {16, 1}, qgs[2] = {(size_t)(w.K / 128) * 16, (size_t)m};
                CLCHK(cl.setptr(c->kq, 0, Ain));
                CLCHK(cl.setptr(c->kq, 1, pSA));
                CLCHK(cl.setptr(c->kq, 2, pAq));
                karg(c->kq, 3, m);
                karg(c->kq, 4, w.K);
                CLCHK(clEnqueueNDRangeKernel(cl.q, c->kq, 2, nullptr, qgs, qls, 0, nullptr, nullptr));
                const size_t tn = (size_t)c->mt_n * c->wg_n, tm = (size_t)c->mt_m * c->wg_m;
                size_t ls[2] = {(size_t)16 * c->wg_n * c->wg_m, 1};
                size_t gs[2] = {(w.N + tn - 1) / tn * ls[0], (m + tm - 1) / tm};
                const bool fused = c->N == E_DIM && !getenv("MK_PF_REDUCE");  // POSTOP 5 build: out += A W
                void *dst = accumulate && !fused ? pPart : out;
                const void *args[] = {Ain, pAq, pSA, it->second.first, it->second.second, dst, nullptr, nullptr};
                for (int i = 0; i < 8; ++i) CLCHK(cl.setptr(c->k, i, args[i]));
                karg(c->k, 8, m);
                karg(c->k, 9, w.N);
                karg(c->k, 10, w.K);
                CLCHK(clEnqueueNDRangeKernel(cl.q, c->k, 2, nullptr, gs, ls, 0, nullptr, nullptr));
                if (accumulate && !fused) run(k_reduce, ((size_t)m * w.N + 255) / 256 * 256, 256, pPart, 1, m * w.N, out, 1);
                return;
            }
        }
        if (it != tern.end() && !getenv("MK_PF_OWN")) {
            const MtCfg *c = nullptr;
            for (auto &x : mt_cfgs)
                if (x.K == w.K && x.N == w.N) c = &x;
            if (c) {
                const size_t tn = (size_t)c->mt_n * c->wg_n, tm = (size_t)c->mt_m * c->wg_m;
                size_t ls[2] = {(size_t)16 * c->wg_n * c->wg_m, 1};
                size_t gs[2] = {(w.N + tn - 1) / tn * ls[0], (m + tm - 1) / tm};
                void *dst = accumulate ? pPart : out;
                CLCHK(cl.setptr(c->k, 0, Ain));
                CLCHK(cl.setptr(c->k, 1, it->second.first));
                CLCHK(cl.setptr(c->k, 2, it->second.second));
                CLCHK(cl.setptr(c->k, 3, dst));
                CLCHK(cl.setptr(c->k, 4, nullptr));
                CLCHK(cl.setptr(c->k, 5, nullptr));
                karg(c->k, 6, m);
                karg(c->k, 7, w.N);
                karg(c->k, 8, w.K);
                CLCHK(clEnqueueNDRangeKernel(cl.q, c->k, 2, nullptr, gs, ls, 0, nullptr, nullptr));
                if (accumulate) run(k_reduce, ((size_t)m * w.N + 255) / 256 * 256, 256, pPart, 1, m * w.N, out, 1);
                return;
            }
        }
        const int NB = w.N / 16 / pf_gnb, nsteps = w.K / 128, RC = (m + 8 * pf_gmb - 1) / (8 * pf_gmb);
        int KS = 1;
        while (NB * RC * KS < pf_minsg && nsteps % (KS * 2) == 0) KS *= 2;
        run(k_gemm, (size_t)NB * RC * KS * 16, 128, Ain, m, (void *)w.B, (void *)w.S, w.N, w.K, T, KS, out, pPart,
            accumulate);
        if (KS > 1) run(k_reduce, ((size_t)m * w.N + 255) / 256 * 256, 256, pPart, KS, m * w.N, out, accumulate);
    }
    // generalized Hilbert curve (gilbert, J. Cerveny; as in libxsmm/sfc_ca_gemm sfc_utils.h): appends y << 16 | x
    static void gilbert(std::vector<uint32_t> &o, int x, int y, int ax, int ay, int bx, int by) {
        auto sg = [](int v) { return (v > 0) - (v < 0); };
        const int w = std::abs(ax + ay), h = std::abs(bx + by), dax = sg(ax), day = sg(ay), dbx = sg(bx), dby = sg(by);
        if (h == 1 || w == 1) {
            const int n = h == 1 ? w : h, dx = h == 1 ? dax : dbx, dy = h == 1 ? day : dby;
            for (int i = 0; i < n; ++i, x += dx, y += dy) o.push_back((uint32_t)y << 16 | (uint32_t)x);
            return;
        }
        int ax2 = ax >> 1, ay2 = ay >> 1, bx2 = bx >> 1, by2 = by >> 1;
        const int w2 = std::abs(ax2 + ay2), h2 = std::abs(bx2 + by2);
        if (2 * w > 3 * h) {
            if ((w2 & 1) && w > 2) ax2 += dax, ay2 += day;
            gilbert(o, x, y, ax2, ay2, bx, by);
            gilbert(o, x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by);
            return;
        }
        if ((h2 & 1) && h > 2) bx2 += dbx, by2 += dby;
        gilbert(o, x, y, bx2, by2, ax2, ay2);
        gilbert(o, x + bx2, y + by2, ax, ay, bx - bx2, by - by2);
        gilbert(o, x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2));
    }
    // PM_SFC tables of the long-prompt kernel: per GEMM, its virtual work-groups (ngx n-blocks x mby m-blocks) in curve order
    void upload_sfc(int m) {
        const int NS[5] = {16384, E_DIM, 2 * FF_DIM, E_DIM, N_Q * 512 + 2 * N_KV * HEAD_D};
        const int sfc_mask = getenv("MK_PF_SFC_MASK") ? (int)strtol(getenv("MK_PF_SFC_MASK"), nullptr, 16) : 0x1f;
        std::vector<uint32_t> all((size_t)5 * PM_SFC_STRIDE, 0);
        for (int i = 0; i < 5; ++i) {
            const int cfg = (pf_gcfg_l >> (6 * i)) & 7, w = pf_wgcfg_l >> (5 * i);
            const int tm = cfg == 0 || cfg == 2 || cfg == 7 ? 32 : cfg == 3 || cfg == 5 || cfg == 6 ? 16 : 8;
            const int tn = cfg == 1 ? 128 : cfg == 4 || cfg >= 6 ? 64 : cfg == 2 || cfg == 3 ? 32 : 16;
            const int wgm = 1 << (w & 7), wgn = 1 << (w >> 3 & 3);
            const int ngx = NS[i] / (tn * wgn), mby = (m + tm * wgm - 1) / (tm * wgm);
            std::vector<uint32_t> o;
            o.reserve((size_t)ngx * mby);
            if (!((sfc_mask >> i) & 1))  // this GEMM keeps the row-major (hardware dispatch) order
                for (int y = 0; y < mby; ++y)
                    for (int x = 0; x < ngx; ++x) o.push_back((uint32_t)y << 16 | (uint32_t)x);
            else if (ngx >= mby) gilbert(o, 0, 0, ngx, 0, 0, mby);
            else gilbert(o, 0, 0, 0, mby, ngx, 0);
            if ((long)o.size() != (long)ngx * mby || o.size() > PM_SFC_STRIDE) {
                fprintf(stderr, "[bonsai] PM_SFC table %d: %zu entries for %dx%d\n", i, o.size(), ngx, mby);
                exit(1);
            }
            std::copy(o.begin(), o.end(), all.begin() + (size_t)i * PM_SFC_STRIDE);
        }
        cl.h2d(pm_sfcbuf, all.data(), all.size() * 4);
        pm_sfc_m = m;
    }
    // prompt tokens 0..m-1 at positions 0..m-1 (fresh context)
    void prefill(const uint32_t *toks, int m) {
        if (k_pm) {
            cl_kernel k = m <= 512 && k_pm_s ? k_pm_s : k_pm;
            cl.h2d(pToks, toks, m * 4);
            if (k == k_pm && pm_sfc && m != pm_sfc_m) upload_sfc(m);
            cl.zero(pm_ctr, k == k_pm && pm_dyn ? PM_CTR_BYTES : 4);
            CLCHK(cl.setptr(k, 0, Md));
            CLCHK(cl.setptr(k, 1, pPm));
            karg(k, 2, m);
            karg(k, 3, pf_layers);
            karg(k, 4, pf_stop);
            karg(k, 5, k == k_pm_s ? pf_gcfg : pf_gcfg_l);
            karg(k, 6, pf_ksplit);
            karg(k, 7, k == k_pm_s ? pf_wgcfg : pf_wgcfg_l);
            size_t gs = (size_t)32 * pm_wg, ls = pm_wg;
            CLCHK(clEnqueueNDRangeKernel(cl.q, k, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
            return;
        }
        cl.h2d(pToks, toks, m * 4);
        run(k_embed, (size_t)m * WGS, WGS, Md, pToks, pX);
        for (int l = 0; l < pf_layers; ++l) {
            const layer_t &L = M.L[l];
            const bool gdn = !L.is_attn;
            run(k_norm, (size_t)m * WGS, WGS, pX, (void *)L.attn_norm_s, pA, gdn ? pXS : nullptr);
            if (gdn) run(k_ab, (size_t)6 * ((m + 7) / 8) * 256, 256, pXS, wab[l], m, pAb);
            gemm(pA, L.w1, m, pOut1, 0);
            if (gdn) {
                if (getenv("MK_PF_GDN_OLD"))
                    run(k_gdn, (size_t)2 * N_HV * 256, 256, m, pOut1, pAb, (void *)L.conv_w, (void *)L.conv_state,
                        m & 1, (void *)L.dt_bias, (void *)L.ssm_a, (void *)L.state, pO);
                else {
                    run(k_gdn_prep, (size_t)m * WGS, WGS, m, pOut1, (void *)L.conv_w, (void *)L.conv_state, m & 1, pAb,
                        (void *)L.dt_bias, (void *)L.ssm_a, pQK, pVv, pDB);
                    run(k_gdn_scan, (size_t)N_HV * 128 / 4 * 16, 256, m, pQK, pVv, pDB, (void *)L.state, pO);
                }
                run(k_gdn_out, (size_t)m * WGS, WGS, pO, pOut1, (void *)L.ssm_norm, (void *)M.sign6144, pA);
            } else {
                run(k_qkv, (size_t)m * 512, 512, pOut1, (void *)L.q_norm, (void *)L.k_norm, (void *)L.kcache,
                    (void *)L.vcache, pQ);
                if (k_fattn) {
                    fattn(L, m);
                    run(k_attn_out, (size_t)m * WGS, WGS, pO, pOut1, (void *)M.sign6144, pA);
                } else
                    run(k_attn, (size_t)m * WGS, WGS, pQ, (void *)L.kcache, (void *)L.vcache, pOut1, (void *)M.sign6144, pA);
            }
            gemm(pA, L.wo, m, pX, 1);
            run(k_norm, (size_t)m * WGS, WGS, pX, (void *)L.post_norm_s, pA, (void *)nullptr);
            gemm(pA, L.wgu, m, pGu, 0);
            run(k_swiglu, (size_t)m * WGS, WGS, pGu, pA);
            gemm(pA, L.wd, m, pX, 1);
        }
    }
};

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf prompt_ids.txt [n_gen]\n", argv[0]);
        return 1;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<uint32_t> prompt;
    {
        FILE *f = fopen(argv[2], "r");
        if (!f) {
            perror(argv[2]);
            return 1;
        }
        unsigned v;
        while (fscanf(f, "%u", &v) == 1) prompt.push_back(v);
        fclose(f);
    }
    const int ngen = argc > 3 ? atoi(argv[3]) : 64;
    const int nlayers = getenv("MK_LAYERS") ? atoi(getenv("MK_LAYERS")) : N_LAYERS;
    Engine e;
    e.init(argv[1]);
    if ((int)prompt.size() + ngen > e.maxpos) {
        fprintf(stderr, "context too long: %zu + %d > MK_MAXPOS %d\n", prompt.size(), ngen, e.maxpos);
        return 1;
    }
    if (getenv("MK_PF_CHECK") && e.k_pm) {  // megakernel vs kernel train, X after the first n layers
        const int m = (int)prompt.size();
        std::vector<float> a((size_t)m * E_DIM), b(a.size());
        auto reset = [&] {
            for (int l = 0; l < N_LAYERS; ++l)
                if (!e.M.L[l].is_attn) {
                    e.cl.zero((void *)e.M.L[l].state, (size_t)N_HV * D_S * D_S * 4);
                    e.cl.zero((void *)e.M.L[l].conv_state, (size_t)2 * 3 * QKV_DIM * 4);
                }
        };
        {  // first GEMM: Aq, SA, out1
            const layer_t &L = e.M.L[0];
            reset();
            e.cl.h2d(e.pToks, prompt.data(), m * 4);
            e.run(e.k_embed, (size_t)m * e.WGS, e.WGS, e.Md, e.pToks, e.pX);
            e.run(e.k_norm, (size_t)m * e.WGS, e.WGS, e.pX, (void *)L.attn_norm_s, e.pA, e.pXS);
            e.gemm(e.pA, L.w1, m, e.pOut1, 0);
            std::vector<signed char> qa((size_t)m * E_DIM), qb(qa.size());
            std::vector<uint16_t> sa((size_t)40 * 64), sb(sa.size());
            std::vector<float> oa((size_t)m * 16384), ob(oa.size());
            e.cl.d2h(qa.data(), e.pAq, qa.size());
            e.cl.d2h(sa.data(), e.pSA, sa.size() * 2);
            e.cl.d2h(oa.data(), e.pOut1, oa.size() * 4);
            e.pf_layers = 1, e.pf_stop = 3;
            e.prefill(prompt.data(), m);
            e.pf_stop = -1;
            e.cl.d2h(qb.data(), e.pAq, qb.size());
            e.cl.d2h(sb.data(), e.pSA, sb.size() * 2);
            e.cl.d2h(ob.data(), e.pOut1, ob.size() * 4);
            int nq = 0, ns = 0, fq = -1, fs = -1;
            for (size_t i = 0; i < qa.size(); ++i) if (qa[i] != qb[i]) { if (fq < 0) fq = (int)i; ++nq; }
            for (int g = 0; g < 40; ++g) for (int r = 0; r < m; ++r) if (sa[g * 64 + r] != sb[g * 64 + r]) { if (fs < 0) fs = g * 64 + r; ++ns; }
            double d0 = 0; size_t w = 0;
            for (size_t i = 0; i < oa.size(); ++i) if (!(fabs(oa[i] - ob[i]) <= d0)) d0 = fabs(oa[i] - ob[i]), w = i;
            {
                const int N = L.w1.N, K = L.w1.K;
                auto &tc = e.tern.at(L.w1.B);
                std::vector<uint32_t> Bt((size_t)K / 16 * N);
                std::vector<uint16_t> St((size_t)K / 128 * N);
                e.cl.d2h(Bt.data(), tc.first, Bt.size() * 4);
                e.cl.d2h(St.data(), tc.second, St.size() * 2);
                auto h2f = [](uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; };
                auto ref = [&](int r, int n) {
                    double acc = 0;
                    for (int g = 0; g < K / 128; ++g) {
                        int is = 0;
                        for (int k = g * 128; k < g * 128 + 128; ++k) {
                            int code = (Bt[(size_t)(k / 16) * N + n] >> (2 * (k % 16))) & 3;
                            if (code >= 2) code -= 4;
                            is += qa[(size_t)r * K + k] * code;
                        }
                        acc += is * (h2f(St[(size_t)g * N + n]) / h2f(sa[g * 64 + r]));
                    }
                    return acc;
                };
                long bad = 0;
                std::vector<long> badc(N / 16, 0), badr(m, 0);
                for (int r = 0; r < m; ++r)
                    for (int n = 0; n < N; ++n)
                        if (fabs(oa[(size_t)r * N + n] - ob[(size_t)r * N + n]) > 1e-2) ++bad, ++badc[n / 16], ++badr[r];
                fprintf(stderr, "[check] w1 N=%d K=%d: bad %ld of %zu\n[check] bad per row:", N, K, bad, oa.size());
                for (int r = 0; r < m; ++r) fprintf(stderr, " %ld", badr[r]);
                fprintf(stderr, "\n[check] first bad col blocks:");
                int shown = 0;
                for (int c = 0; c < N / 16 && shown < 40; ++c) if (badc[c]) fprintf(stderr, " %d:%ld", c, badc[c]), ++shown;
                fprintf(stderr, "\n");
                for (size_t w2 : {w, (size_t)0, (size_t)17, (size_t)5 * N + 333}) {
                    const int r = (int)(w2 / N), n = (int)(w2 % N);
                    fprintf(stderr, "[check] (%d,%d): train %g mk %g cpu %g\n", r, n, oa[w2], ob[w2], ref(r, n));
                }
            }
            fprintf(stderr, "[check] w1: Aq mismatches %d (first %d: %d vs %d), SA mismatches %d (first %d: %04x vs %04x), out1 max diff %.3g at %zu (%g vs %g)\n",
                    nq, fq, fq >= 0 ? qa[fq] : 0, fq >= 0 ? qb[fq] : 0, ns, fs, fs >= 0 ? sa[fs] : 0, fs >= 0 ? sb[fs] : 0, d0, w, oa[w], ob[w]);
        }
        for (int nl : {0, 1, 2, 3, 4, 8, 16, 64}) {
            e.pf_layers = nl;
            cl_kernel k = e.k_pm;
            reset();
            e.k_pm = nullptr;
            e.prefill(prompt.data(), m);
            e.cl.d2h(a.data(), e.pX, a.size() * 4);
            e.k_pm = k;
            reset();
            e.cl.zero(e.pX, a.size() * 4);
            e.prefill(prompt.data(), m);
            e.cl.d2h(b.data(), e.pX, b.size() * 4);
            double md = 0, mx = 0;
            int at = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = fabs(a[i] - b[i]);
                if (!(d <= md)) md = d, at = (int)i;
                mx = std::max(mx, (double)fabs(a[i]));
            }
            fprintf(stderr, "[check] layers %2d: max|diff| %.3g at row %d col %d (max|X| %.3g)\n", nl, md, at / E_DIM,
                    at % E_DIM, mx);
            if (nl == 1) {
                struct B { const char *n; void *p; size_t cnt; int ld; };
                for (B bb : {B{"ab", e.pAb, (size_t)m * 96, 96}, B{"out1", e.pOut1, (size_t)m * 16384, 16384},
                             B{"QK", e.pQK, (size_t)m * 2 * KEY_DIM, 2 * KEY_DIM}, B{"Vv", e.pVv, (size_t)m * VAL_DIM, VAL_DIM},
                             B{"DB", e.pDB, (size_t)m * 96, 96}, B{"O", e.pO, (size_t)m * VAL_DIM, VAL_DIM},
                             B{"gu", e.pGu, (size_t)m * 2 * FF_DIM, 2 * FF_DIM}}) {
                    std::vector<float> x(bb.cnt), y(bb.cnt);
                    cl_kernel k = e.k_pm;
                    e.pf_layers = 1;
                    reset();
                    e.k_pm = nullptr;
                    e.prefill(prompt.data(), m);
                    e.cl.d2h(x.data(), bb.p, bb.cnt * 4);
                    e.k_pm = k;
                    reset();
                    e.prefill(prompt.data(), m);
                    e.cl.d2h(y.data(), bb.p, bb.cnt * 4);
                    double d0 = 0, m0 = 0;
                    size_t w = 0;
                    for (size_t i = 0; i < bb.cnt; ++i) {
                        const double d = fabs(x[i] - y[i]);
                        if (!(d <= d0)) d0 = d, w = i;
                        m0 = std::max(m0, (double)fabs(x[i]));
                    }
                    fprintf(stderr, "[check]   %-5s max|diff| %.3g at row %zu col %zu (max %.3g) train %.4g mk %.4g\n", bb.n, d0,
                            w / bb.ld, w % bb.ld, m0, x[w], y[w]);
                }
            }
        }
        return 0;
    }
    if (getenv("MK_PF_GEMMBENCH") && e.k_pm) {  // per shape: train GEMM (quant + gemm_mt) vs the megakernel's pm_gemm
        const int m = (int)prompt.size();
        const char *dir = getenv("MK_DIR") ? getenv("MK_DIR") : ".";
        const char *td = getenv("TERNOCL") ? getenv("TERNOCL") : ".";
        const std::string inc = std::string(" -I") + td + " -I" + td + "/../common -I" + dir;
        auto mk = [&](int wg, int slm) {
            return e.cl.kernel(e.cl.build(std::string(dir) + "/pm_gemm_test.cl",
                                          "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DWG=" + std::to_string(wg) + inc +
                                              (slm ? " -DPM_SLM=" + std::to_string(slm) : "")),
                               "pm_gemm_k");
        };
        std::vector<int> slms = {0, 4096, 8192, 12800, 16384, 24576, 27300};
        std::vector<cl_kernel> ks;
        for (int v : slms) ks.push_back(mk(512, v));
        const layer_t &G0 = e.M.L[0], &A3 = e.M.L[3];
        for (const mat_t *w : {&G0.w1, &G0.wo, &G0.wgu, &G0.wd, &A3.w1}) {
            void *out = w->N == E_DIM ? e.pX : w->N == 2 * FF_DIM ? e.pGu : e.pOut1;
            const int acc = w->N == E_DIM;
            auto tm = [&](auto f) {
                double best = 1e30;
                for (int it = 0; it < 20; ++it) {
                    const double a = now();
                    f();
                    CLCHK(clFinish(e.cl.q));
                    best = std::min(best, now() - a);
                }
                return best * 1e6;
            };
            const double tt = tm([&] { e.gemm(e.pA, *w, m, out, acc); });
            auto &tc = e.tern.at(w->B);
            const int nt = (m + 31) / 32 * (w->N / 16);
            auto launch = [&](cl_kernel kg, size_t gs, size_t ls, int cfg, int map) {
                CLCHK(e.cl.setptr(kg, 0, e.pAq));
                CLCHK(e.cl.setptr(kg, 1, e.pSA));
                u64_t b = (u64_t)tc.first, sb = (u64_t)tc.second;
                CLCHK(clSetKernelArg(kg, 2, 8, &b));
                CLCHK(clSetKernelArg(kg, 3, 8, &sb));
                CLCHK(e.cl.setptr(kg, 4, out));
                karg(kg, 5, acc), karg(kg, 6, m), karg(kg, 7, w->N), karg(kg, 8, w->K), karg(kg, 9, cfg), karg(kg, 10, map);
                CLCHK(clEnqueueNDRangeKernel(e.cl.q, kg, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
            };
            fprintf(stderr, "[gemmbench] K=%5d N=%5d: train %6.1f us |", w->K, w->N, tt);
            const int best = w->N == 2 * FF_DIM ? (2 | 1 << 3) : w->N == 14336 ? (1 | 2 << 3) : (4 | 2 << 3);
            for (size_t i = 0; i < ks.size(); ++i) {
                const double t = tm([&] { launch(ks[i], 32 * 512, 512, best & 7, best >> 3); });
                fprintf(stderr, " slm %5d B: %6.1f", slms[i] * 4, t);
            }
            fprintf(stderr, "\n");
        }
        return 0;
    }
    if (getenv("MK_PF_ATTNBENCH") && e.k_fattn) {  // the DPAS attention alone on one layer's real Q / K / V
        const int m = (int)prompt.size();
        e.prefill(prompt.data(), m);
        CLCHK(clFinish(e.cl.q));
        int la = 0;
        for (int l = 0; l < N_LAYERS; ++l)
            if (e.M.L[l].is_attn) la = l;
        const layer_t &L = e.M.L[la];
        double best = 1e30;
        for (int it = 0; it < 20; ++it) {
            const double a = now();
            e.fattn(L, m);
            CLCHK(clFinish(e.cl.q));
            best = std::min(best, now() - a);
        }
        const double fl = 2.0 * 2 * N_Q * HEAD_D * ((double)m * (m + 1) / 2);
        fprintf(stderr, "[attnbench] %d tokens: %.3f ms per layer, x16 layers %.1f ms, %.1f TFLOP/s (causal)\n", m, best * 1e3,
                best * 16e3, fl / best / 1e12);
        return 0;
    }
    if (getenv("MK_PF_BENCH")) {  // warm prefill timing of the selected path
        const int m = (int)prompt.size();
        std::vector<double> v;
        for (int it = 0; it < 8; ++it) {
            const double a = now();
            e.prefill(prompt.data(), m);
            CLCHK(clFinish(e.cl.q));
            v.push_back((now() - a) * 1e3);
        }
        fprintf(stderr, "[pfbench] %s prefill %d tok: first %.2f ms, best %.2f ms, median %.2f ms\n",
                e.k_pm ? "megakernel" : "kernel-train", m, v[0], *std::min_element(v.begin() + 1, v.end()),
                (std::sort(v.begin() + 1, v.end()), v[4]));
        return 0;
    }
    if (getenv("MK_PF_TS") && e.k_pm) {  // per-phase breakdown of one (warm) megakernel prefill
        const int m = (int)prompt.size();
        double dt = 1e30;
        for (int it = 0; it < 4; ++it) {
            const double a = now();
            e.prefill(prompt.data(), m);
            CLCHK(clFinish(e.cl.q));
            dt = std::min(dt, now() - a);
        }
        std::vector<uint64_t> ts((size_t)1001 * 64);
        e.cl.d2h(ts.data(), e.pm_ts, ts.size() * 8);
        const int G = 32;
        uint64_t st = ~0ull;
        for (int w = 0; w < G; ++w) st = std::min(st, ts[1000 * 64 + w]);
        std::vector<std::string> names = {"embed"};
        for (int l = 0; l < N_LAYERS; ++l)
            for (const char *n : e.M.L[l].is_attn
                                     ? ((m <= 512 && e.k_pm_s ? e.pm_fattn_s || getenv("MK_PF_FATTN_SG_SHORT") || getenv("MK_PF_ATTN_HEAD") : e.pm_fattn_l)
                                            ? std::vector<const char *>{"norm", "w1", "qkv", "fattn", "aout", "wo", "post", "gu", "swiglu", "down"}
                                            : std::vector<const char *>{"norm", "w1", "qkv", "attn", "wo", "post", "gu", "swiglu", "down"})
                                     : std::vector<const char *>{"norm", "ab+w1", "gprep", "gscan", "gout", "wo", "post", "gu", "swiglu", "down"})
                names.push_back(std::string(e.M.L[l].is_attn ? "A " : "G ") + n);
        const int ns = (int)names.size();
        const double tot = (double)(ts[(ns - 1) * 64 + 32] - st), f = dt * 1e3 / tot;
        std::map<std::string, std::array<double, 4>> acc;
        uint64_t prev = st;
        for (int k = 0; k < ns; ++k) {
            uint64_t mx = 0, mn = ~0ull;
            for (int w = 0; w < G; ++w) mx = std::max(mx, ts[k * 64 + w]), mn = std::min(mn, ts[k * 64 + w]);
            const uint64_t rel = ts[k * 64 + 32];
            auto &a = acc[names[k]];
            a[0] += (mx - prev) * f, a[1] += (rel - mx) * f, a[2] += (mn - prev) * f, a[3] += 1;
            prev = rel;
        }
        fprintf(stderr, "[pfts] prefill %.2f ms (best of 4), %d grid syncs\n", dt * 1e3, ns);
        double sw = 0, sb = 0;
        for (auto &kv : acc) {
            fprintf(stderr, "[pfts] %-9s x%-3.0f total %6.2f ms (slowest WG), fastest WG %6.2f ms, sync %5.2f ms\n", kv.first.c_str(),
                    kv.second[3], kv.second[0], kv.second[2], kv.second[1]);
            sw += kv.second[0], sb += kv.second[1];
        }
        fprintf(stderr, "[pfts] sum work %.2f ms, sync %.2f ms\n", sw, sb);
        return 0;
    }
    size_t npf = 0;
    auto run_prompt = [&] {
        npf = 0;
        // prompt: batched prefill of up to PF_MAX leading tokens, the rest (incl. the last) via decode launches
        if (e.k_gemm && nlayers == N_LAYERS && prompt.size() <= (size_t)Engine::PF_MAX) {
            // whole prompt batched; the megakernel only runs final norm + lm_head + argmax on the last row
            npf = prompt.size();
            e.prefill(prompt.data(), (int)npf);
            CLCHK(e.cl.memcpy_(e.cl.q, CL_FALSE, (void *)e.M.x, (char *)e.pX + (npf - 1) * E_DIM * 4, E_DIM * 4, 0,
                               nullptr, nullptr));
            e.launch((int)npf - 1, 0, 4);
        } else if (e.k_gemm && nlayers == N_LAYERS) {
            npf = std::min<size_t>(prompt.size() - 1, Engine::PF_MAX);
            e.prefill(prompt.data(), (int)npf);
        }
        for (size_t i = npf; i < prompt.size(); ++i) {
            e.set_token(prompt[i]);
            e.launch((int)i, nlayers, i + 1 == prompt.size() ? 0 : 2);
        }
    };
    if (!getenv("MK_NO_WARMUP")) {  // like OV's warm-up generate(): first touch of the weights, then a clean state
        run_prompt();
        e.launch((int)prompt.size(), nlayers, 1);
        CLCHK(clFinish(e.cl.q));
        e.reset_state();
    }
    double t0 = now();
    run_prompt();
    CLCHK(clFinish(e.cl.q));
    double t1 = now();
    if (getenv("MK_DUMP_OG")) {
        std::vector<float> o(VAL_DIM + 96);
        e.cl.d2h(o.data(), (void *)e.M.o_gdn, VAL_DIM * 4);
        e.cl.d2h(o.data() + VAL_DIM, (void *)e.M.ab, 96 * 4);
        FILE *f = fopen(getenv("MK_DUMP_OG"), "wb");
        fwrite(o.data(), 4, o.size(), f);
        fclose(f);
    }
    if (getenv("MK_DUMP_X")) {
        std::vector<float> x(E_DIM);
        e.cl.d2h(x.data(), (void *)e.M.x, E_DIM * 4);
        FILE *f = fopen(getenv("MK_DUMP_X"), "wb");
        fwrite(x.data(), 4, E_DIM, f);
        fclose(f);
        std::vector<float> lg(VOCAB);
        e.cl.d2h(lg.data(), (void *)e.M.logits, VOCAB * 4);
        f = fopen((std::string(getenv("MK_DUMP_X")) + ".logits").c_str(), "wb");
        fwrite(lg.data(), 4, VOCAB, f);
        fclose(f);
    }
    // generation: each launch consumes the previous argmax on the device
    const int P = (int)prompt.size();
    for (int i = 1; i < ngen; ++i) e.launch(P - 1 + i, nlayers, 1);
    CLCHK(clFinish(e.cl.q));
    double t2 = now();
    if (getenv("MK_TS")) {
        // per-sync timestamps of the last token: [k][0..31] arrival, [k][32..63] release; [400] start
        std::vector<uint64_t> ts(1202 * 64);
        e.cl.d2h(ts.data(), e.io + 8192, ts.size() * 8);
        const int nl = nlayers, lastpos = P - 1 + ngen - 1;
        const bool adist = lastpos / ATT_CH + 1 >= ATT_DIST_MIN;
        std::vector<std::string> sname = {"P0 embed"};
        for (int l = 0; l < nl; ++l)
            for (int ph = 1; ph <= 5; ++ph) {
                sname.push_back(std::string(e.M.L[l].is_attn ? "att" : "gdn") + " P" + std::to_string(ph));
                if (ph == 2 && adist && e.M.L[l].is_attn) sname.push_back("att P2b");
            }
        sname.push_back("head");
        const int nsync = (int)sname.size();
        const int G = e.G;
        uint64_t st = ~0ull;
        for (int w = 0; w < G; ++w) st = std::min(st, ts[400 * 64 + w]);
        const double tot = (double)(ts[(nsync - 1) * 64 + 32] - st);
        // phase k work = max arrival(k) - release(k-1); wait = release(k) - max arrival(k); skew = max-min arrival
        std::map<std::string, std::vector<double>> acc;  // name -> work, wait, skew, count, pro, gemv
        uint64_t prev = st;
        for (int k = 0; k < nsync; ++k) {
            uint64_t mx = 0, mn = ~0ull;
            for (int w = 0; w < G; ++w) mx = std::max(mx, ts[k * 64 + w]), mn = std::min(mn, ts[k * 64 + w]);
            uint64_t rel = ts[k * 64 + 32];
            const std::string &name = sname[k];
            auto &a = acc[name];
            if (a.empty()) a.assign(6, 0.0);
            a[0] += (double)(mx - prev), a[1] += (double)(rel - mx), a[2] += (double)(mx - mn), a[3] += 1;
            {
                // prologue: mean over WGs of A - release(prev); gemv: max B - min A
                double pa = 0;
                uint64_t bmax = 0, amin = ~0ull;
                bool have = ts[(402 + k) * 64] != 0;
                for (int w = 0; w < G && have; ++w) {
                    uint64_t A = ts[(402 + k) * 64 + w], B = ts[(802 + k) * 64 + w];
                    pa += (double)(A - prev);
                    bmax = std::max(bmax, B), amin = std::min(amin, A);
                }
                if (have) a[4] += pa / G, a[5] += (double)(bmax - amin);
            }
            prev = rel;
        }
        const double ms = (t2 - t1) * 1e3 / std::max(1, ngen - 1);
        fprintf(stderr, "[ts] total %.0f cycles ~ %.2f ms/token (scaled)\n", tot, ms);
        for (auto &kv : acc) {
            const double f = 1.0 / kv.second[3] / tot * ms * 1e3;
            fprintf(stderr, "[ts] %-10s x%-3.0f work %8.2f us (prologue %6.2f, gemv %7.2f)  wait %5.2f  skew %6.2f us\n",
                    kv.first.c_str(), kv.second[3], kv.second[0] * f, kv.second[4] * f, kv.second[5] * f, kv.second[1] * f,
                    kv.second[2] * f);
        }
    }
    std::vector<uint32_t> out(P + ngen);
    e.cl.d2h(out.data(), e.io + 64, (P + ngen) * 4);
    for (int i = 0; i < ngen; ++i) printf("%u%c", out[P - 1 + i], i + 1 == ngen ? '\n' : ' ');
    fprintf(stderr, "[bonsai] prompt %d tok: %.1f ms (%.2f ms/tok) | decode %d tok: %.2f ms/tok = %.2f tok/s\n", P,
            (t1 - t0) * 1e3, (t1 - t0) * 1e3 / P, ngen - 1, (t2 - t1) * 1e3 / std::max(1, ngen - 1),
            (ngen - 1) / std::max(1e-9, t2 - t1));
    return 0;
}
