#include <chrono>
#include "cl_util.hpp"
int main() {
    Cl cl; cl.init();
    const char *dir = getenv("MK_DIR"), *tern = getenv("TERNOCL");
    std::string opts = std::string("-cl-std=CL3.0 -I") + tern + " -I" + tern + "/../common -I" + dir + " -DWG=1024 " + (getenv("MK_OPTS") ? getenv("MK_OPTS") : "");
    cl_program p = cl.build(std::string(dir) + "/pbench.cl", opts);
    cl_kernel k = cl.kernel(p, "pbench");
    std::vector<float> h(5120, 0.5f);
    void *x = cl.dalloc(5120 * 4), *w = cl.dalloc(5120 * 4), *o = cl.dalloc(4096);
    cl.h2d(x, h.data(), 5120 * 4); cl.h2d(w, h.data(), 5120 * 4);
    cl.setptr(k, 0, x); cl.setptr(k, 1, w); cl.setptr(k, 2, o);
    const char *names[] = {"prologue_norm", "stage+reduce", "fwht 5 blocks", "fwht 17 blocks", "barrier only"};
    for (int G : {1, 32}) for (int which = 0; which < 5; ++which) {
        int iters = 2000; karg(k, 3, iters); karg(k, 4, which);
        size_t gs = (size_t)G * 1024, ls = 1024;
        double best = 1e9;
        for (int t = 0; t < 3; ++t) {
            auto t0 = std::chrono::steady_clock::now();
            CLCHK(clEnqueueNDRangeKernel(cl.q, k, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
            CLCHK(clFinish(cl.q));
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("G=%2d %-16s %.3f us/iter\n", G, names[which], best / iters * 1e6);
    }
}
