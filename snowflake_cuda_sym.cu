#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <chrono>

#include <cuda_runtime.h>
#include <curand_kernel.h>

#ifndef PI
#define PI 3.14159265358979323846
#endif

// ===================== CLI =====================
struct CLI {
    int W = 2048;
    int H = 2048;
    int target = 80000;

    int arms = 6;
    int margin = 12;
    int maxSteps = 14000;

    // Arc-phased growth
    int arcs = 0;
    int arc_first_seeds = 0;
    int arc_seed_factor = 2;

    // Worker control for your 1..32 sweep:
    // total CUDA threads launched = workers
    int workers = 262144;   // default: 1024*256 equivalent
    int tpb = 256;          // threads per block (used to compute blocks)

    // Dendritic controls
    double freeStickRadius = 40.0;
    double sigmaDeg     = 5.0;
    double sideDeg      = 30.0;
    double sideStrength = 0.40;
    double baseStick    = 0.18;
    double stickprob    = 1.0;
    double edgeKillDeg  = 22.0;

    uint64_t seed = 123456ULL;
    std::string out = "snowflake.ppm";
};

static inline bool arg_eq(const char* a, const char* b){ return std::strcmp(a,b)==0; }
static inline int to_i(const char* s){ return std::atoi(s); }
static inline uint64_t to_u64(const char* s){ return (uint64_t)std::strtoull(s,nullptr,10); }
static inline double to_d(const char* s){ return std::atof(s); }

static CLI parse_cli(int argc, char** argv){
    CLI c;
    for(int i=1;i<argc;i++){
        auto need = [&](const char* name)->const char*{
            if(i+1>=argc){ std::fprintf(stderr,"Missing value after %s\n", name); std::exit(1); }
            return argv[++i];
        };

        if      (arg_eq(argv[i],"--width"))     c.W = to_i(need("--width"));
        else if (arg_eq(argv[i],"--height"))    c.H = to_i(need("--height"));
        else if (arg_eq(argv[i],"--target"))    c.target = to_i(need("--target"));
        else if (arg_eq(argv[i],"--arms"))      c.arms = std::max(2, to_i(need("--arms")));
        else if (arg_eq(argv[i],"--margin"))    c.margin = to_i(need("--margin"));
        else if (arg_eq(argv[i],"--maxsteps"))  c.maxSteps = to_i(need("--maxsteps"));
        else if (arg_eq(argv[i],"--seed"))      c.seed = to_u64(need("--seed"));
        else if (arg_eq(argv[i],"--out"))       c.out = need("--out");

        else if (arg_eq(argv[i],"--arcs"))      c.arcs = to_i(need("--arcs"));
        else if (arg_eq(argv[i],"--arc-seeds")) c.arc_first_seeds = to_i(need("--arc-seeds"));
        else if (arg_eq(argv[i],"--arc-factor"))c.arc_seed_factor = to_i(need("--arc-factor"));

        else if (arg_eq(argv[i],"--workers"))   c.workers = to_i(need("--workers"));
        else if (arg_eq(argv[i],"--tpb"))       c.tpb = to_i(need("--tpb"));

        else if (arg_eq(argv[i],"--freer"))     c.freeStickRadius = to_d(need("--freer"));
        else if (arg_eq(argv[i],"--sigma"))     c.sigmaDeg = to_d(need("--sigma"));
        else if (arg_eq(argv[i],"--sidedeg"))   c.sideDeg = to_d(need("--sidedeg"));
        else if (arg_eq(argv[i],"--sidestr"))   c.sideStrength = to_d(need("--sidestr"));
        else if (arg_eq(argv[i],"--basestick")) c.baseStick = to_d(need("--basestick"));
        else if (arg_eq(argv[i],"--stickprob")) c.stickprob = to_d(need("--stickprob"));
        else if (arg_eq(argv[i],"--edgekill"))  c.edgeKillDeg = to_d(need("--edgekill"));

        else if (arg_eq(argv[i],"--help")){
            std::printf(
                "Usage: ./snowflake_cuda_sym [options]\n"
                "Core:\n"
                "  --width N --height N --target N --arms K --margin M --maxsteps S\n"
                "  --seed U64 --out FILE\n"
                "Arc growth:\n"
                "  --arcs N --arc-seeds X --arc-factor F\n"
                "Workers sweep (for 1..32 experiments):\n"
                "  --workers N    total CUDA threads launched (use 1..32)\n"
                "  --tpb T        threads per block (default 256)\n"
                "Dendritic shape:\n"
                "  --freer R --sigma D --sidedeg D --sidestr A --basestick B --stickprob P --edgekill D\n"
            );
            std::exit(0);
        } else {
            std::fprintf(stderr,"Unknown arg: %s (use --help)\n", argv[i]);
            std::exit(1);
        }
    }

    c.W = std::max(64, c.W);
    c.H = std::max(64, c.H);
    c.target = std::max(1, c.target);
    c.margin = std::max(1, c.margin);
    c.maxSteps = std::max(100, c.maxSteps);

    c.arcs = std::max(0, c.arcs);
    c.arc_first_seeds = std::max(0, c.arc_first_seeds);
    c.arc_seed_factor = std::max(1, c.arc_seed_factor);

    c.workers = std::max(1, c.workers);
    c.tpb = std::max(1, c.tpb);

    c.freeStickRadius = std::max(0.0, c.freeStickRadius);
    c.sigmaDeg = std::max(0.2, c.sigmaDeg);
    c.sideStrength = std::clamp(c.sideStrength, 0.0, 2.0);
    c.baseStick = std::clamp(c.baseStick, 0.0, 2.0);
    c.stickprob = std::clamp(c.stickprob, 0.0, 1.0);
    c.edgeKillDeg = std::max(0.1, c.edgeKillDeg);

    return c;
}

static inline void cuda_check(cudaError_t e, const char* where){
    if(e != cudaSuccess){
        std::fprintf(stderr, "\nCUDA error at %s: %s\n", where, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ===================== Device helpers =====================
__device__ inline bool inside_xy(int x, int y, int W, int H){
    return x>=0 && x<W && y>=0 && y<H;
}

__device__ inline bool near_frozen8(int x, int y, const int* occ, int W, int H){
    const int DX[8] = { 1, 1, 0,-1,-1,-1, 0, 1 };
    const int DY[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    for(int k=0;k<8;k++){
        int nx=x+DX[k], ny=y+DY[k];
        if(inside_xy(nx,ny,W,H) && occ[ny*W+nx]!=0) return true;
    }
    return false;
}

__device__ inline void rot_n(int x, int y, int cx, int cy,
                            const double* c, const double* s, int n,
                            int& xr, int& yr)
{
    double dx = double(x - cx);
    double dy = double(y - cy);
    double xx = double(cx) + dx * c[n] - dy * s[n];
    double yy = double(cy) + dx * s[n] + dy * c[n];
    xr = (int)llround(xx);
    yr = (int)llround(yy);
}

__device__ inline void wrap_into_sector(int& x, int& y,
                                       int cx, int cy,
                                       int arms, double sector,
                                       const double* c, const double* s)
{
    double dx = double(x - cx);
    double dy = double(y - cy);

    double ang = atan2(dy, dx);
    if(ang < 0) ang += 2.0 * PI;

    int n = (int)floor(ang / sector);
    if(n == 0) return;

    int rr = (arms - n) % arms;
    int xr, yr;
    rot_n(x, y, cx, cy, c, s, rr, xr, yr);
    x = xr; y = yr;
}

__device__ inline void atomicMaxDoublePositive(double* addr, double val){
    auto* ull = (unsigned long long*)addr;
    unsigned long long old = *ull;
    while (__longlong_as_double(old) < val) {
        unsigned long long assumed = old;
        old = atomicCAS(ull, assumed, __double_as_longlong(val));
        if(old == assumed) break;
    }
}

__device__ inline double angle_in_sector(int x, int y, int cx, int cy, double sector){
    double dx = double(x - cx);
    double dy = double(y - cy);
    double ang = atan2(dy, dx);
    if(ang < 0) ang += 2.0 * PI;
    while(ang >= sector) ang -= sector;
    return ang;
}

__device__ inline double wrap_pi(double a){
    while(a >  PI) a -= 2.0*PI;
    while(a < -PI) a += 2.0*PI;
    return a;
}

__device__ inline int stamp_symmetric(int x0, int y0,
                                      int* occ, uint8_t* img,
                                      int W, int H,
                                      int cx, int cy,
                                      int arms,
                                      const double* c, const double* s,
                                      double* maxR)
{
    int added = 0;
    for(int n=0;n<arms;n++){
        int x,y;
        rot_n(x0,y0,cx,cy,c,s,n,x,y);
        if(!inside_xy(x,y,W,H)) continue;

        int id = y*W + x;
        if(atomicCAS(&occ[id], 0, 1) == 0){
            img[id] = 255;
            added++;
        }

        double dx = double(x - cx);
        double dy = double(y - cy);
        double r  = sqrt(dx*dx + dy*dy);
        atomicMaxDoublePositive(maxR, r);
    }
    return added;
}

// ===================== Arc seed buffer =====================
struct Seed {
    int x;
    int y;
    float r;
};

static constexpr float ARC_THICKNESS = 1.0f;

// ===================== Kernels =====================
__global__ void init_rng(curandStatePhilox4_32_10_t* st, uint64_t seed){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    curand_init(seed, i, 0, &st[i]);
}

// Mode controls spawn behavior
enum SpawnMode : int {
    MODE_PLAIN = 0,      // normal: spawn at (maxR + margin), random angle in sector
    MODE_ARC0  = 1,      // same as plain but collecting seeds for arc0
    MODE_BETWEEN_ARCS = 2// spawn between arc_k and arc_k1 around arc_k seeds
};

__global__ void walker_kernel(int* occ, uint8_t* img,
                              int W, int H, int cx, int cy,
                              int arms, double sector,
                              const double* ctab, const double* stab,

                              // dendritic params
                              double freeStickRadius,
                              double sigmaRad,
                              double sideRad,
                              double sideStrength,
                              double baseStick,
                              double stickprob,
                              double edgeKillRad,

                              // stepping
                              int margin, int maxSteps,
                              double* maxR,
                              curandStatePhilox4_32_10_t* rng,
                              int* frozen,

                              // arc / phase controls
                              int mode,
                              double arc_innerR,
                              double arc_outerR,
                              double arc_targetR,
                              const Seed* arcSeedsIn,
                              int arcSeedsInCount,

                              Seed* arcSeedsOut,
                              int arcSeedsOutCap,
                              int* arcSeedsOutCount)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    auto& R = rng[tid];

    // Base sector centerline
    const double center = 0.5 * sector;

    // ---------------- spawn ----------------
    double spawnR = 0.0;
    double spawnAng = 0.0;

    if(mode == MODE_BETWEEN_ARCS && arcSeedsInCount > 0){
        // radius between inner and (outer + margin)
        double u = curand_uniform_double(&R);
        double outer = arc_outerR + margin;
        spawnR = arc_innerR + (outer - arc_innerR) * u;

        // pick seed from arc_k
        int idx = (int)(curand(&R) % (unsigned int)arcSeedsInCount);
        Seed s = arcSeedsIn[idx];
        double theta = atan2(double(s.y - cy), double(s.x - cx));
        if(theta < 0) theta += 2.0 * PI;

        // spawn angle near that seed direction but then wrap into base sector
        double dtheta = (curand_uniform_double(&R) - 0.5) * (PI / 3.0); // ±30°
        spawnAng = theta + dtheta;

        // bring to [0, 2pi)
        while(spawnAng < 0) spawnAng += 2.0*PI;
        while(spawnAng >= 2.0*PI) spawnAng -= 2.0*PI;

        // map to base sector by taking modulo sector
        spawnAng = fmod(spawnAng, sector);
    } else {
        // plain / arc0: spawn at (maxR + margin) in base sector
        double baseR = *maxR + margin;
        if(baseR < 2.0) baseR = 2.0;
        spawnR = baseR;

        // spawn near centerline to make arms clearer
        double spread = fmin(edgeKillRad, 0.49 * sector);
        spawnAng = center + (curand_uniform_double(&R)*2.0 - 1.0) * spread;
        if(spawnAng < 0) spawnAng += sector;
        if(spawnAng >= sector) spawnAng -= sector;
    }

    int x = cx + (int)llround(spawnR * cos(spawnAng));
    int y = cy + (int)llround(spawnR * sin(spawnAng));

    double killR = spawnR + 4.0 * margin;
    if(mode == MODE_BETWEEN_ARCS){
        killR = fmin(killR, arc_outerR + 4.0 * margin);

    }

    const int dx8[8] = { 1, 1, 0,-1,-1,-1, 0, 1 };
    const int dy8[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };

    for(int step=0; step<maxSteps; step++){
        int d = curand(&R) & 7;
        x += dx8[d];
        y += dy8[d];

        if(!inside_xy(x,y,W,H)) return;

        // keep inside base sector
        wrap_into_sector(x, y, cx, cy, arms, sector, ctab, stab);

        double dx = double(x - cx);
        double dy = double(y - cy);
        double r  = sqrt(dx*dx + dy*dy);
        if(r > killR) return;

        if(mode == MODE_BETWEEN_ARCS){
            if(r < arc_innerR - margin) return; // don't wander too far inward
        }

        if(near_frozen8(x,y,occ,W,H)){
            // bootstrap
            if(r <= freeStickRadius){
                int id0 = y*W + x;
                if(occ[id0] == 0){
                    int newly = stamp_symmetric(x, y, occ, img, W, H, cx, cy, arms, ctab, stab, maxR);
                    if(newly > 0){
                        atomicAdd(frozen, newly);

                        // arc seed capture (base point only)
                        if(arcSeedsOut && arcSeedsOutCount && arcSeedsOutCap > 0){
                            if(fabs(r - arc_targetR) <= ARC_THICKNESS){
                                int pos = atomicAdd(arcSeedsOutCount, 1);
                                if(pos < arcSeedsOutCap){
                                    arcSeedsOut[pos] = Seed{x,y,(float)r};
                                }
                            }
                        }
                    }
                }
                return;
            }

            // anisotropic stick probability
            double ang = angle_in_sector(x, y, cx, cy, sector);
            double d0 = wrap_pi(ang - center);
            double d1 = wrap_pi(ang - (center + sideRad));
            double d2 = wrap_pi(ang - (center - sideRad));

            if(fabs(d0) > edgeKillRad) return;

            double invSig2 = 1.0 / (sigmaRad * sigmaRad);
            double p_main = exp(-(d0*d0) * invSig2);
            double p_side = exp(-(d1*d1) * invSig2) + exp(-(d2*d2) * invSig2);
            double p = baseStick * (p_main + sideStrength * p_side);
            if(p > 1.0) p = 1.0;
            p *= stickprob;

            double u = curand_uniform_double(&R);
            if(u > p) continue;

            // stick + stamp
            int id0 = y*W + x;
            if(occ[id0] == 0){
                int newly = stamp_symmetric(x, y, occ, img, W, H, cx, cy, arms, ctab, stab, maxR);
                if(newly > 0){
                    atomicAdd(frozen, newly);

                    // arc seed capture
                    if(arcSeedsOut && arcSeedsOutCount && arcSeedsOutCap > 0){
                        if(fabs(r - arc_targetR) <= ARC_THICKNESS){
                            int pos = atomicAdd(arcSeedsOutCount, 1);
                            if(pos < arcSeedsOutCap){
                                arcSeedsOut[pos] = Seed{x,y,(float)r};
                            }
                        }
                    }
                }
            }
            return;
        }
    }
}

// ===================== PPM =====================
static void save_ppm(const char* path, int W, int H, const std::vector<uint8_t>& img){
    FILE* f = std::fopen(path, "wb");
    if(!f){ std::perror("fopen"); std::exit(1); }
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    for(int i=0;i<W*H;i++){
        std::fputc(img[i], f);
        std::fputc(img[i], f);
        std::fputc(img[i], f);
    }
    std::fclose(f);
}

static inline int ceil_div(int a, int b){ return (a + b - 1) / b; }

int main(int argc, char** argv){
    CLI cfg = parse_cli(argc, argv);

    const int W = cfg.W, H = cfg.H;
    const int cx = W/2, cy = H/2;
    const size_t N = (size_t)W * (size_t)H;
    const double maxCanvasR = std::min(W, H) * 0.49;

    // Rotation tables
    double sector = 2.0 * PI / double(cfg.arms);
    std::vector<double> hc(cfg.arms), hs(cfg.arms);
    for(int n=0;n<cfg.arms;n++){
        double ang = n * sector;
        hc[n] = cos(ang);
        hs[n] = sin(ang);
    }

    // Device rotation tables
    double* dc=nullptr; double* ds=nullptr;
    cuda_check(cudaMalloc(&dc, cfg.arms*sizeof(double)), "malloc dc");
    cuda_check(cudaMalloc(&ds, cfg.arms*sizeof(double)), "malloc ds");
    cuda_check(cudaMemcpy(dc, hc.data(), cfg.arms*sizeof(double), cudaMemcpyHostToDevice), "copy dc");
    cuda_check(cudaMemcpy(ds, hs.data(), cfg.arms*sizeof(double), cudaMemcpyHostToDevice), "copy ds");

    // Device grids
    int* d_occ=nullptr;
    uint8_t* d_img=nullptr;
    cuda_check(cudaMalloc(&d_occ, N*sizeof(int)), "malloc occ");
    cuda_check(cudaMalloc(&d_img, N*sizeof(uint8_t)), "malloc img");
    cuda_check(cudaMemset(d_occ, 0, N*sizeof(int)), "memset occ");
    cuda_check(cudaMemset(d_img, 0, N*sizeof(uint8_t)), "memset img");

    // Counters
    int frozen = 1;
    int* d_frozen=nullptr;
    cuda_check(cudaMalloc(&d_frozen, sizeof(int)), "malloc frozen");
    cuda_check(cudaMemcpy(d_frozen, &frozen, sizeof(int), cudaMemcpyHostToDevice), "copy frozen");

    double maxR = 1.0;
    double* d_maxR=nullptr;
    cuda_check(cudaMalloc(&d_maxR, sizeof(double)), "malloc maxR");
    cuda_check(cudaMemcpy(d_maxR, &maxR, sizeof(double), cudaMemcpyHostToDevice), "copy maxR");

    // Center seed
    int center_id = cy*W + cx;
    int one = 1;
    uint8_t pix = 255;
    cuda_check(cudaMemcpy(d_occ + center_id, &one, sizeof(int), cudaMemcpyHostToDevice), "seed occ");
    cuda_check(cudaMemcpy(d_img + center_id, &pix, sizeof(uint8_t), cudaMemcpyHostToDevice), "seed img");

    // Workers configuration
    int blocks = ceil_div(cfg.workers, cfg.tpb);
    int totalThreads = blocks * cfg.tpb;

    // RNG
    curandStatePhilox4_32_10_t* d_rng=nullptr;
    cuda_check(cudaMalloc(&d_rng, (size_t)totalThreads*sizeof(*d_rng)), "malloc rng");
    init_rng<<<blocks, cfg.tpb>>>(d_rng, cfg.seed);
    cuda_check(cudaGetLastError(), "init_rng launch");
    cuda_check(cudaDeviceSynchronize(), "init_rng sync");

    // radians for dendritic
    double sigmaRad    = cfg.sigmaDeg * (PI/180.0);
    double sideRad     = cfg.sideDeg  * (PI/180.0);
    double edgeKillRad = cfg.edgeKillDeg * (PI/180.0);

    // Arc setup (host)
    struct ArcBandH { double radius; int required; int cap; };
    std::vector<ArcBandH> arcs;
    bool use_arcs = (cfg.arcs > 0 && cfg.arc_first_seeds > 0);
    if(use_arcs){
        arcs.reserve(cfg.arcs);
        double step = maxCanvasR / (cfg.arcs + 1);
        int req = cfg.arc_first_seeds;
        for(int i=0;i<cfg.arcs;i++){
            ArcBandH a;
            a.radius = step * (i+1);
            a.required = req;
            a.cap = std::min(500000, std::max(req * 64, 256)); // generous cap for safety
            arcs.push_back(a);

            long long next = 1LL * req * cfg.arc_seed_factor;
            if(next > 200000) next = 200000;
            req = (int)next;
        }
    }

    // Device arc buffers (max one in/out at a time)
    Seed* d_arcSeedsA=nullptr;
    Seed* d_arcSeedsB=nullptr;
    int* d_countA=nullptr;
    int* d_countB=nullptr;

    auto alloc_arc_buf = [&](int cap, Seed** buf, int** cnt){
        cuda_check(cudaMalloc(buf, cap*sizeof(Seed)), "malloc arc buf");
        cuda_check(cudaMalloc(cnt, sizeof(int)), "malloc arc cnt");
        int z=0;
        cuda_check(cudaMemcpy(*cnt, &z, sizeof(int), cudaMemcpyHostToDevice), "zero arc cnt");
    };

    if(use_arcs){
        alloc_arc_buf(arcs[0].cap, &d_arcSeedsA, &d_countA);
        if(arcs.size() > 1) alloc_arc_buf(arcs[1].cap, &d_arcSeedsB, &d_countB);
    }

    std::printf("=== CUDA Snowflake (with arcs + workers sweep) ===\n");
    std::printf("Canvas %dx%d arms=%d target=%d seed=%llu out=%s\n",
                W,H,cfg.arms,cfg.target,(unsigned long long)cfg.seed,cfg.out.c_str());
    std::printf("workers=%d tpb=%d => blocks=%d totalThreads=%d\n",
                cfg.workers,cfg.tpb,blocks,totalThreads);
    if(use_arcs){
        std::printf("arcs=%d first_seeds=%d factor=%d\n", cfg.arcs, cfg.arc_first_seeds, cfg.arc_seed_factor);
        for(size_t i=0;i<arcs.size();i++){
            std::printf("  arc%zu R=%.1f required=%d cap=%d\n", i, arcs[i].radius, arcs[i].required, arcs[i].cap);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    auto launch_many = [&](int mode,
                           double innerR, double outerR, double targetR,
                           Seed* seedsIn, int* countIn,
                           Seed* seedsOut, int outCap, int* countOut)
    {
        // reset output counter (device)
        if(countOut){
            int z=0;
            cuda_check(cudaMemcpy(countOut, &z, sizeof(int), cudaMemcpyHostToDevice), "reset out count");
        }

        // get seedsIn count (host) if needed
        int inCountHost = 0;
        if(mode == MODE_BETWEEN_ARCS){
            cuda_check(cudaMemcpy(&inCountHost, countIn, sizeof(int), cudaMemcpyDeviceToHost), "read inCount");
            if(inCountHost <= 0) return;
        }

        // Launch one "batch" of walkers
        walker_kernel<<<blocks, cfg.tpb>>>(
            d_occ, d_img,
            W, H, cx, cy,
            cfg.arms, sector,
            dc, ds,

            cfg.freeStickRadius,
            sigmaRad,
            sideRad,
            cfg.sideStrength,
            cfg.baseStick,
            cfg.stickprob,
            edgeKillRad,

            cfg.margin, cfg.maxSteps,
            d_maxR,
            d_rng,
            d_frozen,

            mode,
            innerR, outerR, targetR,
            seedsIn,
            inCountHost,
            seedsOut,
            outCap,
            countOut
        );

        cuda_check(cudaGetLastError(), "walker_kernel launch");
        cuda_check(cudaDeviceSynchronize(), "walker_kernel sync");
    };

    if(!use_arcs){
        // simple growth until target
        while(true){
            cuda_check(cudaMemcpy(&frozen, d_frozen, sizeof(int), cudaMemcpyDeviceToHost), "read frozen");
            if(frozen >= cfg.target) break;

            launch_many(MODE_PLAIN, 0, 0, -1, nullptr, nullptr, nullptr, 0, nullptr);
        }
    } else {
        // Phase 0: grow until arc0 has enough seeds (or target reached)
        while(true){
            cuda_check(cudaMemcpy(&frozen, d_frozen, sizeof(int), cudaMemcpyDeviceToHost), "read frozen");
            if(frozen >= cfg.target) break;

            int arc0count = 0;
            cuda_check(cudaMemcpy(&arc0count, d_countA, sizeof(int), cudaMemcpyDeviceToHost), "read arc0count");
            if(arc0count >= arcs[0].required) break;

            launch_many(MODE_ARC0, 0, arcs[0].radius, arcs[0].radius,
                        nullptr, nullptr,
                        d_arcSeedsA, arcs[0].cap, d_countA);
        }

        // Between arcs
        for(size_t k=0; k+1<arcs.size(); k++){
            while(true){
                cuda_check(cudaMemcpy(&frozen, d_frozen, sizeof(int), cudaMemcpyDeviceToHost), "read frozen");
                if(frozen >= cfg.target) break;

                int outCount = 0;
                cuda_check(cudaMemcpy(&outCount, d_countB, sizeof(int), cudaMemcpyDeviceToHost), "read outCount");
                if(outCount >= arcs[k+1].required) break;

                launch_many(MODE_BETWEEN_ARCS,
                            arcs[k].radius,
                            arcs[k+1].radius,
                            arcs[k+1].radius,
                            d_arcSeedsA, d_countA,
                            d_arcSeedsB, arcs[k+1].cap, d_countB);
            }

            // swap A/B so next phase uses the new arc seeds as input
            std::swap(d_arcSeedsA, d_arcSeedsB);
            std::swap(d_countA, d_countB);

            // ensure next output buffer has enough capacity (if arcs size > 2)
            if(k+2 < arcs.size()){
                // If B isn't allocated yet or cap mismatch, reallocate B
                cudaFree(d_arcSeedsB);
                cudaFree(d_countB);
                alloc_arc_buf(arcs[k+2].cap, &d_arcSeedsB, &d_countB);
            }
        }

        // After arcs, continue plain growth until target if still not reached
        while(true){
            cuda_check(cudaMemcpy(&frozen, d_frozen, sizeof(int), cudaMemcpyDeviceToHost), "read frozen");
            if(frozen >= cfg.target) break;
            launch_many(MODE_PLAIN, 0, 0, -1, nullptr, nullptr, nullptr, 0, nullptr);
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    cuda_check(cudaMemcpy(&frozen, d_frozen, sizeof(int), cudaMemcpyDeviceToHost), "final frozen");
    std::printf("Frozen=%d target=%d time=%.3f s\n", frozen, cfg.target, sec);

    std::vector<uint8_t> img(N);
    cuda_check(cudaMemcpy(img.data(), d_img, N*sizeof(uint8_t), cudaMemcpyDeviceToHost), "copy img");
    save_ppm(cfg.out.c_str(), W, H, img);
    std::printf("Saved: %s\n", cfg.out.c_str());

    // cleanup
    cudaFree(d_occ); cudaFree(d_img); cudaFree(d_frozen); cudaFree(d_maxR);
    cudaFree(d_rng); cudaFree(dc); cudaFree(ds);
    if(d_arcSeedsA) cudaFree(d_arcSeedsA);
    if(d_arcSeedsB) cudaFree(d_arcSeedsB);
    if(d_countA) cudaFree(d_countA);
    if(d_countB) cudaFree(d_countB);

    return 0;
}
