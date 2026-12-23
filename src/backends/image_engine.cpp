// Text to image: Krea2 (Qwen3-VL text tower -> single-stream DiT -> Wan VAE) on ggml.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include "backends/engines.h"
#include "gpu/compute.h"
#include "krea2/bpe.h"
#include "krea2/dit.h"
#include "krea2/sampling.h"
#include "krea2/text_encoder.h"
#include "krea2/vae.h"
#include "core/settings.h"
#include "util/crashlog.h"
#include "util/image_io.h"
#include "util/png.h"
#include "util/recent.h"
#include "util/sys.h"

namespace {
// Models stay loaded between jobs while their files do not change.
struct Engines {
    std::string tePath, ditKey, vaePath;
    int bits = 8;                       // weight bits of the loaded models (4 = low-memory mode)
    Krea2TextEncoder te;
    Krea2DiT dit;
    Krea2Vae vae;
    Krea2VaeEncoder venc;
    std::string vencPath;
    QwenTokenizer tok;
    bool tokOk = false;
} g;

// the text encoder's output of the last prompts: a repeated job only gets a new seed, so it goes straight to sampling
struct Conditioning { std::vector<float> ctx; int seq = 0; };
Recent<Conditioning> g_cond(16);

double secs(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); }
std::string trim(const std::string& s) { size_t a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t"); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }
}  // namespace

// models are tied to the backend: drop them when the backend is switched
static const bool g_hookImage = (Compute::get().addResetHook([] { g.te.unload(); g.dit.unload(); g.vae.unload(); g.venc.unload(); g.tePath.clear(); g.ditKey.clear(); g.vaePath.clear(); g.vencPath.clear(); }), true);

void releaseImageModels() { g.te.unload(); g.dit.unload(); g.vae.unload(); g.venc.unload(); g.tePath.clear(); g.ditKey.clear(); g.vaePath.clear(); g.vencPath.clear(); }

bool runImage(const Job& job, JobCtl& ctl, std::string& err) {
    const Json& p = job.params;
    std::string ditPath = p.str("model"), tePath = p.str("clip"), vaePath = p.str("vae"), loraPath = p.str("lora");
    if (ditPath.empty() || tePath.empty() || vaePath.empty()) { err = "Select the diffusion model, text encoder and VAE in [Settings]."; return false; }

    // ---- parameters
    std::string pre = trim(p.str("pre_prompt")), main = trim(p.str("prompt")), neg = trim(p.str("negative"));
    std::string prompt = pre.empty() ? main : (main.empty() ? pre : pre + " " + main);
    if (prompt.empty()) { err = "Prompt is empty."; return false; }
    int W = p.integer("width", 720), H = p.integer("height", 720);
    // pick the backend first: Vulkan is fast but renders noise when the DiT sees more than ~6500 tokens in total (cap kept a little lower), CUDA has no such limit
    std::string backendKind;
    int seqEst = 0;
    {
        std::string eb;
        const int thr0 = std::max(4u, std::thread::hardware_concurrency());
        if (!Compute::get().use(p.str("backend"), thr0, eb)) { err = eb; return false; }
        backendKind = Compute::get().kind();
        if (backendKind == "vulkan") {
            if (!g.tokOk) { if (!g.tok.load("", err)) return false; g.tokOk = true; }
            seqEst = (int)g.tok.encode(krea2Template(prompt)).size();      // text tokens count against the same budget
        }
    }
    const auto capToBackend = [&](int& w, int& h) {
        if (backendKind != "vulkan") return;
        const double budget = 6450.0 - seqEst - 24;                        // image tokens: one per 16x16 pixels
        const double toks = std::ceil(w / 16.0) * std::ceil(h / 16.0);
        if (toks <= budget) return;
        const double s = std::sqrt(budget / toks);
        w = std::max(64, (int)(w * s) / 16 * 16); h = std::max(64, (int)(h * s) / 16 * 16);
        ctl.progress(0.0f, "size reduced to " + std::to_string(w) + "x" + std::to_string(h) + " (the Vulkan backend cannot render larger; use CUDA for big images)");
    };
    capToBackend(W, H);
    // image-to-image: the picture sets the aspect ratio; its longest side becomes max(width, height)
    const std::string initPath = trim(p.str("init_image"));
    const float strength = (float)std::min(1.0, std::max(0.02, p.num("denoise", 0.6)));
    ImageRgb initImg; std::vector<float> initPix;
    if (!initPath.empty()) {
        if (!loadImage(initPath, initImg, err)) return false;
        fitSize8(initImg.w, initImg.h, std::max(W, H), W, H);
        capToBackend(W, H);
        resizeToFloat(initImg, W, H, initPix);
    }
    int latW = W / 8, latH = H / 8;
    ctl.info(std::to_string(W) + "x" + std::to_string(H));
    if (latW < 8 || latH < 8) { err = "Image is too small (minimum 64x64)."; return false; }
    int steps = std::min(std::max(p.integer("steps", 10), 1), 150);
    float cfg = (float)p.num("cfg", 1.0);
    std::string sampler = p.str("sampler", "ER-SDE"), sched = p.str("scheduler", "beta");
    long long seed = (long long)p.num("seed", -1);
    if (seed < 0) seed = (long long)(std::random_device{}() & 0x7fffffff);
    float loraStrength = (float)p.num("lora_strength", 1.0);
    if (loraPath.empty()) loraStrength = 0;
    const bool useCfg = cfg > 1.001f;
    const int threads = std::max(4u, std::thread::hardware_concurrency());

    // ---- backend + models
    std::string e2;
    if (!Compute::get().init(threads, e2)) { err = e2; return false; }
    auto t0 = std::chrono::steady_clock::now();
    // if the app dies inside this job (driver problems on some GPUs) the next start notices and falls back to the CPU
    struct Guard { bool on; ~Guard() { if (on) crashGuardEnd(); } } guard{Compute::get().usingGpu()};
    if (guard.on) crashGuardBegin("image job " + std::to_string(job.id) + " on " + Compute::get().description());

    // memory check: the weights of both models live in RAM (also with a GPU: it streams them); an 8-bit set is ~19 GB
    int bits = g.bits;
    if (!(g.te.loaded() && g.tePath == tePath && g.dit.loaded())) {
        MEMORYSTATUSEX ms = {sizeof ms}; GlobalMemoryStatusEx(&ms);
        const double need8 = (double)(sys::fileSize(ditPath) + sys::fileSize(tePath) + sys::fileSize(vaePath)) + 1.5e9, avail = (double)ms.ullAvailPhys;
        const double need4 = (need8 - 1.5e9) * 0.56 + 1.5e9;
        bits = 8;
        if (const char* e = getenv("BAKERY_BITS")) bits = atoi(e) == 4 ? 4 : 8;
        else if (need8 > avail * 0.92) bits = 4;
        char msg[360];
        if (bits == 4 && need4 > avail * 0.92 && !getenv("BAKERY_BITS")) {
            snprintf(msg, sizeof msg, "Not enough free memory for the image models: they need about %.0f GB (%.0f GB in 4-bit low-memory mode) and %.0f GB are free. Close other programs, or use a PC with more RAM.",
                     need8 / 1e9, need4 / 1e9, avail / 1e9);
            logLine(msg); err = msg; return false;
        }
        if (bits == 4) {
            snprintf(msg, sizeof msg, "low-memory mode: 4-bit weights (%.0f GB free, 8-bit needs %.0f GB)", avail / 1e9, need8 / 1e9);
            logLine(msg); ctl.progress(0.0f, msg);
        }
        if (bits != g.bits) { g.te.unload(); g.dit.unload(); g.tePath.clear(); g.ditKey.clear(); g.bits = bits; }
    }
    g.te.quantBits = g.dit.quantBits = bits;
    // small or shared GPU memory (integrated graphics): MLP in slices and smaller VAE tiles keep the graphs small enough to allocate
    const bool smallGpu = Compute::get().usingGpu() && (Compute::get().gpuIntegrated || Compute::get().gpuFreeMB() < 6000 || getenv("BAKERY_LOWGPU"));
    g.dit.mlpChunk = smallGpu ? 512 : 0;
    const int vaeTile = smallGpu ? 32 * 32 : 64 * 64;
    if (smallGpu) logLine("low GPU memory: MLP chunks of 512 tokens, VAE tiles of 32x32 (free " + std::to_string(Compute::get().gpuFreeMB()) + " MB)");
    if (!g.tokOk) { if (!g.tok.load("", err)) return false; g.tokOk = true; }

    if (!g.te.loaded() || g.tePath != tePath) {
        ctl.progress(0.00f, "loading text encoder");
        if (!ctl.checkpoint()) { err = "cancelled"; return false; }
        const auto tl = std::chrono::steady_clock::now();
        if (!g.te.load(tePath, threads, err)) return false;
        g.tePath = tePath;
        logLine("image: text encoder loaded in " + std::to_string((int)(secs(tl) * 10) / 10.0).substr(0, 4) + " s");
    }
    char key[64]; snprintf(key, sizeof key, "|%.4f", loraStrength);
    std::string ditKey = ditPath + "|" + loraPath + key;
    if (!g.dit.loaded() || g.ditKey != ditKey) {
        ctl.progress(0.03f, loraPath.empty() ? "loading diffusion model" : "loading diffusion model + LoRA");
        if (!ctl.checkpoint()) { err = "cancelled"; return false; }
        g.dit.unload();
        const auto tl = std::chrono::steady_clock::now();
        if (!g.dit.load(ditPath, threads, err, [&](float f) { ctl.progress(0.03f + 0.10f * f, "loading diffusion model"); }, loraPath, loraStrength)) return false;
        g.ditKey = ditKey;
        logLine("image: diffusion model loaded in " + std::to_string((int)(secs(tl) * 10) / 10.0).substr(0, 4) + " s");
    }
    if (!g.vae.loaded() || g.vaePath != vaePath) {
        ctl.progress(0.13f, "loading VAE");
        if (!g.vae.load(vaePath, err)) return false;
        g.vaePath = vaePath;
    }
    std::vector<float> initLat;
    if (!initPath.empty()) {
        ctl.progress(0.13f, "encoding the input image");
        if (!g.venc.loaded() || g.vencPath != vaePath) {
            g.venc.unload();
            if (!g.venc.load(vaePath, err)) return false;
            g.vencPath = vaePath;
        }
        if (!g.venc.encode(initPix, H, W, initLat, err)) return false;
    }
    const double loadSec = secs(t0);

    // ---- conditioning
    if (!ctl.checkpoint()) { err = "cancelled"; return false; }
    ctl.progress(0.14f, "encoding prompt");
    std::vector<float> ctxPos, ctxNeg; int seqPos = 0, seqNeg = 0;
    const auto encode = [&](const std::string& text, std::vector<float>& ctx, int& seq) {
        const std::string key = tePath + '\n' + std::to_string(bits) + '\n' + text;      // the file and its weight bits shape the result
        if (const Conditioning* c = g_cond.find(key)) { ctx = c->ctx; seq = c->seq; return true; }
        if (!g.te.encode(g.tok.encode(krea2Template(text)), ctx, seq, err)) return false;
        g_cond.put(key, {ctx, seq});
        return true;
    };
    if (!encode(prompt, ctxPos, seqPos)) return false;
    logLine("image: " + std::to_string(seqPos) + " text tokens, " + std::to_string((latH / 2) * (latW / 2)) + " image tokens");
    if (useCfg && !encode(neg, ctxNeg, seqNeg)) return false;

    // ---- sampling in latent space (DiT needs even latent sizes; extra border is cropped afterwards)
    const int Hp = latH + (latH & 1), Wp = latW + (latW & 1);
    // the first blocks' weights go into GPU memory for this job (they would be read over PCIe on every step); released when the job ends so other tabs get the memory
    struct Resident { Krea2DiT& d; ~Resident() { d.releaseResident(); } } resident{g.dit};
    if (Compute::get().usingGpu() && !smallGpu) {
        const size_t freeMB = Compute::get().gpuFreeMB(), tokens = (size_t)(Hp / 2) * (Wp / 2);
        const size_t reserveMB = 3500 + (size_t)(tokens * 6 / 10);            // activations and the VAE decode that follows
        if (freeMB > reserveMB + 600) {
            const auto tr = std::chrono::steady_clock::now();
            const int n = g.dit.makeResident((freeMB - reserveMB) << 20);
            if (n > 0) logLine("image: " + std::to_string(n) + " of 28 blocks resident on the GPU (" + std::to_string((int)(secs(tr) * 10) / 10.0).substr(0, 3) + " s)");
        }
    }
    std::vector<float> x((size_t)16 * Hp * Wp);
    k2::Rng rng((unsigned long long)seed);
    rng.normal(x);
    std::vector<float> sigmas;
    const bool i2i = !initLat.empty() && strength < 0.999f;
    const int total = i2i ? std::max(steps, (int)std::lround(steps / strength)) : steps;       // schedule for full denoise, keep its tail
    if (sched == "simple") sigmas = k2::simpleSigmas(total);
    else sigmas = k2::betaSigmas(total);
    if (i2i && (int)sigmas.size() > steps + 1) sigmas.erase(sigmas.begin(), sigmas.end() - (steps + 1));
    if (sched != "beta" && sched != "simple") ctl.progress(0.15f, "scheduler '" + sched + "' not available, using beta");
    const int nSteps = (int)sigmas.size() - 1;
    for (auto& v : x) v *= sigmas[0];                                   // CONST noise scaling: sigma*noise + (1-sigma)*latent
    if (!initLat.empty()) {
        for (int c = 0; c < 16; c++) for (int y = 0; y < Hp; y++) for (int xx = 0; xx < Wp; xx++)
            x[((size_t)c * Hp + y) * Wp + xx] += (1.0f - sigmas[0]) * initLat[((size_t)c * latH + std::min(y, latH - 1)) * latW + std::min(xx, latW - 1)];
    }

    auto tSample = std::chrono::steady_clock::now();
    std::vector<float> vPos, vNeg;
    auto denoise = [&](const std::vector<float>& xin, float sigma, std::vector<float>& out) -> bool {
        if (!ctl.checkpoint()) return false;
        std::string e;
        if (!g.dit.forward(xin, Hp, Wp, sigma, ctxPos, seqPos, vPos, e)) { err = e; return false; }
        if (useCfg) {
            if (!ctl.checkpoint()) return false;
            if (!g.dit.forward(xin, Hp, Wp, sigma, ctxNeg, seqNeg, vNeg, e)) { err = e; return false; }
            for (size_t i = 0; i < vPos.size(); i++) vPos[i] = vNeg[i] + cfg * (vPos[i] - vNeg[i]);
        }
        out.resize(xin.size());
        for (size_t i = 0; i < xin.size(); i++) out[i] = xin[i] - vPos[i] * sigma;       // denoised = x - v*sigma
        return true;
    };
    auto onStep = [&](int i, int total) {
        double per = secs(tSample) / (i + 1);
        char b[96]; snprintf(b, sizeof b, "step %d/%d  (%.1f s/step)", i + 1, total, per);
        ctl.progress(0.16f + 0.74f * (float)(i + 1) / total, b);
    };

    bool ok = false;
    if (sampler == "Euler") {
        std::vector<float> den;
        ok = true;
        for (int i = 0; i < nSteps && ok; i++) {
            ok = denoise(x, sigmas[i], den);
            if (!ok) break;
            if (sigmas[i + 1] == 0) x = den;
            else { float dt = sigmas[i + 1] - sigmas[i]; for (size_t k = 0; k < x.size(); k++) x[k] += (x[k] - den[k]) / sigmas[i] * dt; }
            onStep(i, nSteps);
        }
    } else {
        if (sampler != "ER-SDE") ctl.progress(0.15f, "sampler '" + sampler + "' not available, using ER-SDE");
        ok = k2::erSde(x, sigmas, 1.15, denoise, [&](std::vector<float>& n) { rng.normal(n); }, onStep);
    }
    if (!ok) { if (err.empty()) err = "cancelled"; return false; }

    // ---- decode
    if (!ctl.checkpoint()) { err = "cancelled"; return false; }
    ctl.progress(0.91f, "decoding image");
    std::vector<float> lat((size_t)16 * latH * latW);
    for (int c = 0; c < 16; c++) for (int y = 0; y < latH; y++)
        memcpy(&lat[((size_t)c * latH + y) * latW], &x[((size_t)c * Hp + y) * Wp], latW * sizeof(float));
    Krea2Vae::latentToVae(lat, latH, latW);
    std::vector<float> rgb;
    if (!g.vae.decode(lat, latH, latW, rgb, err, vaeTile)) return false;

    const int OW = latW * 8, OH = latH * 8;
    std::vector<uint8_t> px(rgb.size());
    for (size_t i = 0; i < rgb.size(); i++) px[i] = (uint8_t)std::min(255.0f, std::max(0.0f, rgb[i] * 255.0f + 0.5f));
    std::string file = outputPath("image", job.id, ".png");
    char meta[1400];
    snprintf(meta, sizeof meta, "%.1000s\nSteps: %d, Sampler: %s, Scheduler: %s, CFG: %g, Seed: %lld, Size: %dx%d, Model: Krea2%s",
             prompt.c_str(), nSteps, sampler.c_str(), sched.c_str(), cfg, seed, OW, OH, loraPath.empty() ? "" : ", LoRA");
    if (!writePngRgb8(file, px.data(), OW, OH, "parameters", meta)) { err = "cannot write " + file; return false; }
    ctl.addOutput(file);
    char done[160];
    snprintf(done, sizeof done, "%dx%d in %.0f s (load %.0f s) on %s, seed %lld%s", OW, OH, secs(t0), loadSec, Compute::get().description().c_str(), seed,
             loraPath.empty() ? "" : (" , LoRA on " + std::to_string(g.dit.loraPatched) + " layers").c_str());
    ctl.progress(1.0f, done);
    if (guard.on && Compute::safeMode()) { Compute::setSafeMode(false); Settings::get().setUiInt("safe_cpu", 0); }      // a GPU job worked again: leave the safe mode
    return true;
}

// what the cached image models hold in RAM (8-bit weights are about the size of the FP8 files)
size_t imageModelsMB() {
    if (!g.dit.loaded()) return 0;
    const size_t bar = g.ditKey.find('|');
    return (size_t)((sys::fileSize(bar == std::string::npos ? g.ditKey : g.ditKey.substr(0, bar)) + sys::fileSize(g.tePath)) >> 20);
}
