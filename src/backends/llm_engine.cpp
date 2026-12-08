// LLM text generation on the embedded llama.cpp/ggml runtime, with drafting by the model's MTP head when one lies next to it.
#include <algorithm>
#include <chrono>
#include <random>
#include <thread>
#include "backends/engines.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "util/crashlog.h"
#include "util/image_io.h"
#include "util/mp4.h"
#include "util/sys.h"

namespace {
struct ModelCache {
    std::string path;
    llama_model* model = nullptr;
    std::string loraPath;
    llama_adapter_lora* lora = nullptr;
    mtmd_context* mm = nullptr;      // the picture / video reader (mmproj), loaded on the first message that has media
    llama_model* draft = nullptr;    // the MTP head (mtp-*.gguf): guesses a few tokens ahead, the model checks them all in one pass
    ggml_backend_dev_t cacheDev = nullptr;    // set when the experts stay in RAM: the card whose free memory becomes the expert cache
} g_cache;

void freeCache() { if (g_cache.mm) mtmd_free(g_cache.mm); if (g_cache.draft) llama_model_free(g_cache.draft); if (g_cache.model) llama_model_free(g_cache.model); g_cache = ModelCache(); }

// A model larger than the video memory: keep it usable by choosing what stays in system RAM. Mixture-of-experts models keep everything but the experts
// (and Qwen4's per-layer token table, which is only looked up) on the GPU; the video memory left over holds the experts in use (llama.cpp's MoE cache,
// see expertCacheBytes). Others get as many layers as fit.
void planOffload(const std::string& path, llama_model_params& mp, unsigned long long headBytes) {
    static ggml_backend_dev_t dev[2] = {nullptr, nullptr};
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {                   // one GPU backend only (CUDA first): the same card must not count twice
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (!dev[0] || std::string(ggml_backend_dev_name(d)).rfind("CUDA", 0) == 0) dev[0] = d;
    }
    if (!dev[0]) return;
    size_t freeB = 0, totalB = 0; ggml_backend_dev_memory(dev[0], &freeB, &totalB);
    const unsigned long long freeMB = freeB >> 20, fileMB = sys::fileSize(path) >> 20;
    if (fileMB + 2500 + (headBytes >> 20) <= freeMB) return;                                      // fits: leave everything as it was
    mp.devices = dev;
    gguf_init_params gp = {true, nullptr};
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return;
    std::vector<unsigned long long> exps; unsigned long long total = 0, table = 0, expsAll = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const std::string n = gguf_get_tensor_name(g, i); const unsigned long long s = gguf_get_tensor_size(g, i); total += s;
        if (n.rfind("per_layer_token_embd", 0) == 0) table += s;
        if (n.rfind("blk.", 0) == 0) {
            const size_t b = (size_t)atoi(n.c_str() + 4); if (b >= exps.size()) exps.resize(b + 1, 0);
            if (n.find("_exps") != std::string::npos) { exps[b] += s; expsAll += s; }
        }
    }
    gguf_free(g);
    const unsigned long long reserve = (3500ull << 20) + headBytes;           // context, work buffers, the vision reader, the MTP head
    static std::string pattern; static llama_model_tensor_buft_override ov[2];
    if (expsAll) {
        const unsigned long long rest = total - expsAll - table;
        unsigned long long budget = freeB > rest + reserve ? freeB - rest - reserve : 0;
        // The cache is used on CUDA only. Elsewhere: a fixed split, whole blocks of experts on the card. Measured on Vulkan (Qwen4 35B, 12 GB card):
        // fixed split 25-28 tok/s with or without drafting; cache 34 with drafting but 3 without (and picture replies never draft).
        // BAKERY_LLM_MOE_CACHE (test hook): 0 = fixed split, anything else = cache
        const char* hook = getenv("BAKERY_LLM_MOE_CACHE");
        const bool useCache = hook ? atoi(hook) != 0 : std::string(ggml_backend_dev_name(dev[0])).rfind("CUDA", 0) == 0;
        size_t onGpu = 0; while (!useCache && onGpu < exps.size() && exps[onGpu] <= budget) { budget -= exps[onGpu]; onGpu++; }
        if (useCache) g_cache.cacheDev = dev[0];
        std::string blocks; for (size_t b = onGpu; b < exps.size(); b++) blocks += (blocks.empty() ? "" : "|") + std::to_string(b);
        pattern = "per_layer_token_embd";
        if (!blocks.empty()) pattern += "|blk\\.(" + blocks + ")\\..*_exps";
        ov[0] = {pattern.c_str(), ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))};
        ov[1] = {nullptr, nullptr};
        mp.tensor_buft_overrides = ov; mp.n_gpu_layers = 999;
        logLine("llm: model larger than the video memory (" + std::to_string(fileMB) + " MB, " + std::to_string(freeMB) + " MB free): " + (useCache ? std::string("experts in RAM, the ones in use cached on the GPU") : "experts of " + std::to_string(onGpu) + " of " + std::to_string(exps.size()) + " blocks on the GPU, the rest in RAM"));
    } else if (!exps.empty() && total) {
        const unsigned long long room = freeB > reserve ? freeB - reserve : 0;
        mp.n_gpu_layers = (int)((double)exps.size() * (double)room / (double)total);
        logLine("llm: model larger than the video memory: " + std::to_string(mp.n_gpu_layers) + " of " + std::to_string(exps.size()) + " layers on the GPU");
    }
}

// The expert cache takes what is free on the card once the model, the MTP head and the vision reader are loaded, less room for the context, the work
// buffers and the desktop. It lives and dies with the context. BAKERY_LLM_MOE_CACHE=<MiB> (test hook) sets the size.
size_t expertCacheBytes() {
    if (!g_cache.cacheDev) return 0;
    if (const char* e = getenv("BAKERY_LLM_MOE_CACHE")) return (size_t)std::max(0, atoi(e)) << 20;
    size_t freeB = 0, totalB = 0; ggml_backend_dev_memory(g_cache.cacheDev, &freeB, &totalB);
    const size_t keep = (size_t)2048 << 20;
    return freeB > keep + ((size_t)256 << 20) ? freeB - keep : 0;
}

// the vision file next to the model: mmproj-<name>-<precision>.gguf, where the model file name starts with <name>
std::string findMmproj(const std::string& model) {
    const size_t cut = model.find_last_of("\\/"); if (cut == std::string::npos) return "";
    const std::string dir = model.substr(0, cut); std::string base = model.substr(cut + 1);
    auto lower = [](std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; };
    base = lower(base);
    std::vector<std::string> files; sys::listFiles(dir, files, 0);
    std::string best;
    for (auto& f : files) {
        std::string n = lower(f);
        if (n.rfind("mmproj", 0) != 0 || n.size() < 12 || n.compare(n.size() - 5, 5, ".gguf") != 0) continue;
        std::string key = n.substr(6, n.size() - 11); if (!key.empty() && (key[0] == '-' || key[0] == '_')) key.erase(0, 1);
        for (const char* q : {"-bf16", "-f16", "-f32", "-q8_0"}) { const size_t l = strlen(q); if (key.size() > l && key.compare(key.size() - l, l, q) == 0) { key.resize(key.size() - l); break; } }
        if (key.empty() || base.rfind(key, 0) != 0) continue;
        if (best.empty() || n.find("-f16") != std::string::npos) best = sys::join(dir, f);
    }
    return best;
}

// the MTP head next to the model: mtp-<name>[-<quant>].gguf, where the model file name starts with <name>
std::string findMtp(const std::string& model) {
    const size_t cut = model.find_last_of("\\/"); if (cut == std::string::npos) return "";
    const std::string dir = model.substr(0, cut); std::string base = model.substr(cut + 1);
    auto lower = [](std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; };
    base = lower(base);
    std::vector<std::string> files; sys::listFiles(dir, files, 0);
    for (auto& f : files) {
        const std::string n = lower(f);
        if (n.rfind("mtp-", 0) != 0 || n.size() < 10 || n.compare(n.size() - 5, 5, ".gguf") != 0) continue;
        std::string key = n.substr(4, n.size() - 9);
        if (base.rfind(key, 0) != 0) key = key.substr(0, key.find_last_of('-'));        // a head in another precision than the model
        if (!key.empty() && base.rfind(key, 0) == 0) return sys::join(dir, f);
    }
    return "";
}

// tokens drafted per step; test hook: BAKERY_LLM_MTP=0 turns drafting off, another number changes the length
int mtpLength() { const char* e = getenv("BAKERY_LLM_MTP"); return e ? std::max(0, std::min(8, atoi(e))) : 1; }   // measured with experts in RAM: 1 is about 10% faster than none, 3 is slower than none

// Drafting with the MTP head. The head reads each token together with the model's hidden state one position earlier, so everything the model
// reads is fed to the head too (feed), and its own last state is kept for the next step.
struct Mtp {
    llama_context* tgt = nullptr;
    llama_context* ctx = nullptr;
    llama_batch_ext* batch = nullptr;
    int n_embd = 0, length = 0;
    std::vector<float> pending;      // the model's state before the next token
    std::vector<float> rows;         // the model's states for the tokens of the last feed
    long long drafted = 0, accepted = 0;
    ~Mtp() { if (batch) llama_batch_ext_free(batch); if (ctx) llama_free(ctx); }

    bool start(llama_model* head, llama_context* target, llama_context_params cp, int n) {
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; cp.ctx_other = target; cp.n_rs_seq = 0; cp.moe_cache_size = 0;
        ctx = llama_init_from_model(head, cp);
        if (!ctx) return false;
        tgt = target; length = n;
        n_embd = llama_model_n_embd_out(head);
        batch = llama_batch_ext_init(ctx);
        pending.assign(n_embd, 0.0f);
        llama_set_embeddings_nextn(tgt, true, false);
        llama_set_embeddings_nextn(ctx, true, true);
        return true;
    }
    void add(llama_token id, llama_pos pos, const float* state, bool output) {
        const int32_t i = llama_batch_ext_add_token(batch, 0, id);
        llama_batch_ext_set_pos(batch, i, &pos);
        llama_batch_ext_set_output_logits(batch, i, output);
        llama_batch_ext_set_embd_state(batch, i, {state, 1, (size_t)n_embd});
    }
    // after the model has read toks[0..n) at pos0..: give the head the same tokens
    bool feed(const llama_token* toks, int n, llama_pos pos0) {
        rows.resize((size_t)n * n_embd);
        for (int i = 0; i < n; i++) {
            const float* h = llama_get_embeddings_nextn_ith(tgt, i);
            if (!h) return false;
            std::copy(h, h + n_embd, rows.begin() + (size_t)i * n_embd);
        }
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) add(toks[i], pos0 + i, i ? &rows[(size_t)(i - 1) * n_embd] : pending.data(), false);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
        keep(n - 1);
        return true;
    }
    // the model's state after token i of the last feed becomes the one before the next token
    void keep(int i) { std::copy(rows.begin() + (size_t)i * n_embd, rows.begin() + (size_t)(i + 1) * n_embd, pending.begin()); }

    // guesses what follows `last` (at position pos); leaves the head as it was before
    void draft(llama_token last, llama_pos pos, int want, int n_vocab, std::vector<llama_token>& out) {
        out.clear();
        std::vector<float> state = pending;
        llama_token id = last;
        for (int i = 0; i < want; i++) {
            llama_batch_ext_clear(batch);
            add(id, pos + i, state.data(), true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
            const float* logits = llama_get_logits_ith(ctx, 0);
            const float* h = llama_get_embeddings_nextn_ith(ctx, 0);
            if (!logits || !h) break;
            id = (llama_token)(std::max_element(logits, logits + n_vocab) - logits);
            std::copy(h, h + n_embd, state.begin());
            out.push_back(id);
        }
        llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1);
    }
};

bool isVideoFile(const std::string& p) {
    std::string e = p.size() > 4 ? p.substr(p.size() - 4) : ""; for (auto& c : e) c = (char)tolower((unsigned char)c);
    return e == ".mp4" || e == ".mov" || e == ".avi" || e == ".wmv" || e == ".mkv" || e == ".m4v" || e == "webm";
}

// Media tags in a message are \x02<file>\x03. They become the reader's markers (a video: its frames, two per time stamp) and the bitmaps are collected in
// the same order. Without a vision file, or for all but the newest few attachments, a tag becomes a short note instead.
bool expandMedia(std::string& content, bool use, std::vector<mtmd_bitmap*>& bitmaps, std::string& err) {
    for (size_t a = content.find('\x02'); a != std::string::npos; a = content.find('\x02')) {
        const size_t b = content.find('\x03', a); if (b == std::string::npos) { content.erase(a, 1); continue; }
        const std::string file = content.substr(a + 1, b - a - 1);
        std::string repl;
        if (!use) repl = "(an earlier attachment)";
        else if (isVideoFile(file)) {
            std::vector<std::vector<uint8_t>> frames; std::vector<double> at; int w = 0, h = 0; double secs = 0;
            if (!readMp4Sampled(file, 16, 448, frames, at, w, h, secs, err)) return false;
            char t[48]; snprintf(t, sizeof t, "(a video of %.1f seconds) ", secs); repl = t;
            for (size_t i = 0; i < frames.size(); i++) {
                if (i % 2 == 0) { snprintf(t, sizeof t, "<%.1f seconds>", at[i]); repl += t; }
                mtmd_bitmap* bm = mtmd_bitmap_init((uint32_t)w, (uint32_t)h, frames[i].data());
                mtmd_bitmap_set_mergeable(bm, true); mtmd_bitmap_set_is_video(bm, true);
                bitmaps.push_back(bm); repl += mtmd_default_marker();
            }
        } else {
            ImageRgb img; if (!loadImage(file, img, err)) return false;
            bitmaps.push_back(mtmd_bitmap_init((uint32_t)img.w, (uint32_t)img.h, img.px.data()));
            repl = mtmd_default_marker();
        }
        content.replace(a, b - a + 1, repl);
    }
    return true;
}

void quietLog(ggml_log_level level, const char* text, void*) { if (level >= GGML_LOG_LEVEL_WARN && text) logLine(std::string("[llama] ") + text); }      // quiet on screen, kept in bakery.log

bool ensureModel(const std::string& path, const std::string& lora, JobCtl& ctl, std::string& err) {
    static bool inited = false;
    if (!inited) { llama_log_set(quietLog, nullptr); mtmd_helper_log_set(quietLog, nullptr); llama_backend_init(); inited = true; }
    if (g_cache.model && g_cache.path == path && g_cache.loraPath == lora) return true;
    freeCache();
    ctl.progress(0, "loading model");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;      // GPU backend DLL if present, otherwise falls back to CPU
    static ggml_backend_dev_t onlyDev[2] = {nullptr, nullptr};                              // test hook: BAKERY_LLM_DEVICE=cuda|vulkan runs the model on that one backend
    if (const char* e = getenv("BAKERY_LLM_DEVICE")) {
        std::string want = e; for (auto& ch : want) ch = (char)tolower((unsigned char)ch);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) { ggml_backend_dev_t d = ggml_backend_dev_get(i); std::string nm = ggml_backend_dev_name(d); for (auto& ch : nm) ch = (char)tolower((unsigned char)ch); if (nm.rfind(want, 0) == 0) { onlyDev[0] = d; mp.devices = onlyDev; break; } }
    }
    const std::string head = mtpLength() > 0 ? findMtp(path) : std::string();
    if (!mp.devices) planOffload(path, mp, head.empty() ? 0 : sys::fileSize(head));
    // A split model reads parts of itself from RAM or disk for every token. Left memory-mapped, those parts (Qwen4's per-layer word table above all) come
    // off the disk as new words appear: on a hard disk, chat ran six times slower. So read the whole file into RAM when there is room.
    // BAKERY_LLM_MMAP=1 (test hook) keeps llama.cpp's own choice.
    if (mp.tensor_buft_overrides && !getenv("BAKERY_LLM_MMAP") && freeRamMB() > (sys::fileSize(path) >> 20) + 8192) { mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.lazy_mode = LLAMA_LAZY_MODE_OFF; }
    mp.progress_callback_user_data = &ctl;
    mp.progress_callback = [](float done, void* c) { JobCtl* j = (JobCtl*)c; j->progress(done, "loading model"); return j->checkpoint(); };
    g_cache.model = llama_model_load_from_file(path.c_str(), mp);
    if (!g_cache.model) { err = "cannot load model: " + path; return false; }
    g_cache.path = path;
    if (!head.empty()) {
        llama_model_params dp = llama_model_default_params();
        dp.n_gpu_layers = 999; dp.devices = mp.devices;
        dp.load_mtp = true;                                         // llama.cpp skips MTP layers unless asked for them, even in a file that holds nothing else
        g_cache.draft = llama_model_load_from_file(head.c_str(), dp);
        if (!g_cache.draft) logLine("llm: cannot load the MTP head, running without it: " + head);
        else if (llama_model_n_layer_nextn(g_cache.draft) != 1 || llama_model_n_embd_out(g_cache.draft) != llama_model_n_embd_out(g_cache.model)) {
            logLine("llm: this MTP head does not fit the model, running without it: " + head);
            llama_model_free(g_cache.draft); g_cache.draft = nullptr;
        }
    }
    if (!lora.empty()) {
        g_cache.lora = llama_adapter_lora_init(g_cache.model, lora.c_str());
        if (!g_cache.lora) { err = "cannot load LoRA: " + lora; return false; }
        g_cache.loraPath = lora;
    }
    return true;
}

// frees the cached chat model (the video generator needs the video memory and runs its own GPU backend)
void releaseLLMModel() { freeCache(); }

std::string stripThink(const std::string& s) {
    size_t a = s.find("<think>"), b = s.find("</think>");
    if (a == std::string::npos && b != std::string::npos) return s.substr(b + 8);
    if (a != std::string::npos && b != std::string::npos && b > a) return s.substr(0, a) + s.substr(b + 8);
    return s;
}
}  // namespace

void releaseLLM() { releaseLLMModel(); }
bool llmCanSee(const std::string& model) { return !model.empty() && !findMmproj(model).empty(); }

bool runLLM(const Job& job, JobCtl& ctl, std::string& err) {
    const Json& p = job.params;
    std::string path = p.str("model");
    if (path.empty()) { err = "No model selected (open [Settings] on this tab)."; return false; }
    std::string prompt = p.str("prompt");
    const bool chat = p.get("messages").t == Json::Arr && !p.get("messages").a.empty();      // whole conversation instead of one prompt
    if (prompt.empty() && !chat) { err = "Prompt is empty."; return false; }
    if (!ensureModel(path, p.str("lora"), ctl, err)) return false;
    llama_model* model = g_cache.model;
    const llama_vocab* vocab = llama_model_get_vocab(model);

    int nCtx = std::max(256, p.integer("ctx", 4096));
    int maxNew = std::max(1, p.integer("max_tokens", 512));
    int threads = p.integer("threads", 0);
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);      // one per core: two per core is slower when part of the model runs on the CPU

    // ---- prompt via the model's own chat template
    std::string sys = p.str("system");
    std::vector<llama_chat_message> msgs;
    std::vector<std::string> keep;                                 // owns the strings the message structs point at
    size_t totalChars = prompt.size() + sys.size();
    struct Bitmaps { std::vector<mtmd_bitmap*> v; ~Bitmaps() { for (auto* b : v) mtmd_bitmap_free(b); } } media;
    const std::string mmproj = chat ? findMmproj(path) : std::string();
    if (chat) {
        const auto& all = p.get("messages").a;
        int seen = 0; size_t firstUsed = all.size();                // pictures of the newest three messages that have any are looked at
        for (size_t i = all.size(); i-- > 0 && seen < 3;) if (all[i].str("content").find('\x02') != std::string::npos) { seen++; firstUsed = i; }
        for (size_t i = 0; i < all.size(); i++) {
            std::string content = all[i].str("content");
            if (!expandMedia(content, !mmproj.empty() && i >= firstUsed, media.v, err)) return false;
            keep.push_back(all[i].str("role")); keep.push_back(content); totalChars += content.size();
        }
        for (size_t i = 0; i + 1 < keep.size(); i += 2) msgs.push_back({keep[i].c_str(), keep[i + 1].c_str()});
        if (prompt.empty()) prompt = keep.back();
    } else {
        if (!sys.empty()) msgs.push_back({"system", sys.c_str()});
        msgs.push_back({"user", prompt.c_str()});
    }
    const char* tmpl = llama_model_chat_template(model, nullptr);
    std::string text = prompt;
    bool templated = false;
    if (tmpl) {
        std::vector<char> buf(totalChars * 2 + 1024);
        int n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t)buf.size());
        if (n > (int)buf.size()) { buf.resize(n); n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t)buf.size()); }
        if (n > 0) { text.assign(buf.data(), n); templated = true; }
        // Qwen4 thinks at length unless the answer starts with an empty thought: the app wants the answer
        if (templated && std::string(tmpl).find("reasoning_effort") != std::string::npos && std::string(tmpl).find("<think>") != std::string::npos && !p.boolean("think", false)) text += "<think></think>";
    }
    // pictures and video: load the vision reader once, then turn text + bitmaps into chunks
    struct Chunks { mtmd_input_chunks* c = nullptr; ~Chunks() { if (c) mtmd_input_chunks_free(c); } } chunks;
    if (!media.v.empty()) {
        if (!g_cache.mm) {
            ctl.progress(0, "loading the vision model");
            mtmd_context_params mpar = mtmd_context_params_default();
            mpar.use_gpu = true; mpar.n_threads = threads; mpar.print_timings = false; mpar.image_max_tokens = 1536;
            g_cache.mm = mtmd_init_from_file(mmproj.c_str(), model, mpar);
            if (!g_cache.mm) { err = "cannot load the vision file: " + mmproj; return false; }
        }
        ctl.progress(0, "looking at the attachments");
        chunks.c = mtmd_input_chunks_init();
        mtmd_input_text it = {text.c_str(), text.size(), !templated, true};
        std::vector<const mtmd_bitmap*> ptrs(media.v.begin(), media.v.end());
        if (mtmd_tokenize(g_cache.mm, chunks.c, &it, ptrs.data(), ptrs.size()) != 0) { err = "the vision model could not read the attachments"; return false; }
        nCtx = std::max(nCtx, (int)mtmd_helper_get_n_tokens(chunks.c) + maxNew + 64);
    }
    std::vector<llama_token> toks(text.size() + 16);
    int nt = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), !templated, true);
    if (nt < 0) { toks.resize(-nt); nt = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), !templated, true); }
    if (nt <= 0) { err = "tokenization failed"; return false; }
    toks.resize(nt);
    if (media.v.empty() && nt + 1 >= nCtx) { err = "Prompt is " + std::to_string(nt) + " tokens, larger than the context (" + std::to_string(nCtx) + "). Raise Context in settings."; return false; }
    if (media.v.empty()) maxNew = std::min(maxNew, nCtx - nt);

    // ---- context
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = nCtx; cp.n_batch = 512; cp.n_threads = threads; cp.n_threads_batch = threads;
    if (const char* e = getenv("BAKERY_LLM_THREADS")) { cp.n_threads = cp.n_threads_batch = atoi(e); }                    // test hooks
    if (const char* e = getenv("BAKERY_LLM_FA")) cp.flash_attn_type = atoi(e) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (const char* e = getenv("BAKERY_LLM_UBATCH")) cp.n_ubatch = (uint32_t)atoi(e);
    // drafting needs the model to take back rejected tokens (n_rs_seq); turns with pictures run without it
    bool useMtp = g_cache.draft && media.v.empty() && mtpLength() > 0;
    if (useMtp) cp.n_rs_seq = (uint32_t)mtpLength();
    cp.moe_cache_size = expertCacheBytes();
    if (const char* e = getenv("BAKERY_LLM_CPU_SHARE")) cp.moe_cache_cpu_share = (float)atof(e);
    if (cp.moe_cache_size) logLine("llm: expert cache on the GPU: " + std::to_string(cp.moe_cache_size >> 20) + " MB");
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx && cp.moe_cache_size) { logLine("llm: no room for the expert cache, running without it"); cp.moe_cache_size = 0; ctx = llama_init_from_model(model, cp); }
    if (!ctx) { err = "cannot create context (out of memory? try a smaller Context)"; return false; }
    struct Free { llama_context* c; llama_sampler* s = nullptr; ~Free() { if (s) llama_sampler_free(s); llama_free(c); } } guard{ctx};
    if (g_cache.lora) { llama_adapter_lora* ad = g_cache.lora; float sc = (float)p.num("lora_scale", 1.0); llama_set_adapters_lora(ctx, &ad, 1, &sc); }

    Mtp mtp;                                                        // declared after the guard: its context is freed before the model's
    if (useMtp && (llama_n_rs_seq(ctx) == 0 || !mtp.start(g_cache.draft, ctx, cp, mtpLength()))) { logLine("llm: drafting is not possible with this model, running without it"); useMtp = false; }
    struct BatchFree { llama_batch_ext* b; ~BatchFree() { if (b) llama_batch_ext_free(b); } } mb{useMtp ? llama_batch_ext_init(ctx) : nullptr};
    // the model reads toks[0..n) at pos0.. through the batch that can ask for several outputs
    auto readTokens = [&](const llama_token* t, int n, llama_pos pos0, bool everyOutput, bool lastOutput) {
        llama_batch_ext_clear(mb.b);
        for (int i = 0; i < n; i++) {
            const int32_t k = llama_batch_ext_add_token(mb.b, 0, t[i]);
            const llama_pos pos = pos0 + i;
            llama_batch_ext_set_pos(mb.b, k, &pos);
            llama_batch_ext_set_output_logits(mb.b, k, everyOutput || (lastOutput && i == n - 1));
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, mb.b) == 0 && mtp.feed(t, n, pos0);
    };

    // ---- sampler
    llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    guard.s = smpl;
    float temp = (float)p.num("temperature", 0.7);
    int seed = p.integer("seed", -1);
    if (seed < 0) seed = (int)(std::random_device{}() & 0x7fffffff);
    float rp = (float)p.num("repeat_penalty", 1.05);
    if (rp != 1.0f) llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, rp, 0.0f, 0.0f));
    if (temp <= 0.0f) llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    else {
        int topk = p.integer("top_k", 40); float topp = (float)p.num("top_p", 0.95), minp = (float)p.num("min_p", 0.05);
        if (topk > 0) llama_sampler_chain_add(smpl, llama_sampler_init_top_k(topk));
        if (topp < 1.0f) llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topp, 1));
        if (minp > 0.0f) llama_sampler_chain_add(smpl, llama_sampler_init_min_p(minp, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist((uint32_t)seed));
    }

    const auto tPrompt = std::chrono::steady_clock::now();
    // ---- prompt ingestion
    ctl.progress(0, "reading prompt (" + std::to_string(nt) + " tokens)");
    if (chunks.c) {
        if (!ctl.checkpoint()) { err = "cancelled"; return false; }
        llama_pos past = 0;
        if (mtmd_helper_eval_chunks(g_cache.mm, ctx, chunks.c, 0, 0, cp.n_batch, true, &past) != 0) { err = "decode failed while reading the pictures"; return false; }
        nt = (int)mtmd_helper_get_n_tokens(chunks.c);
        logLine("llm: " + std::to_string(media.v.size()) + " picture(s) / video frame(s), " + std::to_string(nt) + " tokens with the text");
    } else for (int i = 0; i < nt; i += cp.n_batch) {
        if (!ctl.checkpoint()) { err = "cancelled"; return false; }
        int n = std::min<int>(cp.n_batch, nt - i);
        const bool ok = useMtp ? readTokens(toks.data() + i, n, i, false, i + n == nt) : llama_decode(ctx, llama_batch_get_one(toks.data() + i, n)) == 0;
        if (!ok) { err = "decode failed while reading the prompt"; return false; }
    }

    const double promptSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tPrompt).count();
    // ---- generation
    std::string out;
    int gen = 0;
    llama_token tok = 0;
    const auto tGen = std::chrono::steady_clock::now();
    auto rate = [&]() { double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tGen).count(); if (s > 0.2 && gen > 0) { char b[32]; snprintf(b, sizeof b, "%.1f tok/s", gen / s); ctl.info(b); } };
    int shown = 0;
    // takes one sampled token into the answer; false at the end of the answer
    auto take = [&](llama_token t) {
        if (llama_vocab_is_eog(vocab, t)) return false;
        char piece[256];
        int n = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, false);
        if (n == 0) {                       // a special token has no text this way. Qwen4's tool tags are special tokens and the chat must see them
            n = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, true);
            if (n > 0) { const std::string tag(piece, n); if (tag != "<tool_call>" && tag != "</tool_call>") n = 0; }
        }
        if (n > 0) out.append(piece, n);
        gen++;
        if (gen >= shown) { shown = gen + 6; rate(); ctl.setText(stripThink(out)); ctl.progress((float)gen / maxNew, std::to_string(gen) + " / " + std::to_string(maxNew) + " tokens"); }
        return gen < maxNew;
    };
    if (!useMtp) {
        while (true) {
            if (!ctl.checkpoint()) { err = "cancelled"; return false; }
            tok = llama_sampler_sample(smpl, ctx, -1);
            if (!take(tok)) break;
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) { err = "decode failed during generation"; return false; }
        }
    } else {
        std::vector<llama_token> guess, step;
        llama_pos pos = nt;                                          // where `tok`, sampled but not yet read, goes
        tok = llama_sampler_sample(smpl, ctx, -1);
        bool more = take(tok);
        while (more) {
            if (!ctl.checkpoint()) { err = "cancelled"; return false; }
            mtp.draft(tok, pos, std::min({mtp.length, maxNew - gen, nCtx - pos - 1}), llama_vocab_n_tokens(vocab), guess);
            step.assign(1, tok); step.insert(step.end(), guess.begin(), guess.end());
            if (!readTokens(step.data(), (int)step.size(), pos, true, true)) { err = "decode failed during generation"; return false; }
            // sample the model's own choice at each position: as long as it equals the guess, the next position is already computed
            size_t right = 0;
            for (;;) {
                tok = llama_sampler_sample(smpl, ctx, (int32_t)right);
                more = take(tok);
                if (!more || right == guess.size() || tok != guess[right]) break;
                right++;
            }
            mtp.drafted += (long long)guess.size(); mtp.accepted += (long long)right;
            if (right < guess.size()) {                              // forget the wrong guesses, in both
                const llama_pos from = pos + 1 + (llama_pos)right;
                if (more && (!llama_memory_seq_rm(llama_get_memory(ctx), 0, from, -1) || !llama_memory_seq_rm(llama_get_memory(mtp.ctx), 0, from, -1))) { err = "cannot take back drafted tokens"; return false; }
                mtp.keep((int)right);
            }
            pos += 1 + (llama_pos)right;
        }
        logLine("llm: MTP drafted " + std::to_string(mtp.drafted) + " tokens, " + std::to_string(mtp.accepted) + " accepted");
    }
    rate();
    { const double gs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tGen).count(); char b[200]; snprintf(b, sizeof b, "llm: prompt %d tokens in %.2f s (%.0f tok/s), %d tokens generated in %.2f s (%.1f tok/s), %d threads", nt, promptSec, nt / std::max(promptSec, 1e-3), gen, gs, gen / std::max(gs, 1e-3), cp.n_threads); logLine(b); }
    out = stripThink(out);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    size_t lead = out.find_first_not_of("\n ");
    if (lead != std::string::npos) out = out.substr(lead);
    ctl.setText(out);
    if (p.boolean("no_output", false)) return true;                 // used internally (audio prompt expansion): text only

    std::string file = outputPath("llm", job.id, ".txt");
    if (!sys::writeFile(file, out)) { err = "cannot write " + file; return false; }
    ctl.addOutput(file);
    return true;
}



size_t llmModelMB() { return g_cache.model ? (size_t)(sys::fileSize(g_cache.path) >> 20) : 0; }
