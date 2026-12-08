#include "ui/dialogs.h"
#include <commctrl.h>
#include "backends/engines.h"
#include "core/cuda_libs.h"
#include "core/download.h"
#include "core/settings.h"
#include "ui/modal.h"
#include "util/sys.h"

// =============================================================== model settings
namespace {
// start a fresh copy of the app a moment after this one has closed, then close this one (the main window is the dialog's owner)
void restartApp(HWND dlg) {
    wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring cmd = std::wstring(L"cmd.exe /c ping -n 3 127.0.0.1 >nul & start \"\" \"") + exe + L"\"";
    STARTUPINFOW si = {sizeof si}; PROCESS_INFORMATION pi = {};
    if (CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) { CloseHandle(pi.hProcess); CloseHandle(pi.hThread); }
    HWND owner = GetWindow(dlg, GW_OWNER);
    PostMessageW(owner ? owner : dlg, WM_CLOSE, 0, 0);
}

struct RoleRow { const Role* role; HWND combo; std::vector<std::string> values; std::vector<ModelFile> extras; };

struct SettingsDlg : Modal {
    Kind kind; bool changed = false;
    std::vector<RoleRow> rows;
    HWND status = nullptr, cudaStatus = nullptr, cudaBtn = nullptr;
    bool cudaAsked = false;

    void fill(RoleRow& r, const std::string& current) {
        SendMessageW(r.combo, CB_RESETCONTENT, 0, 0);
        r.values.clear();
        SendMessageW(r.combo, CB_ADDSTRING, 0, (LPARAM)L"(none)"); r.values.push_back("");
        int sel = 0;
        auto items = Settings::get().scan(kind, *r.role);
        for (auto& x : r.extras) {          // candidates from "Search in folder"
            bool dup = false; for (auto& it : items) if (it.value == x.value) dup = true;
            if (!dup) items.push_back(x);
        }
        bool found = current.empty();
        for (auto& it : items) {
            SendMessageW(r.combo, CB_ADDSTRING, 0, (LPARAM)sys::widen(it.label).c_str());
            r.values.push_back(it.value);
            if (it.value == current) { sel = (int)r.values.size() - 1; found = true; }
        }
        if (!found) {
            SendMessageW(r.combo, CB_ADDSTRING, 0, (LPARAM)sys::widen("[custom] " + current).c_str());
            r.values.push_back(current); sel = (int)r.values.size() - 1;
        }
        SendMessageW(r.combo, CB_SETCURSEL, sel, 0);
    }
    void refreshCuda() {
        CudaInstaller& ci = CudaInstaller::get();
        bool inst = cudaLibsInstalled();
        EnableWindow(cudaBtn, !inst && !ci.running());
        uiSetText(cudaBtn, inst ? "CUDA libraries installed" : "Download CUDA libraries");
        uiSetText(cudaStatus, inst && !ci.done() ? "Installed. Restart the app after installing for the first time." : ci.status());
    }
    void onTimer() override {
        if (!cudaStatus) return;
        CudaInstaller& ci = CudaInstaller::get();
        refreshCuda();
        if (ci.done() && !cudaAsked) {
            cudaAsked = true;
            if (MessageBoxW(hwnd, L"The CUDA libraries are installed.\n\nRestart the app now to start using them?", L"Dopplers Bakery", MB_YESNO | MB_ICONQUESTION) == IDYES) restartApp(hwnd);
        }
    }
    void onCreate() override {
        const auto& roles = rolesOf(kind);
        int y = 14, W = 640;
        uiPlace(uiMake(hwnd, L"STATIC", "Files are looked up in the models folder next to the program:\n" + sys::modelsDir() +
                       "\n(plus any ComfyUI-style folder added through Models > Add models folder).", SS_LEFT), 14, y, W - 28, 48);
        y += 58;
        for (size_t i = 0; i < roles.size(); i++) {
            RoleRow r; r.role = &roles[i];
            uiPlace(uiMake(hwnd, L"STATIC", std::string(roles[i].label) + (roles[i].required ? " *" : ""), SS_LEFT), 14, y, W - 28, 18);
            r.combo = uiMake(hwnd, L"COMBOBOX", "", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 100 + (int)i);
            uiPlace(r.combo, 14, y + 20, W - 130, 300);
            uiPlace(uiMake(hwnd, L"BUTTON", "Browse...", BS_PUSHBUTTON | WS_TABSTOP, 200 + (int)i), W - 106, y + 19, 92, 26);
            fill(r, Settings::get().selection(kind, roles[i].key));
            rows.push_back(r);
            y += 56;
        }
        // optional GPU runtime: Vulkan is built in; CUDA allows images above 1264 px
        uiPlace(uiMake(hwnd, L"STATIC", "GPU: Vulkan is built in (fast, images up to 1264 px). The optional CUDA libraries (about 0.66 GB, downloaded from github.com/ggml-org/llama.cpp) allow larger images.", SS_LEFT), 14, y + 4, W - 28, 34);
        cudaBtn = uiMake(hwnd, L"BUTTON", "Download CUDA libraries", BS_PUSHBUTTON | WS_TABSTOP, 301);
        uiPlace(cudaBtn, 14, y + 42, 190, 28);
        cudaStatus = uiMake(hwnd, L"STATIC", "", SS_LEFT | SS_ENDELLIPSIS);
        uiPlace(cudaStatus, 212, y + 48, W - 226, 18);
        refreshCuda();
        y += 84;
        SetTimer(hwnd, 1, 300, nullptr);
        uiPlace(uiMake(hwnd, L"BUTTON", "Search in folder...", BS_PUSHBUTTON | WS_TABSTOP, 300), 14, y + 6, 150, 28);
        status = uiMake(hwnd, L"STATIC", "", SS_LEFT | SS_ENDELLIPSIS);
        uiPlace(status, 172, y + 12, W - 172 - 220, 18);
        uiPlace(uiMake(hwnd, L"BUTTON", "OK", BS_DEFPUSHBUTTON | WS_TABSTOP, IDOK), W - 200, y + 6, 90, 28);
        uiPlace(uiMake(hwnd, L"BUTTON", "Cancel", BS_PUSHBUTTON | WS_TABSTOP, IDCANCEL), W - 104, y + 6, 90, 28);
        SetWindowPos(hwnd, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER);
        // grow the window to fit the rows
        RECT wr; GetWindowRect(hwnd, &wr);
        RECT want = {0, 0, W, y + 48}; AdjustWindowRectEx(&want, WS_CAPTION | WS_SYSMENU, FALSE, WS_EX_DLGMODALFRAME);
        SetWindowPos(hwnd, nullptr, 0, 0, want.right - want.left, want.bottom - want.top, SWP_NOMOVE | SWP_NOZORDER);
    }
    void onCommand(int id, int) override {
        if (id >= 200 && id < 200 + (int)rows.size()) {
            RoleRow& r = rows[id - 200];
            std::string p; bool ok;
            if (std::string(r.role->exts) == "dir") ok = pickFolder(hwnd, p, L"Select the model folder");
            else ok = pickFile(hwnd, p, L"Model files\0*.safetensors;*.gguf;*.pth;*.bin;*.ckpt;*.pt\0All files\0*.*\0");
            if (ok) fill(r, p);
        } else if (id == 301) {
            if (MessageBoxW(hwnd, L"Download the CUDA libraries (about 660 MB) from github.com/ggml-org/llama.cpp and unpack them next to the program?\n\nThey need an NVIDIA GPU with a recent driver. The app has to be restarted afterwards.", L"Download CUDA libraries", MB_YESNO | MB_ICONQUESTION) == IDYES) { CudaInstaller::get().start(); refreshCuda(); }
        } else if (id == 300) {
            std::string folder;
            if (!pickFolder(hwnd, folder, L"Select a folder to search (subfolders are included)")) return;
            uiSetText(status, "Searching...");
            UpdateWindow(hwnd);
            std::vector<CatEntry> mine;
            for (auto& e : loadCatalog()) if (e.kind == kind) mine.push_back(e);
            int hits = scanFolderForCatalog(folder, mine);          // known models are selected right away
            int extra = 0;
            for (auto& r : rows) {
                r.extras = Settings::get().scanFolderForRole(folder, kind, *r.role);
                extra += (int)r.extras.size();
                fill(r, Settings::get().selection(kind, r.role->key));
            }
            changed = true;
            uiSetText(status, std::to_string(hits) + " known model(s) selected, " + std::to_string(extra) + " candidate file(s) added to the lists");
        } else if (id == IDOK) {
            for (auto& r : rows) {
                int s = (int)SendMessageW(r.combo, CB_GETCURSEL, 0, 0);
                std::string v = s >= 0 && s < (int)r.values.size() ? r.values[s] : "";
                if (v != Settings::get().selection(kind, r.role->key)) { Settings::get().setSelection(kind, r.role->key, v); changed = true; }
            }
            close();
        } else if (id == IDCANCEL) close();
    }
};
}  // namespace

bool showModelSettings(HWND parent, Kind k) {
    SettingsDlg d; d.kind = k;
    runModal(d, parent, std::string(kindTitle(k)) + " - model settings", 640, 300);
    return d.changed;
}

// =============================================================== downloads
namespace {
// everything missing is pre-ticked, but one chat model is enough: the 35B on PCs with the memory for it, the 4B otherwise
bool preTick(const CatEntry& e) {
    if (e.kind != Kind::LLM) return true;
    const std::string have = Settings::get().resolvedSelection(Kind::LLM, "model");
    if (!have.empty() && sys::exists(have)) return false;
    if (e.id != "llm-qwen4-35b" && e.id != "llm-qwen3-4b") return true;
    return (totalRamMB() >= 60000) == (e.id == "llm-qwen4-35b");
}

struct DownloadDlg : Modal {
    bool first = false, cudaOnly = false, any = false, running = false, filling = false;
    bool wantCuda = false, cudaActive = false;           // the optional CUDA row: queued after the models, then running
    std::vector<CatEntry> cat;
    HWND list = nullptr, bar = nullptr, status = nullptr, go = nullptr, skip = nullptr, search = nullptr;
    Downloader dl;

    void updateTotal() {                                  // "5 files selected, 75 GB to download"
        if (!status || running || filling) return;
        unsigned long long need = 0; int n = 0;
        for (size_t i = 0; i < cat.size(); i++) if (ListView_GetCheckState(list, (int)i) && cat[i].downloadable()) { need += cat[i].approxBytes; n++; }
        if (ListView_GetCheckState(list, (int)cat.size()) && !cudaLibsInstalled()) { need += kCudaLibsBytes; n++; }
        uiSetText(status, n ? std::to_string(n) + " selected, " + sys::humanSize(need) + " to download. Untick what you do not need." : "Nothing to download.");
    }
    void refreshRows() {
        filling = true;
        ListView_DeleteAllItems(list);
        for (size_t i = 0; i < cat.size(); i++) {
            LVITEMW it = {}; it.mask = LVIF_TEXT; it.iItem = (int)i;
            std::wstring w = sys::widen(cat[i].label); it.pszText = &w[0];
            ListView_InsertItem(list, &it);
            std::wstring k = sys::widen(kindTitle(cat[i].kind)); ListView_SetItemText(list, (int)i, 1, &k[0]);
            std::wstring s = sys::widen(sys::humanSize(cat[i].approxBytes)); ListView_SetItemText(list, (int)i, 2, &s[0]);
            std::string loc = catalogLocation(cat[i]);
            bool inst = !loc.empty();
            bool inModels = inst && loc.size() >= sys::modelsDir().size() && _strnicmp(loc.c_str(), sys::modelsDir().c_str(), sys::modelsDir().size()) == 0;
            std::wstring st = inst ? (inModels ? L"installed" : L"found") : (cat[i].downloadable() ? L"missing" : L"manual");
            ListView_SetItemText(list, (int)i, 3, &st[0]);
            ListView_SetCheckState(list, (int)i, !inst && !cudaOnly && cat[i].downloadable() && preTick(cat[i]));
        }
        {   // last row: the optional CUDA runtime (from github.com/ggml-org/llama.cpp), not a model
            int i = (int)cat.size(); bool inst = cudaLibsInstalled();
            LVITEMW it = {}; it.mask = LVIF_TEXT; it.iItem = i;
            std::wstring w = L"CUDA libraries (NVIDIA GPU: faster, larger images)"; it.pszText = &w[0];
            ListView_InsertItem(list, &it);
            std::wstring k = L"GPU", s = sys::widen(sys::humanSize(kCudaLibsBytes)), st = inst ? L"installed" : L"missing";
            ListView_SetItemText(list, i, 1, &k[0]); ListView_SetItemText(list, i, 2, &s[0]); ListView_SetItemText(list, i, 3, &st[0]);
            ListView_SetCheckState(list, i, !inst && nvidiaGpuPresent());
        }
        filling = false;
    }
    void onNotify(const NMHDR* n) override { if (n->hwndFrom == list && n->code == LVN_ITEMCHANGED) updateTotal(); }
    void startCuda() {
        cudaActive = true; wantCuda = false;
        CudaInstaller::get().start();
    }
    void finishAll(const std::string& msg) {
        running = false; cudaActive = false; wantCuda = false;
        uiSetText(status, msg);
        uiSetText(go, "Download selected"); EnableWindow(go, TRUE); EnableWindow(search, TRUE); uiSetText(skip, "Close");
        refreshRows();
        Settings::get().autoSelect();
    }
    void onCreate() override {
        cat = loadCatalog();
        int W = 700;
        uiPlace(uiMake(hwnd, L"STATIC",
            cudaOnly ? "The CUDA libraries belong to an older version of the app. Press \"Download selected\" to get the matching ones." :
            first ? "Welcome. Everything this PC needs is ticked: press \"Download and set up\" once. Or skip this and select your own files in each tab's [Settings]."
                  : "Models available for download. They are saved to the models folder next to the program.", SS_LEFT), 14, 12, W - 28, 36);
        list = uiMake(hwnd, WC_LISTVIEWW, "", LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | WS_TABSTOP, 10, WS_EX_CLIENTEDGE);
        ListView_SetExtendedListViewStyle(list, LVS_EX_CHECKBOXES | LVS_EX_FULLROWSELECT);
        const wchar_t* cols[] = {L"Model", L"Tab", L"Size", L"State"}; int cw[] = {300, 150, 90, 100};
        for (int i = 0; i < 4; i++) { LVCOLUMNW c = {}; c.mask = LVCF_TEXT | LVCF_WIDTH; c.pszText = (LPWSTR)cols[i]; c.cx = cw[i]; ListView_InsertColumn(list, i, &c); }
        uiPlace(list, 14, 54, W - 28, 292);
        refreshRows();
        status = uiMake(hwnd, L"STATIC", "", SS_LEFT | SS_ENDELLIPSIS);
        uiPlace(status, 14, 356, W - 28, 18);
        updateTotal();
        bar = uiMake(hwnd, PROGRESS_CLASSW, "", PBS_SMOOTH);
        SendMessageW(bar, PBM_SETRANGE32, 0, 1000);
        uiPlace(bar, 14, 378, W - 28, 20);
        go = uiMake(hwnd, L"BUTTON", first ? "Download and set up" : "Download selected", BS_DEFPUSHBUTTON | WS_TABSTOP, 1);
        skip = uiMake(hwnd, L"BUTTON", first ? "Skip" : "Close", BS_PUSHBUTTON | WS_TABSTOP, 2);
        uiPlace(go, W - 290, 410, 160, 28); uiPlace(skip, W - 120, 410, 106, 28);
        search = uiMake(hwnd, L"BUTTON", "SEARCH IN FOLDER", BS_PUSHBUTTON | WS_TABSTOP, 3);
        uiPlace(search, 14, 410, 170, 28);
        SetTimer(hwnd, 1, 200, nullptr);
    }
    void onCommand(int id, int) override {
        if (id == 1 && !running) {
            std::vector<CatEntry> pick;
            for (size_t i = 0; i < cat.size(); i++) if (ListView_GetCheckState(list, (int)i) && cat[i].downloadable()) pick.push_back(cat[i]);
            bool cuda = ListView_GetCheckState(list, (int)cat.size()) && !cudaLibsInstalled();
            if (pick.empty() && !cuda) { uiSetText(status, "Nothing downloadable is checked."); return; }
            {   // enough room on the drive of the models folder? (a half-finished 30 GB download is a bad way to find out)
                unsigned long long need = 0; for (auto& e : pick) need += e.approxBytes;
                if (cuda) need += 2 * kCudaLibsBytes;     // the archives and what they unpack to
                sys::makeDirs(sys::modelsDir());
                ULARGE_INTEGER freeB = {}, totB = {}, anyB = {};
                if (GetDiskFreeSpaceExW(sys::widen(sys::modelsDir()).c_str(), &freeB, &totB, &anyB) && freeB.QuadPart < need + (1ull << 30)) {
                    uiSetText(status, "Not enough free disk space: " + sys::humanSize(need) + " needed, " + sys::humanSize(freeB.QuadPart) + " free. Uncheck some models.");
                    return;
                }
            }
            running = true; any = true; wantCuda = cuda; cudaActive = false;
            uiSetText(go, "Working..."); EnableWindow(go, FALSE); EnableWindow(search, FALSE); uiSetText(skip, "Cancel");
            if (!pick.empty()) dl.start(pick); else startCuda();
        } else if (id == 3 && !running) {
            std::string folder;
            if (!pickFolder(hwnd, folder, L"Select a folder to search for models (subfolders are included)")) return;
            uiSetText(status, "Searching " + folder + " ...");
            UpdateWindow(hwnd);
            int hits = scanFolderForCatalog(folder, cat);
            any = any || hits > 0;
            refreshRows();
            uiSetText(status, "Found " + std::to_string(hits) + " of " + std::to_string(cat.size()) + " models; they are selected for their tabs.");
        } else if (id == 2) {
            if (running && cudaActive) close();                 // the CUDA download carries on in the background; Model settings shows its state
            else if (running) { dl.st.cancel = true; wantCuda = false; uiSetText(status, "Cancelling..."); }
            else close();
        }
    }
    void onTimer() override {
        if (!running) return;
        if (cudaActive) {                                   // the CUDA libraries are downloading / unpacking
            CudaInstaller& ci = CudaInstaller::get();
            SendMessageW(bar, PBM_SETPOS, (WPARAM)(ci.progress() * 1000), 0);
            if (ci.running()) { uiSetText(status, ci.status()); return; }
            bool ok = ci.done();
            finishAll(ci.status());
            if (ok && MessageBoxW(hwnd, L"The CUDA libraries are installed.\n\nRestart the app now to start using them?", L"Dopplers Bakery", MB_YESNO | MB_ICONQUESTION) == IDYES) restartApp(hwnd);
            return;
        }
        auto& st = dl.st;
        unsigned long long d = st.doneBytes, t = st.totalBytes;
        SendMessageW(bar, PBM_SETPOS, t ? (WPARAM)(d * 1000 / t) : 0, 0);
        std::string cur; int idx, cnt;
        { std::lock_guard<std::mutex> g(st.m); cur = st.current; idx = st.fileIndex; cnt = st.fileCount; }
        if (!st.finished) {
            uiSetText(status, "(" + std::to_string(idx) + "/" + std::to_string(cnt) + ") " + cur + "   " + sys::humanSize(d) + " / " + sys::humanSize(t));
        } else {
            dl.join();
            std::string err; { std::lock_guard<std::mutex> g(st.m); err = st.error; }
            if (st.ok && wantCuda) { SendMessageW(bar, PBM_SETPOS, 0, 0); startCuda(); return; }      // models done: now the CUDA libraries
            if (st.ok) SendMessageW(bar, PBM_SETPOS, 1000, 0);
            finishAll(st.ok ? "Done." : (err.empty() ? "Cancelled (partial files are kept and resume next time)." : "Failed: " + err));
        }
    }
    bool onClose() override {
        if (running && !cudaActive) { dl.st.cancel = true; wantCuda = false; uiSetText(status, "Cancelling... close again when it stops."); return false; }
        return true;
    }
};
}  // namespace

bool showDownloadDialog(HWND parent, bool firstLaunch, bool cudaOnly) {
    DownloadDlg d; d.first = firstLaunch; d.cudaOnly = cudaOnly;
    runModal(d, parent, firstLaunch ? "Welcome - download models" : "Download models", 700, 454);
    return d.any;
}

// =============================================================== number input
namespace {
struct NumDlg : Modal {
    std::string prompt; int initial = 0, lo = 0, hi = 0, value = 0; bool ok = false;
    HWND edit = nullptr;
    void onCreate() override {
        const int W = 380;
        uiPlace(uiMake(hwnd, L"STATIC", prompt, SS_LEFT), 14, 12, W - 28, 52);
        edit = uiMake(hwnd, L"EDIT", std::to_string(initial), ES_AUTOHSCROLL | ES_NUMBER | WS_TABSTOP, 10, WS_EX_CLIENTEDGE);
        uiPlace(edit, 14, 68, 120, 26);
        uiPlace(uiMake(hwnd, L"BUTTON", "OK", BS_DEFPUSHBUTTON | WS_TABSTOP, IDOK), W - 200, 108, 90, 28);
        uiPlace(uiMake(hwnd, L"BUTTON", "Cancel", BS_PUSHBUTTON | WS_TABSTOP, IDCANCEL), W - 104, 108, 90, 28);
        SetFocus(edit); SendMessageW(edit, EM_SETSEL, 0, -1);
    }
    void onCommand(int id, int) override {
        if (id == IDOK) {
            int v = atoi(uiText(edit).c_str());
            if (v < lo || v > hi) { MessageBoxW(hwnd, sys::widen("Enter a number from " + std::to_string(lo) + " to " + std::to_string(hi) + ".").c_str(), L"Dopplers Bakery", MB_OK | MB_ICONINFORMATION); return; }
            value = v; ok = true; close();
        } else if (id == IDCANCEL) close();
    }
};
}  // namespace

bool askNumber(HWND parent, const std::string& title, const std::string& prompt, int initial, int lo, int hi, int& out) {
    NumDlg d; d.prompt = prompt; d.initial = std::min(std::max(initial, lo), hi); d.lo = lo; d.hi = hi;
    runModal(d, parent, title, 380, 150);
    if (d.ok) out = d.value;
    return d.ok;
}


// =============================================================== extend a video
namespace {
struct ExtendDlg : Modal {
    std::string clipName, samePrompt, newPrompt; double clipSeconds = 0; int proposed = 4, maxSec = 60, seconds = 0; bool useNew = false, ok = false;
    HWND edit = nullptr, rSame = nullptr, rNew = nullptr, box = nullptr, shown = nullptr;
    enum { ID_SAME = 20, ID_NEW = 21 };
    void onCreate() override {
        const int W = 560;
        char b[300]; snprintf(b, sizeof b, "Extend %s (%.1f s long). The last frame of the clip starts the new part, which is appended to it; the result is saved as a new video.", clipName.c_str(), clipSeconds);
        uiPlace(uiMake(hwnd, L"STATIC", b, SS_LEFT), 14, 12, W - 28, 36);
        uiPlace(uiMake(hwnd, L"STATIC", "Seconds to add (the app proposes the length of the clip, at most 10 s):", SS_LEFT), 14, 56, W - 28, 18);
        edit = uiMake(hwnd, L"EDIT", std::to_string(proposed), ES_AUTOHSCROLL | ES_NUMBER | WS_TABSTOP, 10, WS_EX_CLIENTEDGE);
        uiPlace(edit, 14, 78, 90, 26);
        rSame = uiMake(hwnd, L"BUTTON", "Use the same prompt", BS_AUTORADIOBUTTON | WS_GROUP | WS_TABSTOP, ID_SAME);
        rNew = uiMake(hwnd, L"BUTTON", "Use a new prompt", BS_AUTORADIOBUTTON | WS_TABSTOP, ID_NEW);
        uiPlace(rSame, 14, 116, 240, 22); uiPlace(rNew, 270, 116, 240, 22);
        SendMessageW(rSame, BM_SETCHECK, BST_CHECKED, 0);
        shown = uiMake(hwnd, L"EDIT", samePrompt, ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL, 11, WS_EX_CLIENTEDGE);   // the prompt that will be used again
        std::string n; for (size_t i = 0; i < samePrompt.size(); i++) { if (samePrompt[i] == '\n' && (i == 0 || samePrompt[i - 1] != '\r')) n += '\r'; n += samePrompt[i]; }
        uiSetText(shown, n);
        uiPlace(shown, 14, 144, W - 28, 130);
        box = uiMake(hwnd, L"EDIT", "", ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN | WS_VSCROLL | WS_TABSTOP, 12, WS_EX_CLIENTEDGE);
        uiPlace(box, 14, 144, W - 28, 130);
        ShowWindow(box, SW_HIDE);
        uiPlace(uiMake(hwnd, L"BUTTON", "Extend", BS_DEFPUSHBUTTON | WS_TABSTOP, IDOK), W - 200, 288, 90, 28);
        uiPlace(uiMake(hwnd, L"BUTTON", "Cancel", BS_PUSHBUTTON | WS_TABSTOP, IDCANCEL), W - 104, 288, 90, 28);
        SetFocus(edit); SendMessageW(edit, EM_SETSEL, 0, -1);
    }
    void onCommand(int id, int) override {
        if (id == ID_SAME || id == ID_NEW) {
            const bool n = id == ID_NEW;
            ShowWindow(shown, n ? SW_HIDE : SW_SHOW); ShowWindow(box, n ? SW_SHOW : SW_HIDE);
            if (n) SetFocus(box);
        } else if (id == IDOK) {
            const int v = atoi(uiText(edit).c_str());
            if (v < 1 || v > maxSec) { MessageBoxW(hwnd, sys::widen("Enter a number of seconds from 1 to " + std::to_string(maxSec) + ".").c_str(), L"Dopplers Bakery", MB_OK | MB_ICONINFORMATION); return; }
            useNew = SendMessageW(rNew, BM_GETCHECK, 0, 0) == BST_CHECKED;
            std::string t = uiText(box); std::string c; for (size_t i = 0; i < t.size(); i++) { if (t[i] == '\r' && i + 1 < t.size() && t[i + 1] == '\n') continue; c += t[i]; }
            if (useNew && c.find_first_not_of(" \r\n\t") == std::string::npos) { MessageBoxW(hwnd, L"Type the new prompt, or choose \"Use the same prompt\".", L"Dopplers Bakery", MB_OK | MB_ICONINFORMATION); return; }
            seconds = v; newPrompt = c; ok = true; close();
        } else if (id == IDCANCEL) close();
    }
};
}  // namespace

bool askExtendClip(HWND parent, const std::string& clipName, double clipSeconds, int proposed, int maxSeconds, const std::string& samePrompt, int& seconds, bool& useNew, std::string& newPrompt) {
    ExtendDlg d; d.clipName = clipName; d.clipSeconds = clipSeconds; d.proposed = std::min(std::max(proposed, 1), maxSeconds); d.maxSec = maxSeconds; d.samePrompt = samePrompt;
    runModal(d, parent, "Extend the video", 560, 330);
    if (d.ok) { seconds = d.seconds; useNew = d.useNew; newPrompt = d.newPrompt; }
    return d.ok;
}
