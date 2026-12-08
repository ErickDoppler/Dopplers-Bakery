#include "ui/webview.h"
#include <objbase.h>
#include <shellapi.h>
#include "WebView2.h"
#include "util/crashlog.h"
#include "util/sys.h"

namespace {
// interface ids from WebView2.h (MinGW has no __uuidof for them)
const IID kEnvDone = {0x4e8a3389, 0xc9d8, 0x4bd2, {0xb6, 0xb5, 0x12, 0x4f, 0xee, 0x6c, 0xc1, 0x4d}};
const IID kCtlDone = {0x6c4819f3, 0xc9b7, 0x4260, {0x81, 0x27, 0xc9, 0xf5, 0xbd, 0xe7, 0xf6, 0x8c}};
const IID kNavStart = {0x9adbe429, 0xf36d, 0x432b, {0x9d, 0xdc, 0xf8, 0x88, 0x1f, 0xbd, 0x76, 0xe3}};
const IID kNewWin = {0xd4c185fe, 0xc81c, 0x4989, {0x97, 0xaf, 0x2d, 0x3f, 0xa7, 0xab, 0x56, 0x51}};

HWND g_host = nullptr;
ICoreWebView2Controller* g_ctl = nullptr;
ICoreWebView2* g_view = nullptr;
std::wstring g_url, g_origin;
bool g_wantVisible = false;
std::function<void(bool)> g_done;

template <class I> class Handler : public I {
public:
    explicit Handler(const IID& iid) : iid_(iid) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, iid_)) { *out = static_cast<I*>(this); AddRef(); return S_OK; }
        *out = nullptr; return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return InterlockedIncrement(&refs_); }
    ULONG STDMETHODCALLTYPE Release() override { LONG n = InterlockedDecrement(&refs_); if (!n) delete this; return n; }
    virtual ~Handler() {}
private:
    IID iid_; LONG refs_ = 1;
};

std::wstring originOf(const std::wstring& url) {
    const size_t s = url.find(L"://"); if (s == std::wstring::npos) return url;
    const size_t p = url.find(L'/', s + 3);
    return p == std::wstring::npos ? url : url.substr(0, p);
}
bool ours(const wchar_t* uri) {
    return uri && (wcsncmp(uri, (g_origin + L"/").c_str(), g_origin.size() + 1) == 0 || g_origin == uri);
}
// other web links leave the app and open in the default browser
void openOutside(const wchar_t* uri) {
    if (uri && (wcsncmp(uri, L"https://", 8) == 0 || wcsncmp(uri, L"http://", 7) == 0))
        ShellExecuteW(g_host, L"open", uri, nullptr, nullptr, SW_SHOWNORMAL);
}

struct NavStarting : Handler<ICoreWebView2NavigationStartingEventHandler> {
    NavStarting() : Handler(kNavStart) {}
    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* a) override {
        LPWSTR uri = nullptr; a->get_Uri(&uri);
        if (!ours(uri)) { a->put_Cancel(TRUE); openOutside(uri); }
        CoTaskMemFree(uri); return S_OK;
    }
};
struct NewWindow : Handler<ICoreWebView2NewWindowRequestedEventHandler> {
    NewWindow() : Handler(kNewWin) {}
    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* a) override {
        LPWSTR uri = nullptr; a->get_Uri(&uri);
        a->put_Handled(TRUE);
        if (!ours(uri)) openOutside(uri);
        CoTaskMemFree(uri); return S_OK;
    }
};

void finish(bool ok) { if (g_done) { auto d = g_done; g_done = nullptr; d(ok); } }

struct ControllerDone : Handler<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler> {
    ControllerDone() : Handler(kCtlDone) {}
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr, ICoreWebView2Controller* c) override {
        if (FAILED(hr) || !c) { logLine("webview: no controller, error " + std::to_string((unsigned long)hr)); finish(false); return S_OK; }
        g_ctl = c; c->AddRef();
        c->get_CoreWebView2(&g_view);
        EventRegistrationToken t;
        auto* nav = new NavStarting(); g_view->add_NavigationStarting(nav, &t); nav->Release();
        auto* nw = new NewWindow(); g_view->add_NewWindowRequested(nw, &t); nw->Release();
        ICoreWebView2Settings* s = nullptr;
        if (SUCCEEDED(g_view->get_Settings(&s)) && s) { s->put_IsStatusBarEnabled(FALSE); s->put_AreDevToolsEnabled(FALSE); s->Release(); }
        webViewFit();
        g_view->Navigate(g_url.c_str());
        c->put_IsVisible(g_wantVisible);
        if (g_wantVisible) c->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        finish(true);
        return S_OK;
    }
};
struct EnvironmentDone : Handler<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler> {
    EnvironmentDone() : Handler(kEnvDone) {}
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr, ICoreWebView2Environment* env) override {
        if (FAILED(hr) || !env) { logLine("webview: no environment, error " + std::to_string((unsigned long)hr)); finish(false); return S_OK; }
        auto* done = new ControllerDone();
        env->CreateCoreWebView2Controller(g_host, done);
        done->Release();
        return S_OK;
    }
};
}  // namespace

void webViewStart(HWND host, const std::wstring& url, const std::wstring& profileDir, std::function<void(bool)> done) {
    g_host = host; g_url = url; g_origin = originOf(url); g_done = done;
    using CreateEnv = HRESULT(STDAPICALLTYPE*)(PCWSTR, PCWSTR, ICoreWebView2EnvironmentOptions*,
                                               ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler*);
    HMODULE loader = LoadLibraryW(sys::widen(sys::join(sys::exeDir(), "WebView2Loader.dll")).c_str());
    CreateEnv create = loader ? (CreateEnv)(void*)GetProcAddress(loader, "CreateCoreWebView2EnvironmentWithOptions") : nullptr;
    if (!create) { logLine("webview: WebView2Loader.dll is missing"); finish(false); return; }
    auto* env = new EnvironmentDone();
    const HRESULT hr = create(nullptr, profileDir.c_str(), nullptr, env);
    env->Release();
    if (FAILED(hr)) { logLine("webview: the runtime did not start, error " + std::to_string((unsigned long)hr)); finish(false); }
}
void webViewNavigate(const std::wstring& url) { g_url = url; g_origin = originOf(url); if (g_view) g_view->Navigate(url.c_str()); }
void webViewFit() { if (g_ctl) { RECT r; GetClientRect(g_host, &r); g_ctl->put_Bounds(r); } }
void webViewVisible(bool on) { g_wantVisible = on; if (g_ctl) { g_ctl->put_IsVisible(on); if (on) webViewFit(); } }
void webViewFocus() { if (g_ctl) g_ctl->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC); }
void webViewMoved() { if (g_ctl) g_ctl->NotifyParentWindowPositionChanged(); }
void webViewRun(const wchar_t* script) { if (g_view) g_view->ExecuteScript(script, nullptr); }
void webViewClose() {
    g_done = nullptr;
    if (g_ctl) { g_ctl->Close(); g_ctl->Release(); g_ctl = nullptr; }
    if (g_view) { g_view->Release(); g_view = nullptr; }
}
