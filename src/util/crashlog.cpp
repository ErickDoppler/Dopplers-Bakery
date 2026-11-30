#include "util/crashlog.h"
#include <windows.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <mutex>
#include "ggml.h"
#include "util/sys.h"

namespace {
std::mutex g_m;
std::string g_context;
std::string logPath() { return sys::join(sys::exeDir(), "bakery.log"); }
std::string markerPath() { return sys::join(sys::exeDir(), "crash_guard.txt"); }
std::string strikePath() { return sys::join(sys::exeDir(), "crash_strikes.txt"); }   // exists after one unexplained cut-off
const char* kCrashed = "\ncrashed";

// written into the marker by whatever still runs while the app goes down
void markCrashed() {
    std::string what;
    if (sys::readFile(markerPath(), what) && what.find(kCrashed) == std::string::npos) sys::writeFile(markerPath(), what + kCrashed);
}

// the marker is older than the running Windows: the PC crashed, hung or lost power during the job
bool pcWentDownSince(const std::string& file) {
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(sys::widen(file).c_str(), GetFileExInfoStandard, &d)) return false;
    FILETIME now; GetSystemTimeAsFileTime(&now);
    auto ticks = [](const FILETIME& t) { return ((unsigned long long)t.dwHighDateTime << 32) | t.dwLowDateTime; };
    const unsigned long long boot = ticks(now) - GetTickCount64() * 10000ull;
    return ticks(d.ftLastWriteTime) < boot;
}

void appendRaw(const std::string& line) {
    std::lock_guard<std::mutex> g(g_m);
    std::string p = logPath();
    if (sys::fileSize(p) > (1u << 20)) { MoveFileExW(sys::widen(p).c_str(), sys::widen(p + ".old").c_str(), MOVEFILE_REPLACE_EXISTING); }
    FILE* f = _wfopen(sys::widen(p).c_str(), L"ab");
    if (!f) return;
    time_t t = time(nullptr); tm tmv; localtime_s(&tmv, &t);
    char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S ", &tmv);
    fputs(ts, f); fputs(line.c_str(), f); if (line.empty() || line.back() != '\n') fputc('\n', f);
    fclose(f);
}

void report(const std::string& title, const std::string& detail) {
    markCrashed();                                   // first: the message box below may be closed by force
    appendRaw(title + ": " + detail + " | doing: " + g_context);
    std::string msg = title + "\n\n" + detail + (g_context.empty() ? "" : "\n\nWhat was running: " + g_context) +
                      "\n\nThe details are in bakery.log next to the program. Start the app again; if it keeps happening, choose Backend = CPU on the Image tab.";
    MessageBoxW(nullptr, sys::widen(msg).c_str(), L"Dopplers Bakery stopped", MB_OK | MB_ICONERROR | MB_TOPMOST | MB_SETFOREGROUND);
}

void onAbort(const char* message) { report("The AI engine stopped", message ? message : "(no message)"); }

LONG WINAPI onException(EXCEPTION_POINTERS* ep) {
    char b[160];
    snprintf(b, sizeof b, "exception 0x%08lX at %p", ep->ExceptionRecord->ExceptionCode, ep->ExceptionRecord->ExceptionAddress);
    report("The app crashed", b);
    return EXCEPTION_EXECUTE_HANDLER;
}
}  // namespace

void logLine(const std::string& text) { appendRaw(text); }

void crashContext(const std::string& what) { std::lock_guard<std::mutex> g(g_m); g_context = what; }

void crashLogInstall() {
    ggml_set_abort_callback(onAbort);
    ggml_log_set([](ggml_log_level level, const char* text, void*) { if (level >= GGML_LOG_LEVEL_WARN && text) appendRaw(std::string("[ggml] ") + text); }, nullptr);
    SetUnhandledExceptionFilter(onException);
    // ends that pass the filter above: an error nothing caught, and abort()
    std::set_terminate([] { markCrashed(); appendRaw("ended by an unhandled error | doing: " + g_context); std::_Exit(3); });
    signal(SIGABRT, [](int) { markCrashed(); });
    appendRaw("---- started");
}

void crashGuardBegin(const std::string& what) { sys::writeFile(markerPath(), what); }
void crashGuardEnd() {
    DeleteFileW(sys::widen(markerPath()).c_str());
    DeleteFileW(sys::widen(strikePath()).c_str());   // the job came to its end: earlier cut-offs do not count any more
}
bool crashGuardRecover(std::string& what) {
    if (!sys::readFile(markerPath(), what)) return false;
    const size_t k = what.find(kCrashed);
    const bool crashed = k != std::string::npos, rebooted = pcWentDownSince(markerPath()), again = sys::exists(strikePath());
    if (crashed) what.erase(k);
    DeleteFileW(sys::widen(markerPath()).c_str());
    if (!crashed && !rebooted && !again) {
        sys::writeFile(strikePath(), what);
        appendRaw("previous run was cut off inside: " + what + " | no crash seen, the graphics card stays in use (a second time in a row switches to safe mode)");
        return false;
    }
    DeleteFileW(sys::widen(strikePath()).c_str());
    appendRaw("previous run died inside: " + what + (crashed ? " (crash)" : rebooted ? " (the PC went down)" : " (cut off twice in a row)") + ": safe mode");
    return true;
}
