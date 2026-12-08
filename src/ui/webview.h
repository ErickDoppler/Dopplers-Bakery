// A WebView2 view of the app's own web page inside a child window (the Chat tab). Same approach as Dopplers LLM Play.
// WebView2Loader.dll sits next to the exe; the runtime itself is part of Windows 11 and of Windows 10 with Edge.
#pragma once
#include <windows.h>
#include <functional>
#include <string>

// Starts filling `host` with the page at `url`. `done(false)` is called when WebView2 is not usable on this PC
// (it may be called before this function returns). Only one view exists.
void webViewStart(HWND host, const std::wstring& url, const std::wstring& profileDir, std::function<void(bool)> done);
void webViewNavigate(const std::wstring& url);
void webViewFit();                      // follow the host window's size
void webViewVisible(bool on);
void webViewFocus();
void webViewMoved();
void webViewRun(const wchar_t* script);
void webViewClose();
