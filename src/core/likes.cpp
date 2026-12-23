#include "core/likes.h"
#include <set>
#include "util/sys.h"

namespace likes {
namespace {
const char* kList = "liked.txt";

// relative to output\, '/' separators, lower case: the same file however its path was written
std::string key(const std::string& path) {
    auto norm = [](std::string s) {
        std::wstring w = sys::widen(s);
        for (auto& c : w) c = c == L'\\' ? L'/' : (wchar_t)towlower(c);
        return sys::narrow(w);
    };
    const std::string p = norm(path), root = norm(sys::outputDir()) + "/";
    return p.compare(0, root.size(), root) == 0 ? p.substr(root.size()) : p;
}
std::string stem(const std::string& k) {
    const size_t dot = k.find_last_of('.'), slash = k.find_last_of('/');
    return dot == std::string::npos || (slash != std::string::npos && dot < slash) ? k : k.substr(0, dot);
}
std::set<std::string>& all() {
    static std::set<std::string> s = [] {
        std::set<std::string> r; std::string data, line;
        sys::readFile(sys::join(sys::outputDir(), kList), data);
        for (char c : data + "\n") { if (c == '\n') { if (!line.empty()) r.insert(line); line.clear(); } else if (c != '\r') line += c; }
        return r;
    }();
    return s;
}
}  // namespace

bool isLiked(const std::string& path) { return !path.empty() && all().count(key(path)) != 0; }

void setLiked(const std::string& path, bool liked) {
    if (path.empty()) return;
    if (liked) all().insert(key(path)); else all().erase(key(path));
    std::string data;
    for (auto& k : all()) data += k + "\n";
    sys::makeDirs(sys::outputDir());
    sys::writeFile(sys::join(sys::outputDir(), kList), data);
}

std::vector<std::string> prunable(const std::vector<std::string>& listed) {
    std::set<std::string> kept, seen;
    for (auto& k : all()) kept.insert(stem(k));
    std::vector<std::string> out;
    auto add = [&](const std::string& f) { if (sys::exists(f) && !kept.count(stem(key(f))) && seen.insert(key(f)).second) out.push_back(f); };
    for (auto& f : listed) {
        if (f.empty()) continue;
        add(f);
        add(stem(f) + ".txt");
    }
    return out;
}
}  // namespace likes
