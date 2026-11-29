#include "util.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace ml {

size_t peak_host_memory_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.PeakWorkingSetSize;
    return 0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#if defined(__APPLE__)
    return static_cast<size_t>(ru.ru_maxrss);
#else
    return static_cast<size_t>(ru.ru_maxrss) * 1024;
#endif
#endif
}

std::string json_escape(const std::string& s) {
    std::string r;
    const char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        if (c < 0x20) {
            r += "\\u00";
            r.push_back(hex[c >> 4]);
            r.push_back(hex[c & 0xf]);
        } else {
            if (c == '"' || c == '\\') r.push_back('\\');
            r.push_back(static_cast<char>(c));
        }
    }
    return r;
}

}  // namespace ml
