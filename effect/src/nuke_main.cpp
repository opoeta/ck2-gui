#include "nuke_main.h"

#include <map>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ck {

static std::mutex& queueMu() { static auto* m = new std::mutex; return *m; }
static std::map<long long, std::function<void()>>& queue() {
    static auto* q = new std::map<long long, std::function<void()>>;
    return *q;
}

// Called by Python on the main thread.
extern "C" { static void runQueued(long long id) {
    std::function<void()> f;
    {
        std::lock_guard<std::mutex> lock(queueMu());
        auto it = queue().find(id);
        if (it == queue().end()) return;
        f = std::move(it->second);
        queue().erase(it);
    }
    f();
} }

static void* pythonSymbol(const char* name) {
#ifdef _WIN32
    static HMODULE lib = [] {
        HMODULE h = nullptr;
        for (int v = 7; !h && v < 40; ++v) h = GetModuleHandleA(("python3" + std::to_string(v) + ".dll").c_str());
        return h;
    }();
    return lib ? (void*)GetProcAddress(lib, name) : nullptr;
#else
    return dlsym(RTLD_DEFAULT, name);
#endif
}

bool onNukeMainThread(std::function<void()> f) {
    auto ready = (int (*)())pythonSymbol("Py_IsInitialized");
    auto lock = (int (*)())pythonSymbol("PyGILState_Ensure");
    auto unlock = (void (*)(int))pythonSymbol("PyGILState_Release");
    auto run = (int (*)(const char*, void*))pythonSymbol("PyRun_SimpleStringFlags");
    if (!ready || !lock || !unlock || !run || !ready()) return false;
    static long long next = 0;
    long long id;
    {
        std::lock_guard<std::mutex> l(queueMu());
        id = ++next;
        queue()[id] = std::move(f);
    }
    // One expression: leaves no names behind in the user's __main__.
    const std::string call = "c.CFUNCTYPE(None, c.c_longlong)(" + std::to_string((unsigned long long)(void*)&runQueued) + ")";
    const std::string code = "(lambda c, n: n.executeInMainThread(" + call + ", (" + std::to_string(id) + ",)) if n.GUI else " +
                             call + "(" + std::to_string(id) + "))(__import__('ctypes'), __import__('nuke'))\n";
    const int gil = lock();
    const bool ok = run(code.c_str(), nullptr) == 0;
    unlock(gil);
    if (!ok) {
        std::lock_guard<std::mutex> l(queueMu());
        queue().erase(id);
    }
    return ok;
}

}  // namespace ck
