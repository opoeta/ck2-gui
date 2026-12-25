#include "lang.h"

#include <regex>
#include <unordered_map>

#include "engine.h"

namespace ck {

// {English, Brazilian Portuguese}. Vocabulary of the app: key = recortar, hint = dica,
// frame = quadro, matte = máscara.
static const std::unordered_map<std::string, const char*>& ptBR() {
    static const auto* t = new std::unordered_map<std::string, const char*>{
#include "lang_pt_BR.inc"
    };
    return *t;
}

HostText& hostText() {
    static HostText h;
    return h;
}

const std::string& language() {
    static const std::string code = [] {
        std::string s = getEnv("CK2_OFX_LANGUAGE");  // for tests
        if (!s.empty()) return s;
        std::smatch m;
        static const std::regex re("\"language\"\\s*:\\s*\"([A-Za-z_]+)\"");
        if (readText(joinPath(homeDir(), ".ck2-gui/cli.json"), s) && std::regex_search(s, m, re)) return m[1].str();
        return std::string("en");
    }();
    return code;
}

const char* tr(const char* english) {
    if (language() != "pt_BR") return english;
    auto it = ptBR().find(english);
    return it == ptBR().end() ? english : it->second;
}

std::string trf(const char* english, std::initializer_list<std::pair<const char*, std::string>> values) {
    const std::string s = tr(english);
    std::string out;
    for (size_t i = 0; i < s.size();) {
        size_t end = s[i] == '{' ? s.find('}', i) : std::string::npos;
        if (end == std::string::npos) {
            out += s[i++];
            continue;
        }
        const std::string name = s.substr(i + 1, end - i - 1);
        if (name == "host") out += hostText().app;
        else if (name == "panel") out += tr(hostText().nuke ? "Properties panel" : "Inspector");
        else
            for (auto& [k, v] : values)
                if (name == k) out += v;
        i = end + 1;
    }
    return out;
}

std::string validUtf8(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        size_t n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
        bool ok = n > 0 && i + n <= s.size();
        for (size_t k = 1; ok && k < n; ++k) ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (ok) out.append(s, i, n);
        else out += '?';
        i += ok ? n : 1;
    }
    return out;
}

}  // namespace ck
