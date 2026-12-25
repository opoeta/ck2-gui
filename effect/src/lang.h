// Panel language and program name. The English text in the code is the key (like the CorridorKey
// app); lang.cpp holds the translations. A missing one shows in English. No OFX types here.
#pragma once

#include <initializer_list>
#include <string>
#include <utility>

namespace ck {

// The program the plugin runs in; detectHost() fills it in.
struct HostText {
    std::string app = "Resolve";  // {host} in texts
    bool nuke = false;
};
HostText& hostText();

// Follows "language" in ~/.ck2-gui/cli.json, which the app writes. Read once: panels are built at start.
const std::string& language();
const char* tr(const char* english);
// tr() with {name} replaced; {host} and {panel} (where the buttons are) are always known.
std::string trf(const char* english, std::initializer_list<std::pair<const char*, std::string>> values = {});

std::string validUtf8(const std::string& s);  // bytes that aren't UTF-8 become '?'

}  // namespace ck
