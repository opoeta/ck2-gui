#pragma once
#include <functional>

namespace ck {

// Nuke accepts parameter changes from any thread, but only redraws the viewer and the panel for
// those made on its main thread. This queues f there, through the Python that Nuke has loaded
// (nuke.executeInMainThread). False = no Python found. In terminal mode f runs right away.
bool onNukeMainThread(std::function<void()> f);

}  // namespace ck
