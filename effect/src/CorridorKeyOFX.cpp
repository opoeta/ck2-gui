// CorridorKey 2.0 for DaVinci Resolve and Nuke (and any OpenFX 1.4 host).
//
// CorridorKey 2.0 keys whole clips (it looks at many frames at once), while an
// OFX effect renders one frame at a time and must never block the host. So:
//   1. "Key clip" only starts a job (returns at once).
//   2. While you play the clip, render() hands each frame to background writer
//      threads (a banner shows "CAPTURING n/N").
//   3. When every frame is captured, the engine starts as a separate background
//      process ("KEYING 45%"); Resolve stays usable and can even be closed.
//   4. render() then shows the cached key, so playback and scrubbing are fast.
//
// Community plugin: built on Corridor Digital's CorridorKey 2.0 model (Corridor
// Key Licence 2.0) and the OpenFX SDK (BSD). Not an official Corridor product.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"

#include "common.h"

namespace fs = std::filesystem;

#define kPluginName "CorridorKey"  // no ".": Nuke names nodes after it
#define kPluginGrouping "Keying"
#define kPluginDescription \
    "AI green/blue-screen keyer using Corridor Digital's CorridorKey 2.0 model. " \
    "Press 'Key clip', play the clip once, and keying runs in the background. " \
    "Community plugin, not an official Corridor Digital product."
#define kPluginIdentifier "io.github.ck2gui.CorridorKey2"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 4

#define kHintClip "Hint"

// params
#define kKey "keyClip"
#define kKeyNow "keyNow"
#define kStop "stopKey"
#define kRefresh "refreshStatus"
#define kTick "refreshTick"
#define kForget "forgetKey"
#define kStatus "status"
#define kOutput "outputMode"
#define kHintQ "hintQuality"
#define kDespill "despill"
#define kInputColor "inputColor"
#define kMemory "memory"
#define kLowVram "lowVram"
#define kSharedVram "sharedVram"
#define kExportDir "exportDir"
#define kExport "exportExr"
#define kKeyData "keyData"
#define kKeyName "keyName"
#define kReport "reportBug"
#define kHintMode "hintMode"
#define kNotify "notifyDone"

static const char* kWindows[] = {"Auto (from free GPU memory)", "80/40 – steadiest, most memory", "48/24",
                                 "24/12", "8/4", "1/1 – single frames, least memory"};

static std::string statusText(const ck::JobStatus& st, bool autoCapture = false) {
    using ck::tr; using ck::trf;
    const std::string pct = ck::amount(st);
    switch (st.state) {
    case ck::JobState::Missing: return tr("Not keyed yet. Press 'Key clip'.");
    case ck::JobState::Capturing:
        return (st.count ? ck::textBar((double)st.captured / st.count, std::to_string(st.captured) + "/" + std::to_string(st.count)) : "") +
               trf(autoCapture ? "Reading the clip's frames: {n} of {total}. Keying starts by itself when they're all "
                                 "in. (This node, or one after it, must be in the viewer at full resolution.)"
                               : "Play the whole clip once. Keying starts by itself. Read: {n} of {total}. (To key only "
                                 "what was read: Advanced.)",
                   {{"n", std::to_string(st.captured)}, {"total", std::to_string(st.count)}}) +
               (st.message.empty() ? "" : "  ✗ " + st.message);
    case ck::JobState::Keying:
        if (st.cancelling) return tr("Stopping…");
        if (st.waiting) return tr("Waiting: another key is running. This one starts by itself after it.");
        return ck::textBar(ck::barValue(st), st.waiting ? "" : pct) +
               trf("Keying in the background: {n}. You can keep working, but don't export yet: the video would come out without the key. It appears by itself when it's done.",
                   {{"n", pct}});
    case ck::JobState::Done:
        return trf("✓ Keyed {n} frames at {w}×{h}.", {{"n", std::to_string(st.keyedCount)},
                                                      {"w", std::to_string(st.w)}, {"h", std::to_string(st.h)}});
    case ck::JobState::Failed:
        return trf("✗ Keying failed: {error}  (log: {path})", {{"error", st.message}, {"path", st.logPath}});
    case ck::JobState::Cancelled: return tr("Stopped. Press 'Key clip' to start again.");
    }
    return "";
}

// What the viewer shows for a job, independent of the frame: when it changes, the
// node must be redrawn.
static std::string viewSig(const std::string& id, const ck::JobStatus& st) {
    std::string v = id + ":" + std::to_string((int)st.state);
    if (st.state == ck::JobState::Keying)
        v += st.cancelling ? ":stopping" : st.waiting ? ":waiting" : ":" + ck::amount(st);
    if (st.state == ck::JobState::Done) v += ":" + std::to_string(st.keyedFirst) + "+" + std::to_string(st.keyedCount);
    return v;
}

// ============================================================ the effect

class CorridorKeyPlugin : public OFX::ImageEffect {
public:
    explicit CorridorKeyPlugin(OfxImageEffectHandle handle) : ImageEffect(handle) {
        dst_ = fetchClip(kOfxImageEffectOutputClipName);
        src_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
        hint_ = getContext() == OFX::eContextGeneral ? fetchClip(kHintClip) : nullptr;
        status_ = fetchStringParam(kStatus);
        keyData_ = fetchStringParam(kKeyData);
        keyName_ = fetchStringParam(kKeyName);
        hintMode_ = hint_ ? fetchChoiceParam(kHintMode) : nullptr;
        tick_ = fetchIntParam(kTick);
        output_ = fetchChoiceParam(kOutput);
        hintQ_ = fetchDoubleParam(kHintQ);
        despill_ = fetchDoubleParam(kDespill);
        inputColor_ = fetchChoiceParam(kInputColor);
        memory_ = fetchChoiceParam(kMemory);
        lowVram_ = fetchBooleanParam(kLowVram);
        sharedVram_ = fetchBooleanParam(kSharedVram);
        exportDir_ = fetchStringParam(kExportDir);
        notify_ = fetchBooleanParam(kNotify);
        plog("node created in " + detectHost().text + (hint_ ? " (Fusion/general: has Hint input)" : " (filter)"));
        auto_ = std::make_unique<AutoRefresh>(
            "CorridorKey node", [this] { return refreshState(); },
            [this](const std::string& text) {
                std::string cur;
                status_->getValue(cur);
                if (cur != text) status_->setValue(text);
            },
            [this] {
                int t = 0;
                tick_->getValue(t);
                tick_->setValue(t + 1);
            });
        std::lock_guard<std::mutex> lock(liveMu());
        live().insert(this);
    }
    ~CorridorKeyPlugin() override {
        {
            std::lock_guard<std::mutex> lock(liveMu());
            live().erase(this);
        }
        auto_->stop();  // before the params go away
    }

    void render(const OFX::RenderArguments& args) override;
    bool isIdentity(const OFX::IsIdentityArguments& args, OFX::Clip*& clip, double& time) override;
    void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override;
    void changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) override;

private:
    void keyClip();
    void keyNow();
    void stopKey();
    void refresh();
    RefreshState refreshState();
    void updateNotify();
    void forgetKey();
    SecondPress deletePress_;
    void exportExr();
    // Param writes can be refused by a host; never let that abort a button.
    void setStatus(const std::string& v) {
        try {
            status_->setValue(v);
        } catch (...) {
            plog("couldn't show status (" + describeException() + "): " + v);
        }
    }
    void setKeyData(const std::string& v) {
        {
            std::lock_guard<std::mutex> lock(keyMu_);
            keyMem_ = v;
        }
        try {
            keyData_->setValue(v);  // saved with the project
        } catch (...) {
            plog("couldn't store key data in the project (" + describeException() + ")");
        }
        bumpTick();
    }
    void bumpTick() {
        try {
            int t = 0;
            tick_->getValue(t);
            tick_->setValue(t + 1);  // makes the host redraw
        } catch (...) {
            plog("couldn't trigger a redraw (" + describeException() + ")");
        }
    }
    KeyData keyData() {
        std::string s;
        try {
            keyData_->getValue(s);
        } catch (...) {
        }
        std::lock_guard<std::mutex> lock(keyMu_);
        if (s.empty() && !keyMem_.empty()) return KeyData::parse(keyMem_);
        return KeyData::parse(s);
    }
    std::mutex keyMu_;
    std::string keyMem_;
    // A copied node shows the original's key: neither may delete it while the other is there.
    static std::mutex& liveMu() { static auto* m = new std::mutex; return *m; }
    static std::set<CorridorKeyPlugin*>& live() { static auto* s = new std::set<CorridorKeyPlugin*>; return *s; }
    bool keyShared(const std::string& id) {
        std::lock_guard<std::mutex> lock(liveMu());
        for (CorridorKeyPlugin* p : live())
            if (p != this && p->keyData().id == id) return true;
        return false;
    }
    void capture(const KeyData& k, int idx, OFX::Image* src, double time);
    void getFramesNeeded(const OFX::FramesNeededArguments& args, OFX::FramesNeededSetter& frames) override;
    void captureMore(const KeyData& k, const OFX::Image* current, double time);  // automatic capture: the next frames of the clip
    bool autoCapture() const { return auto_->enabled() && !autoCapFailed_; }
    FramesAhead ahead_;
    std::atomic<int> misses_{0};
    std::mutex autoMu_;                    // one render thread reads ahead at a time
    std::atomic<bool> autoCapFailed_{false};  // host won't hand out other frames: playback it is

    OFX::Clip *dst_, *src_, *hint_;
    OFX::StringParam *status_, *keyData_, *exportDir_, *keyName_;
    OFX::ChoiceParam* hintMode_;
    void publishName(const KeyData& k);
    OFX::IntParam* tick_;
    OFX::ChoiceParam *output_, *inputColor_, *memory_;
    OFX::DoubleParam *hintQ_, *despill_;
    OFX::BooleanParam *lowVram_, *sharedVram_, *notify_;
    std::unique_ptr<AutoRefresh> auto_;  // last: stopped before the rest goes away
};

void CorridorKeyPlugin::getClipPreferences(OFX::ClipPreferencesSetter& prefs) {
    prefs.setClipComponents(*dst_, OFX::ePixelComponentRGBA);
    prefs.setOutputPremultiplication(premultiplies(*this) ? OFX::eImagePreMultiplied : OFX::eImageUnPreMultiplied);
}

bool CorridorKeyPlugin::isIdentity(const OFX::IsIdentityArguments& args, OFX::Clip*& clip, double& time) {
    int mode = 0;
    output_->getValue(mode);
    if (mode == eSource) {
        clip = src_;
        time = args.time;
        return true;
    }
    return false;
}

// Hand this frame (full resolution only) to the background writers.
void CorridorKeyPlugin::capture(const KeyData& k, int idx, OFX::Image* src, double time) {
    std::string cache = cachedCacheDir();
    if (ck::frameCaptured(cache, k.id, idx)) return;
    std::vector<float> rgb, hint;
    int w = 0, h = 0;
    OfxRectI b;
    if (!imageToBuffer(src, 3, rgb, w, h, b)) return;
    if (hint_ && hint_->isConnected()) {
        std::unique_ptr<OFX::Image> himg(hint_->fetchImage(time));
        int hw = 0, hh = 0;
        OfxRectI hb;
        if (!himg || !imageToBuffer(himg.get(), 1, hint, hw, hh, hb) || hw != w || hh != h) hint.clear();
    }
    ck::captureFrame(cache, k.id, idx, std::move(rgb), w, h, b.x1, b.y1, std::move(hint));
}

void CorridorKeyPlugin::getFramesNeeded(const OFX::FramesNeededArguments& args, OFX::FramesNeededSetter& frames) {
    if (!ck::hostText().nuke) return;
    const KeyData k = keyData();
    const std::string cache = cachedCacheDir();
    int i = k.count;
    if (k.valid() && autoCapture() && ck::jobStatus(cache, k.id).state == ck::JobState::Capturing)
        for (i = 0; i < k.count && ck::frameCaptured(cache, k.id, i);) ++i;
    ahead_.announce(frames, {src_, hint_}, args.time, k.start, k.count, i);
}

// Automatic capture: each render also reads the next missing frames of the clip
// (about 0.4 s of work), then returns so the host stays responsive. AutoRefresh asks
// for the next render right away, so batch follows batch without playback.
void CorridorKeyPlugin::captureMore(const KeyData& k, const OFX::Image* current, double time) {
    if (!autoCapture()) return;
    std::unique_lock<std::mutex> lock(autoMu_, std::try_to_lock);
    if (!lock.owns_lock()) return;
    const std::string cache = cachedCacheDir();
    const auto t0 = std::chrono::steady_clock::now();
    const bool all = cantRedraw(*this);
    for (int i = 0; i < k.count; ++i) {
        if (ck::frameCaptured(cache, k.id, i)) continue;
        while (all && ck::captureQueueFull() && !abort()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (ck::captureQueueFull() || abort()) break;
        const double t = k.start + i;
        std::unique_ptr<OFX::Image> img;
        try {
            img.reset(src_->fetchImage(t));
        } catch (...) {
        }
        if (!img) {
            if (ck::hostText().nuke && (abort() || ++misses_ < 10)) return;  // a dropped render: the next one reads on
            autoCapFailed_ = true;
            plog("job " + k.id + ": the host didn't hand out frame " + std::to_string(i) +
                 "; automatic capture is off for this node, play the clip instead");
            return;
        }
        misses_ = 0;
        if (!ahead_.isFrame(i, img.get(), current, std::fabs(t - time) < 1e-6)) return;
        capture(k, i, img.get(), t);
        if (!all && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(400)) break;
    }
}

void CorridorKeyPlugin::render(const OFX::RenderArguments& args) {
    std::unique_ptr<OFX::Image> dst(dst_->fetchImage(args.time));
    if (!dst) OFX::throwSuiteStatusException(kOfxStatFailed);
    std::unique_ptr<OFX::Image> src(src_->isConnected() ? src_->fetchImage(args.time) : nullptr);

    int mode = 0;
    output_->getValueAtTime(args.time, mode);
    KeyData k = keyData();
    if (mode == eSource) {
        copySource(dst.get(), src.get(), args.renderWindow);
        return;
    }
    if (!k.valid()) {
        copySource(dst.get(), src.get(), args.renderWindow);
        drawBanner(dst.get(), args.renderWindow, {ck::trf("CORRIDORKEY: PRESS KEY CLIP IN THE {panel}"), 0.9f, 0.3f, 0.3f});
        return;
    }
    const std::string cache = cachedCacheDir();
    const ck::JobStatus st = ck::jobStatus(cache, k.id);
    const int idx = (int)std::lround(args.time - k.start);
    const std::shared_ptr<void> untilEnd = auto_->rendering(viewSig(k.id, st));
    {
        static std::mutex* mu = new std::mutex;
        static auto* seen = new std::map<std::string, int>;
        std::lock_guard<std::mutex> lock(*mu);
        int& last = (*seen)[k.id];
        if (last != (int)st.state + 1) {
            static const char* names[] = {"missing", "capturing", "keying", "done", "failed", "stopped"};
            last = (int)st.state + 1;
            plog("job " + k.id + " is " + names[(int)st.state] +
                 (st.state == ck::JobState::Failed ? ": " + st.message : "") +
                 " (render t=" + std::to_string(args.time) + " scale=" + std::to_string(args.renderScale.x) + ")");
        }
    }
    const bool fullRes = std::fabs(args.renderScale.x - 1.0) < 1e-6 && std::fabs(args.renderScale.y - 1.0) < 1e-6;

    if (st.state != ck::JobState::Done) {
        copySource(dst.get(), src.get(), args.renderWindow);
        Banner bn;
        switch (st.state) {
        case ck::JobState::Capturing:
            if (src && idx >= 0 && idx < k.count && fullRes) {
                capture(k, idx, src.get(), args.time);
                if (ck::notePlayback(cache, k.id, idx)) plog("job " + k.id + ": playback looped, keying the captured frames");
            }
            if (src && fullRes) captureMore(k, src.get(), args.time);
            if (!fullRes) {
                bn = {ck::tr("CORRIDORKEY: SET PLAYBACK TO FULL RESOLUTION (PROXY OFF) TO CAPTURE"), 1.0f, 0.75f, 0.1f};
            } else {
                bn = {!st.message.empty() ? ck::tr("A FRAME HAS ANOTHER SIZE - SEE STATUS")
                                          : ck::trf(autoCapture() ? "READING FRAMES {n}/{total} - KEYING STARTS BY ITSELF"
                                                                  : "PLAY THE WHOLE CLIP ONCE - {n}/{total} READ",
                                                    {{"n", std::to_string(std::min(st.captured + 1, st.count))},
                                                     {"total", std::to_string(st.count)}}),
                      1.0f, 0.8f, 0.1f, st.count ? (double)st.captured / st.count : 0.0};
                if (cantRedraw(*this) && autoCapture() && st.message.empty())  // this picture stays until the key is done
                    bn = {ck::tr("KEYING - DON'T EXPORT YET - TO SEE NEWS, MOVE THE PLAYHEAD"), 0.3f, 0.6f, 1.0f};
            }
            break;
        case ck::JobState::Keying:
            bn = {ck::trf(st.cancelling ? "STOPPING..."
                          : st.waiting  ? "WAITING FOR ANOTHER KEY - DON'T EXPORT YET"
                          : cantRedraw(*this) ? "KEYING {n} - DON'T EXPORT YET - TO SEE NEWS, MOVE THE PLAYHEAD"
                          : auto_->enabled() ? "KEYING {n} - DON'T EXPORT YET - UPDATES BY ITSELF"
                                             : "KEYING {n} - DON'T EXPORT YET - PRESS REFRESH NOW TO UPDATE",
                          {{"n", ck::amount(st)}}),
                  0.3f, 0.6f, 1.0f, ck::barValue(st)};
            break;
        case ck::JobState::Failed:
            bn = {ck::trf("KEYING FAILED - SEE STATUS IN THE {panel}"), 1.0f, 0.25f, 0.25f};
            break;
        case ck::JobState::Cancelled:
            bn = {ck::tr("STOPPED - PRESS KEY CLIP TO START AGAIN"), 0.6f, 0.6f, 0.6f};
            break;
        default:
            bn = {ck::tr("KEY MISSING (CACHE CLEARED?) - PRESS KEY CLIP"), 1.0f, 0.55f, 0.1f};
            break;
        }
        drawBanner(dst.get(), args.renderWindow, bn);
        return;
    }

    int outIdx = idx - st.keyedFirst;
    std::shared_ptr<CachedFrame> f;
    if (outIdx >= 0 && outIdx < st.keyedCount) f = gCache.get(cache, k.id, outIdx, mode == eForeground);
    if (!f) {
        copySource(dst.get(), src.get(), args.renderWindow);
        drawBanner(dst.get(), args.renderWindow,
                   {ck::tr(outIdx >= 0 && outIdx < st.keyedCount ? "KEY MISSING (CACHE CLEARED?) - PRESS KEY CLIP"
                                                                 : "THIS FRAME IS OUTSIDE THE KEYED RANGE"),
                    1.0f, 0.55f, 0.1f});
        return;
    }

    if (abort()) return;
    renderKeyed(dst.get(), args.renderWindow, args.renderScale, *f, st.x1, st.y1, mode, k.linear, premultiplies(*this));
}

void CorridorKeyPlugin::changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) {
    // No check of args.reason: Resolve's Fusion page doesn't report button presses
    // as "user edits", and buttons can only be pressed by the user anyway.
    if (name == kKeyName || name == kNotify) {
        try {
            KeyData k = keyData();
            if (k.valid() && name == kKeyName) publishName(k);
            updateNotify();
        } catch (...) {
            plog(name + " change failed: " + describeException());
        }
        return;
    }
    static const char* reasons[] = {"user", "plugin", "time"};
    if (name == kKey || name == kKeyNow || name == kStop || name == kForget || name == kExport || name == kReport)
        plog("button '" + name + "' (reason: " + reasons[std::clamp((int)args.reason, 0, 2)] + ")");
    try {
        if (name == kKey) keyClip();
        else if (name == kKeyNow) keyNow();
        else if (name == kStop) stopKey();
        else if (name == kRefresh) refresh();
        else if (name == kForget) {
            if (!keyData().valid() || deletePress_()) forgetKey();
            else setStatus(ck::tr("Press 'Delete key…' again to delete this key from the disk. This can't be undone."));
        }
        else if (name == kExport) exportExr();
        else if (name == kReport) {
            std::string st;
            try { status_->getValue(st); } catch (...) {}
            reportBug(detectHost().text, "CorridorKey 2.0", st);
        }
    } catch (...) {
        std::string why = describeException();
        plog("button '" + name + "' failed: " + why);
        setStatus(ck::trf("✗ Internal error ({error}). See plugin.log.", {{"error", why}}));
    }
}

void CorridorKeyPlugin::publishName(const KeyData& k) {
    std::string name;
    try {
        keyName_->getValue(name);
    } catch (...) {
    }
    if (ck::safeKeyName(name).empty()) {
        name = "key-" + k.id.substr(0, 4);
        try {
            keyName_->setValue(name);
        } catch (...) {
            plog("couldn't fill in the key name (" + describeException() + ")");
        }
    }
    if (ck::registerKeyName(cachedCacheDir(), name, k.id, k.start, k.count, k.linear))
        plog("key " + k.id + " published as '" + ck::safeKeyName(name) + "'");
}

// The Edit and Color pages show this until the key is done.
static const char* kWorking = "Reading the frames, then keying in the background. Keep the playhead on this clip until "
                              "the frames are read. Don't export yet. To see news, move the playhead.";

RefreshState CorridorKeyPlugin::refreshState() {
    RefreshState r;
    KeyData k = keyData();
    if (!k.valid()) {
        r.status = statusText({});
        r.stage = r.view = "none";
        return r;
    }
    ck::JobStatus st = ck::jobStatus(cachedCacheDir(), k.id, true);
    const bool autoCap = st.state == ck::JobState::Capturing && autoCapture();
    r.status = statusText(st, autoCap);
    r.view = viewSig(k.id, st);
    r.stage = k.id + ":" + std::to_string((int)st.state) + (st.cancelling ? ":stopping" : st.waiting ? ":waiting" : "") +
              (autoCap ? ":auto" : "");
    r.active = st.state == ck::JobState::Capturing || st.state == ck::JobState::Keying;
    r.stamp = r.active;
    r.pump = autoCap;
    return r;
}

void CorridorKeyPlugin::refresh() {
    RefreshState r = refreshState();
    const bool working = cantRedraw(*this) && r.pump;
    setStatus(working ? ck::tr(kWorking) : auto_->decorate(r));
    bumpTick();
    auto_->seen(r);
    auto_->wake();
}

// Desktop notification when this node's key finishes (or fails).
void CorridorKeyPlugin::updateNotify() {
    KeyData k = keyData();
    if (!k.valid()) return;
    bool on = true;
    std::string name;
    try {
        notify_->getValue(on);
        keyName_->getValue(name);
    } catch (...) {
    }
    name = ck::safeKeyName(name).empty() ? "key-" + k.id.substr(0, 4) : ck::safeKeyName(name);
    setNotify(cachedCacheDir(), k.id,
              name + "\n" + ck::trf("CorridorKey: {name} is keyed", {{"name", name}}) + "\n" +
                  ck::trf("The key shows in {host} by itself.") + "\n" +
                  ck::trf("CorridorKey: {name} failed", {{"name", name}}) + "\n" +
                  ck::tr("See the Status line on the CorridorKey node for details."),
              on);
}

void CorridorKeyPlugin::forgetKey() {
    KeyData k = keyData();
    const bool shared = k.valid() && keyShared(k.id);
    if (shared) {
        plog("key " + k.id + " kept: a copy of this node uses it");
    } else if (k.valid()) {
        gCache.forget(k.id);
        ck::forgetJob(cachedCacheDir(), k.id);
    }
    setKeyData("");
    if (shared) try {
            keyName_->setValue("");  // the name stays with the other node; the next key gets its own
        } catch (...) {
        }
    setStatus(ck::tr("Not keyed yet. Press 'Key clip'."));
}

void CorridorKeyPlugin::keyClip() {
    HostInfo host = detectHost();
    std::string why;
    if (featureBlocked(host, "key", &why)) {
        sendMessage(OFX::Message::eMessageError, "", why);
        return;
    }
    ck::EngineConfig cfg = ck::loadConfig();
    if (!cfg.ok) {
        plog("config problem: " + cfg.error);
        setStatus("✗ " + cfg.error);
        sendMessage(OFX::Message::eMessageError, "", "CorridorKey 2.0: " + cfg.error);
        return;
    }
    if (!src_->isConnected()) {
        plog("Key clip: nothing connected to Source");
        setStatus(std::string("✗ ") + ck::tr("Nothing connected to the Source input."));
        sendMessage(OFX::Message::eMessageError, "", ck::tr("Nothing connected to the Source input."));
        return;
    }
    std::string how;
    OfxRangeD range = playableRange(this, src_, dst_, &how);
    // Fusion reports e.g. 0..361.9999 for frames 0-361, Resolve/others 0..361.
    // (0.9999 is 1e-4 short of the next frame, so the tolerance must be smaller.)
    int t0 = (int)std::ceil(range.min - 1e-5), t1 = (int)std::floor(range.max + 1e-5);
    int n = t1 - t0 + 1;
    plog("Key clip: frame range " + how);
    if (n < 1 || n > 1000000) {
        const std::string msg = ck::trf("{host} reported an invalid frame range for this clip.");
        setStatus("✗ " + msg);
        sendMessage(OFX::Message::eMessageError, "", msg);
        return;
    }
    plog("Key clip: " + std::to_string(n) + " frames from " + std::to_string(t0) + "; clearing the old key");
    forgetKey();  // drop this node's previous key/job

    ck::JobSpec spec;
    spec.start = t0;
    spec.count = n;
    int v = 0;
    inputColor_->getValue(v);
    spec.linear = v == 1;
    memory_->getValue(spec.window);
    lowVram_->getValue(spec.lowVram);
    sharedVram_->getValue(spec.sharedVram);
    despill_->getValue(spec.despill);
    hintQ_->getValue(spec.hintQ);
    // Resolve's Fusion page doesn't provide frame-rate properties (asking throws),
    // and the engine only uses it for metadata, so fall back quietly.
    double fps = 0;
    try { fps = src_->getFrameRate(); } catch (...) {}
    if (!(fps > 0)) try { fps = getFrameRate(); } catch (...) {}
    spec.fps = fps > 0 ? fps : 24.0;
    spec.hint = hint_ && hint_->isConnected();
    if (hintMode_) {
        int hm = 0;
        hintMode_->getValue(hm);
        spec.hintFirstOnly = hm == 1;
    }
    plog("Key clip: settings read (fps " + std::to_string(spec.fps) + (spec.hint ? ", with hint" : "") + ")");

    KeyData k;
    k.id = ck::randomId();
    k.start = t0;
    k.count = n;
    k.linear = spec.linear;
    std::string err;
    if (!ck::createJob(cfg.cacheDir, k.id, spec, &err)) {
        plog("Key clip: couldn't create the job: " + err);
        setStatus("✗ " + err);
        sendMessage(OFX::Message::eMessageError, "", "CorridorKey 2.0: " + err);
        return;
    }
    plog("job " + k.id + " created: " + std::to_string(n) + " frames, cache " + cfg.cacheDir);
    setKeyData(k.str());  // host re-renders: capturing starts with this frame
    publishName(k);
    updateNotify();
    if (cantRedraw(*this)) askRefresh(cfg.cacheDir, k.id);
    refresh();
}

void CorridorKeyPlugin::keyNow() {
    KeyData k = keyData();
    if (!k.valid()) {
        sendMessage(OFX::Message::eMessageError, "", ck::tr("Press 'Key clip' first."));
        return;
    }
    ck::waitForWrites();
    std::string err;
    if (!ck::launchJob(cachedCacheDir(), k.id, true, &err)) {
        plog("Key captured frames now failed: " + err);
        sendMessage(OFX::Message::eMessageError, "", "CorridorKey 2.0: " + err);
    }
    refresh();
}

void CorridorKeyPlugin::stopKey() {
    KeyData k = keyData();
    if (k.valid()) ck::cancelJob(cachedCacheDir(), k.id);
    refresh();
}

void CorridorKeyPlugin::exportExr() {
    std::string out;
    exportDir_->getValue(out);
    KeyData k = keyData();
    std::string cache = cachedCacheDir();
    ck::JobStatus st = k.valid() ? ck::jobStatus(cache, k.id, true) : ck::JobStatus{};
    if (st.state != ck::JobState::Done) {
        sendMessage(OFX::Message::eMessageError, "", ck::tr("Key the clip first (wait until keying is done)."));
        return;
    }
    if (out.empty()) {
        sendMessage(OFX::Message::eMessageError, "", ck::tr("Choose an export folder first."));
        return;
    }
    ck::makeDirs(out);
    progressStart(ck::tr("CorridorKey 2.0: exporting EXRs"), "ck2export");
    std::vector<float> rgba, alpha;
    int done = 0;
    for (int i = 0; i < st.keyedCount; ++i) {
        int w = 0, h = 0;
        std::string err;
        std::string cut = ck::outFramePath(cache, k.id, "cutout", i);
        if (!ck::readExrRGBA(cut, rgba, w, h, &err)) break;
        alpha.resize((size_t)w * h);
        for (size_t p = 0; p < alpha.size(); ++p) alpha[p] = rgba[p * 4 + 3];
        char name[96];
        int frame = k.start + st.keyedFirst + i;
        std::snprintf(name, sizeof(name), "corridorkey_alpha.%06d.exr", frame);
        ck::writeExr(ck::joinPath(out, name), alpha.data(), w, h, 1, &err);
        std::error_code ec;
        std::snprintf(name, sizeof(name), "corridorkey_cutout.%06d.exr", frame);
        fs::copy_file(ck::fsPath(cut), ck::fsPath(ck::joinPath(out, name)), fs::copy_options::overwrite_existing, ec);
        std::snprintf(name, sizeof(name), "corridorkey_fg.%06d.exr", frame);
        fs::copy_file(ck::fsPath(ck::outFramePath(cache, k.id, "fg", i)), ck::fsPath(ck::joinPath(out, name)),
                      fs::copy_options::overwrite_existing, ec);
        ++done;
        if (!progressUpdate((double)(i + 1) / st.keyedCount)) break;
    }
    progressEnd();
    setStatus(ck::trf("Exported {n} frames (alpha, fg, cutout; scene-linear EXR) to {path}",
                      {{"n", std::to_string(done)}, {"path", out}}));
}

// ============================================================ factory

mDeclarePluginFactory(CorridorKeyPluginFactory, {}, {});

void CorridorKeyPluginFactory::describe(OFX::ImageEffectDescriptor& desc) {
    detectHost();
    desc.setLabels(kPluginName, kPluginName, kPluginName);
    desc.setPluginGrouping(kPluginGrouping);
    desc.setPluginDescription(ck::tr(kPluginDescription));
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(true);  // automatic capture reads the clip's other frames
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
}

void CorridorKeyPluginFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum context) {
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setSupportsTiles(false);
    src->setTemporalClipAccess(true);
    if (context == OFX::eContextGeneral) {
        OFX::ClipDescriptor* hint = desc.defineClip(kHintClip);
        hint->setTemporalClipAccess(true);
        hint->addSupportedComponent(OFX::ePixelComponentRGBA);
        hint->addSupportedComponent(OFX::ePixelComponentAlpha);
        hint->setOptional(true);
        hint->setSupportsTiles(false);
        hint->setIsMask(false);
    }
    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");
    HostInfo host = detectHost();

    OFX::PushButtonParamDescriptor* key = desc.definePushButtonParam(kKey);
    key->setLabel(ck::tr("Key clip"));
    key->setHint(ck::tr("Starts a key: play the clip once so every frame is captured, then CorridorKey 2.0 "
                 "runs in the background. Press again after changing settings or the clip."));
    page->addChild(*key);

    OFX::PushButtonParamDescriptor* stop = desc.definePushButtonParam(kStop);
    stop->setLabel(ck::tr("Stop"));
    page->addChild(*stop);

    OFX::StringParamDescriptor* status = desc.defineStringParam(kStatus);
    status->setLabel(ck::tr("Status"));
    // Nuke shows only the end of a long text in one line.
    status->setStringType(ck::hostText().nuke ? OFX::eStringTypeMultiLine : OFX::eStringTypeSingleLine);  // a Label type shows its name in Fusion, not the text
    status->setDefault(statusText({}));
    status->setAnimates(false);
    status->setEvaluateOnChange(false);
    page->addChild(*status);

    OFX::ChoiceParamDescriptor* output = desc.defineChoiceParam(kOutput);
    output->setLabel(ck::tr("Output"));
    addOption(output, "Cutout (RGBA, despilled)");
    addOption(output, "Matte (alpha)");
    addOption(output, "Foreground (raw colour + alpha)");
    addOption(output, "Checker preview");
    addOption(output, "Source (bypass)");
    output->setDefault(eCutout);
    output->setAnimates(false);
    page->addChild(*output);

    OFX::DoubleParamDescriptor* despill = desc.defineDoubleParam(kDespill);
    despill->setLabel(ck::tr("Despill"));
    despill->setRange(0, 1);
    despill->setDisplayRange(0, 1);
    despill->setDefault(0.5);
    despill->setAnimates(false);
    despill->setEvaluateOnChange(false);
    despill->setHint(ck::tr("Used for the next 'Key clip'."));
    page->addChild(*despill);

    // Where the status doesn't update by itself, this button is part of the job: in sight.
    if (!autoRefreshAllowed()) {
        OFX::PushButtonParamDescriptor* ref = desc.definePushButtonParam(kRefresh);
        ref->setLabel(ck::tr("Refresh now"));
        ref->setHint(ck::tr("The status and the viewer update by themselves while a key runs. Press this if they "
                     "ever seem stuck."));
        page->addChild(*ref);
    }

    ParamGroup adv(desc, *page, "advanced", "Advanced");

    OFX::PushButtonParamDescriptor* now = desc.definePushButtonParam(kKeyNow);
    now->setLabel(ck::tr("Key captured frames now"));
    now->setHint(ck::tr("Don't wait for the whole clip: key the frames captured so far (the longest unbroken run)."));
    adv.add(*now);

    if (autoRefreshAllowed()) {
        OFX::PushButtonParamDescriptor* ref = desc.definePushButtonParam(kRefresh);
        ref->setLabel(ck::tr("Refresh now"));
        ref->setHint(ck::tr("The status and the viewer update by themselves while a key runs. Press this if they "
                     "ever seem stuck."));
        adv.add(*ref);
    }

    OFX::ChoiceParamDescriptor* ic = desc.defineChoiceParam(kInputColor);
    ic->setLabel(ck::tr("Input is"));
    addOption(ic, "Display-referred (Rec.709 / sRGB timeline)");
    addOption(ic, "Scene-linear");
    ic->setHint(ck::tr(ck::hostText().nuke
                           ? "Nuke works in scene-linear: keep it, unless you turned colour management off. The output "
                             "comes back in the same space, with straight alpha: add a Premult before a Merge."
                           : "Match your timeline colour space. Output is returned in the same space."));
    ic->setDefault(ck::hostText().nuke ? 1 : 0);  // saved nodes keep their own value
    ic->setAnimates(false);
    ic->setEvaluateOnChange(false);
    adv.add(*ic);

    OFX::DoubleParamDescriptor* hq = desc.defineDoubleParam(kHintQ);
    hq->setLabel(ck::tr("Hint trust"));
    hq->setRange(0, 1);
    hq->setDisplayRange(0, 1);
    hq->setDefault(0.95);
    hq->setAnimates(false);
    hq->setEvaluateOnChange(false);
    hq->setHint(ck::tr(context == OFX::eContextGeneral
                    ? "How much to trust the optional Hint input (0.95 clean matte, 0.75 rough, 0.5 loose)."
                    : "Only used when a Hint input is connected (Fusion page)."));
    adv.add(*hq);

    if (context == OFX::eContextGeneral) {
        OFX::ChoiceParamDescriptor* hm = desc.defineChoiceParam(kHintMode);
        hm->setLabel(ck::tr("Hint is"));
        addOption(hm, "A matte for every frame (e.g. from CorridorKey Roto)");
        addOption(hm, "First frame only (CorridorKey carries it forward)");
        hm->setDefault(0);
        hm->setAnimates(false);
        hm->setEvaluateOnChange(false);
        adv.add(*hm);
    }

    OFX::StringParamDescriptor* kn = desc.defineStringParam(kKeyName);
    kn->setLabel(ck::tr("Key name"));
    kn->setHint(ck::tr("CorridorKey Pass nodes find this key by its name. Filled in automatically on the first "
                       "'Key clip'; you can rename it."));
    kn->setDefault("");
    kn->setAnimates(false);
    kn->setEvaluateOnChange(false);
    adv.add(*kn);

    OFX::ChoiceParamDescriptor* mem = desc.defineChoiceParam(kMemory);
    mem->setLabel(ck::tr("Temporal window"));
    for (auto* w : kWindows) addOption(mem, w);
    mem->setDefault(0);
    mem->setAnimates(false);
    mem->setEvaluateOnChange(false);
    adv.add(*mem);

    OFX::BooleanParamDescriptor* lv = desc.defineBooleanParam(kLowVram);
    lv->setLabel(ck::tr("Low-VRAM mode"));
    lv->setDefault(false);
    lv->setAnimates(false);
    lv->setEvaluateOnChange(false);
    lv->setHint(ck::tr("Only with a manual window. Uses disk instead of GPU memory (slower)."));
    adv.add(*lv);

    OFX::BooleanParamDescriptor* sv = desc.defineBooleanParam(kSharedVram);
    sv->setLabel(ck::tr("Use shared GPU memory"));
    sv->setDefault(false);  // the host uses the GPU too, and a spill can take hours (the app does the same)
    sv->setAnimates(false);
    sv->setEvaluateOnChange(false);
    sv->setHint(ck::tr("When the GPU's own memory is full, keep going in shared GPU memory (system RAM): slower, "
                "but it doesn't stop. Off: running out of GPU memory retries with Low-VRAM mode and smaller "
                "windows."));
    adv.add(*sv);

    OFX::BooleanParamDescriptor* nt = desc.defineBooleanParam(kNotify);
    nt->setLabel(ck::tr("Notify when done"));
    nt->setDefault(true);
    nt->setAnimates(false);
    nt->setEvaluateOnChange(false);
    nt->setHint(ck::trf("Show a desktop notification when keying finishes or fails (even if {host} is minimised "
                "or closed)."));
    adv.add(*nt);

    OFX::PushButtonParamDescriptor* forget = desc.definePushButtonParam(kForget);
    forget->setLabel(ck::tr("Delete key…"));
    forget->setHint(ck::tr("Delete this node's cached key from disk."));
    adv.add(*forget);

    OFX::PushButtonParamDescriptor* rep = desc.definePushButtonParam(kReport);
    rep->setLabel(ck::tr("Report a bug"));
    rep->setHint(std::string(ck::tr("Opens a GitHub issue with the latest log lines filled in, and the log folder.")) + "\n" +
                 host.text);
    adv.add(*rep);

    ParamGroup exp(desc, *page, "export", "Export");

    OFX::StringParamDescriptor* ed = desc.defineStringParam(kExportDir);
    ed->setLabel(ck::tr("EXR export folder"));
    ed->setStringType(OFX::eStringTypeDirectoryPath);
    ed->setAnimates(false);
    ed->setEvaluateOnChange(false);
    exp.add(*ed);

    OFX::PushButtonParamDescriptor* ex = desc.definePushButtonParam(kExport);
    ex->setLabel(ck::tr("Export EXRs"));
    ex->setHint(ck::tr("Writes corridorkey_alpha / _fg / _cutout.######.exr (scene-linear) for Nuke, Fusion or "
                           "After Effects."));
    exp.add(*ex);

    OFX::StringParamDescriptor* kd = desc.defineStringParam(kKeyData);
    kd->setLabel("Key data");
    kd->setIsSecret(true);
    kd->setAnimates(false);
    kd->setDefault("");

    OFX::IntParamDescriptor* tick = desc.defineIntParam(kTick);
    tick->setLabel("Refresh");
    tick->setIsSecret(true);
    tick->setAnimates(false);
    tick->setIsPersistant(false);
    tick->setDefault(0);
}

OFX::ImageEffect* CorridorKeyPluginFactory::createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) {
    return new CorridorKeyPlugin(handle);
}

OFX::PluginFactory* makePassFactory();
OFX::PluginFactory* makeRotoFactory();
OFX::PluginFactory* makeRotoMatteFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
    static CorridorKeyPluginFactory p(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor);
    ids.push_back(&p);
    ids.push_back(makePassFactory());
    ids.push_back(makeRotoFactory());
    ids.push_back(makeRotoMatteFactory());
}
}  // namespace Plugin
}  // namespace OFX
