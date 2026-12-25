// CorridorKey Pass: outputs one pass (cutout, matte, foreground, checker) of a
// key made by a CorridorKey 2.0 node, found by its key name. Use several Pass
// nodes to get several passes at once (an OFX node can only have one output).
// Nothing is keyed again: all Pass nodes read the same cached result.

#include "common.h"

namespace fs = std::filesystem;

#define kPassId "io.github.ck2gui.CorridorKey2Pass"
#define kPassName "CorridorKey Pass"

#define kPKeyName "keyName"
#define kPPass "pass"
#define kPStatus "status"
#define kPRefresh "refreshStatus"
#define kPTick "refreshTick"

class CorridorKeyPass : public OFX::ImageEffect {
public:
    explicit CorridorKeyPass(OfxImageEffectHandle h) : ImageEffect(h) {
        dst_ = fetchClip(kOfxImageEffectOutputClipName);
        src_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
        name_ = fetchStringParam(kPKeyName);
        pass_ = fetchChoiceParam(kPPass);
        status_ = fetchStringParam(kPStatus);
        tick_ = fetchIntParam(kPTick);
        auto_ = std::make_unique<AutoRefresh>(
            "Pass node", [this] { return refreshState(); },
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
    }
    ~CorridorKeyPass() override { auto_->stop(); }

    void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override {
        prefs.setClipComponents(*dst_, OFX::ePixelComponentRGBA);
        prefs.setOutputPremultiplication(premultiplies(*this) ? OFX::eImagePreMultiplied : OFX::eImageUnPreMultiplied);
    }

    bool isIdentity(const OFX::IsIdentityArguments& args, OFX::Clip*& clip, double& time) override {
        int p = 0;
        pass_->getValue(p);
        if (p == eSource && src_->isConnected()) {
            clip = src_;
            time = args.time;
            return true;
        }
        return false;
    }

    // Without a Source connected the output still has the key's size.
    bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& args, OfxRectD& rod) override {
        ck::KeyRef ref = lookup();
        if (!ref.valid()) return false;
        ck::JobStatus st = ck::jobStatus(cachedCacheDir(), ref.id);
        if (st.state != ck::JobState::Done || st.w <= 0) return false;
        rod.x1 = st.x1;
        rod.y1 = st.y1;
        rod.x2 = st.x1 + st.w;
        rod.y2 = st.y1 + st.h;
        return true;
    }

    void render(const OFX::RenderArguments& args) override {
        std::unique_ptr<OFX::Image> dst(dst_->fetchImage(args.time));
        if (!dst) OFX::throwSuiteStatusException(kOfxStatFailed);
        std::unique_ptr<OFX::Image> src(src_->isConnected() ? src_->fetchImage(args.time) : nullptr);
        int p = 0;
        pass_->getValueAtTime(args.time, p);
        std::string name;
        name_->getValue(name);
        ck::KeyRef ref = lookup();
        auto show = [&](const std::string& text, float r, float g, float b, double prog = -1) {
            copySource(dst.get(), src.get(), args.renderWindow);
            drawBanner(dst.get(), args.renderWindow, {text, r, g, b, prog});
        };
        if (p == eSource) {
            copySource(dst.get(), src.get(), args.renderWindow);
            return;
        }
        if (ck::safeKeyName(name).empty()) return show(ck::trf("CORRIDORKEY PASS: TYPE THE KEY NAME IN THE {panel}"), 0.9f, 0.3f, 0.3f);
        if (!ref.valid()) {
            auto_->wake(viewSig(ref, ck::JobStatus{}));
            return show(ck::trf("NO KEY NAMED '{name}' YET", {{"name", ck::safeKeyName(name)}}), 0.9f, 0.3f, 0.3f);
        }
        const std::string cache = cachedCacheDir();
        ck::JobStatus st = ck::jobStatus(cache, ref.id);
        auto_->wake(viewSig(ref, st));
        switch (st.state) {
        case ck::JobState::Done: break;
        case ck::JobState::Capturing:
            return show(ck::trf("KEY '{name}' IS CAPTURING {n}/{total}",
                                {{"name", ck::safeKeyName(name)}, {"n", std::to_string(st.captured)},
                                 {"total", std::to_string(st.count)}}),
                        1.0f, 0.8f, 0.1f, st.count ? (double)st.captured / st.count : 0.0);
        case ck::JobState::Keying:
            return show(ck::trf(auto_->enabled() ? "KEY '{name}' IS KEYING {n} - UPDATES BY ITSELF"
                                                 : "KEY '{name}' IS KEYING {n} - PRESS REFRESH NOW TO UPDATE",
                                {{"name", ck::safeKeyName(name)},
                                 {"n", ck::amount(st)}}),
                        0.3f, 0.6f, 1.0f, ck::barValue(st));
        default:
            return show(ck::trf("KEY '{name}' ISN'T AVAILABLE - PRESS KEY CLIP ON ITS NODE",
                                {{"name", ck::safeKeyName(name)}}), 1.0f, 0.55f, 0.1f);
        }
        int outIdx = (int)std::lround(args.time - ref.start) - st.keyedFirst;
        std::shared_ptr<CachedFrame> f;
        if (outIdx >= 0 && outIdx < st.keyedCount) f = gCache.get(cache, ref.id, outIdx, p == eForeground);
        if (!f) return show(ck::tr("THIS FRAME IS OUTSIDE THE KEYED RANGE"), 1.0f, 0.55f, 0.1f);
        if (abort()) return;
        renderKeyed(dst.get(), args.renderWindow, args.renderScale, *f, st.x1, st.y1, p, ref.linear, premultiplies(*this));
    }

    void changedParam(const OFX::InstanceChangedArgs&, const std::string& name) override {
        if (name != kPRefresh && name != kPKeyName) return;
        RefreshState r;
        try {
            r = refreshState();
            status_->setValue(auto_->decorate(r));
        } catch (...) {
            plog("Pass node: status update failed (" + describeException() + ")");
        }
        try {
            int t = 0;
            tick_->getValue(t);
            tick_->setValue(t + 1);
        } catch (...) {
        }
        auto_->seen(r);
        auto_->wake();
    }

private:
    static std::string viewSig(const ck::KeyRef& ref, const ck::JobStatus& st) {
        if (!ref.valid()) return "nokey";
        std::string v = ref.id + ":" + std::to_string((int)st.state);
        if (st.state == ck::JobState::Keying) v += ":" + ck::amount(st);
        if (st.state == ck::JobState::Done) v += ":" + std::to_string(st.keyedCount);
        return v;
    }

    RefreshState refreshState() {
        RefreshState r;
        std::string kn;
        name_->getValue(kn);
        ck::KeyRef ref = lookup();
        if (!ref.valid()) {
            r.status = ck::safeKeyName(kn).empty() ? ck::tr("Type the key name shown on the CorridorKey node.")
                                                   : ck::trf("No key named '{name}' yet.", {{"name", ck::safeKeyName(kn)}});
            r.stage = r.view = "nokey";
            // A name is typed but no key has it yet: keep looking for it.
            r.active = !ck::safeKeyName(kn).empty();
            return r;
        }
        ck::JobStatus st = ck::jobStatus(cachedCacheDir(), ref.id, true);
        const std::string n = st.state == ck::JobState::Keying
                                  ? ck::amount(st)
                                  : std::to_string(st.state == ck::JobState::Done ? st.keyedCount : st.captured);
        switch (st.state) {
        case ck::JobState::Done:
            r.status = ck::trf("✓ Using key '{name}': {n} frames, {w}×{h}",
                               {{"name", ck::safeKeyName(kn)}, {"n", n}, {"w", std::to_string(st.w)}, {"h", std::to_string(st.h)}});
            break;
        case ck::JobState::Capturing:
            r.status = ck::trf("Key is capturing frames ({n}/{total}).", {{"n", n}, {"total", std::to_string(st.count)}});
            break;
        case ck::JobState::Keying: r.status = ck::textBar(ck::barValue(st), n) + ck::trf("Key is keying: {n}.", {{"n", n}}); break;
        default: r.status = ck::tr("That key isn't available; press Key clip on its node."); break;
        }
        r.view = viewSig(ref, st);
        r.stage = ref.id + ":" + std::to_string((int)st.state);
        // Keep watching even when done: the CorridorKey node may key again under the same name.
        r.active = true;
        r.stamp = st.state == ck::JobState::Capturing || st.state == ck::JobState::Keying;
        return r;
    }

    ck::KeyRef lookup() {
        std::string name;
        name_->getValue(name);
        return ck::lookupKeyName(cachedCacheDir(), name);
    }

    OFX::Clip *dst_, *src_;
    OFX::StringParam *name_, *status_;
    OFX::ChoiceParam* pass_;
    OFX::IntParam* tick_;
    std::unique_ptr<AutoRefresh> auto_;  // last: stopped before the rest goes away
};

mDeclarePluginFactory(CorridorKeyPassFactory, {}, {});

void CorridorKeyPassFactory::describe(OFX::ImageEffectDescriptor& desc) {
    detectHost();
    desc.setLabels(kPassName, kPassName, kPassName);
    desc.setPluginGrouping("Keying");
    desc.setPluginDescription(ck::tr(
        "One pass (cutout, matte, foreground or checker) of a key made by a CorridorKey node, "
        "found by its key name. Use several to get several passes at once."));
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(false);
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
}

void CorridorKeyPassFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) {
    detectHost();
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setSupportsTiles(false);
    src->setOptional(true);
    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    OFX::StringParamDescriptor* name = desc.defineStringParam(kPKeyName);
    name->setLabel(ck::tr("Key name"));
    name->setHint(ck::tr("The 'Key name' shown on the CorridorKey node."));
    name->setDefault("");
    name->setAnimates(false);
    page->addChild(*name);

    OFX::ChoiceParamDescriptor* pass = desc.defineChoiceParam(kPPass);
    pass->setLabel(ck::tr("Pass"));
    addOption(pass, "Cutout (RGBA, despilled)");
    addOption(pass, "Matte (alpha)");
    addOption(pass, "Foreground (raw colour + alpha)");
    addOption(pass, "Checker preview");
    addOption(pass, "Source (bypass)");
    pass->setDefault(eCutout);
    pass->setAnimates(false);
    page->addChild(*pass);

    if (!autoRefreshAllowed()) {
        OFX::PushButtonParamDescriptor* ref = desc.definePushButtonParam(kPRefresh);
        ref->setLabel(ck::tr("Refresh now"));
        ref->setHint(ck::tr("The status and the viewer update by themselves while the key runs. Press this if they "
                     "ever seem stuck."));
        page->addChild(*ref);
    }

    OFX::StringParamDescriptor* status = desc.defineStringParam(kPStatus);
    status->setLabel(ck::tr("Status"));
    status->setStringType(ck::hostText().nuke ? OFX::eStringTypeMultiLine : OFX::eStringTypeSingleLine);
    status->setDefault(ck::tr("Type the key name shown on the CorridorKey node."));
    status->setAnimates(false);
    status->setEvaluateOnChange(false);
    page->addChild(*status);

    if (autoRefreshAllowed()) {
        ParamGroup adv(desc, *page, "advanced", "Advanced");
        OFX::PushButtonParamDescriptor* ref = desc.definePushButtonParam(kPRefresh);
        ref->setLabel(ck::tr("Refresh now"));
        ref->setHint(ck::tr("The status and the viewer update by themselves while the key runs. Press this if they "
                     "ever seem stuck."));
        adv.add(*ref);
    }

    OFX::IntParamDescriptor* tick = desc.defineIntParam(kPTick);
    tick->setLabel("Refresh");
    tick->setIsSecret(true);
    tick->setAnimates(false);
    tick->setIsPersistant(false);
    tick->setDefault(0);
}

OFX::ImageEffect* CorridorKeyPassFactory::createInstance(OfxImageEffectHandle h, OFX::ContextEnum) {
    return new CorridorKeyPass(h);
}

OFX::PluginFactory* makePassFactory() {
    static CorridorKeyPassFactory p(kPassId, 1, 2);
    return &p;
}
