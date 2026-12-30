#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Eq.h"

namespace {
using Apvts = juce::AudioProcessorValueTreeState;

const char* const ids[] = { "lowBoost", "lowCut", "lowSel", "highBoost", "bandwidth", "highSel",
                            "highCut", "cutSel", "output", "eqIn", "limiter", "power", "threshold" };
enum { pLowBoost, pLowCut, pLowSel, pHighBoost, pBandwidth, pHighSel, pHighCut, pCutSel,
       pOutput, pEqIn, pLimiter, pPower, pThreshold, numParams };

Apvts::ParameterLayout layout() {
    Apvts::ParameterLayout l;
    auto knob = [&](const char* id, const char* name, float lo, float hi, float def) {
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name,
              juce::NormalisableRange<float>(lo, hi, 1.0f), def));   // whole steps only
    };
    auto choice = [&](const char* id, const char* name, juce::StringArray c, int def) {
        l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{id, 1}, name, c, def));
    };
    knob("lowBoost", "LF Boost", 0, 10, 0);
    knob("lowCut", "LF Atten", 0, 10, 0);
    choice("lowSel", "LF Freq", {"20", "30", "60", "90", "120"}, 2);
    knob("highBoost", "HF Boost", 0, 10, 0);
    // whole steps; 5 sits at twelve o'clock: 1..5 fills the left half, 5..10 the right
    juce::NormalisableRange<float> bw(1.0f, 10.0f,
        [](float, float, float p) { return p < 0.5f ? 1.0f + 8.0f * p : 5.0f + 10.0f * (p - 0.5f); },
        [](float, float, float v) { return v < 5.0f ? (v - 1.0f) / 8.0f : 0.5f + (v - 5.0f) / 10.0f; },
        [](float lo, float hi, float v) { return juce::jlimit(lo, hi, std::round(v)); });
    bw.interval = 1.0f;
    l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"bandwidth", 1}, "Bandwidth", bw, 5.0f));
    choice("highSel", "HF Freq", {"1k", "1.5k", "2k", "3k", "4k", "5k", "8k", "10k", "12k", "14k", "16k"}, 3);
    knob("highCut", "HF Atten", 0, 10, 0);
    choice("cutSel", "Atten Freq", {"4k", "8k", "12k", "16k", "20k"}, 2);
    knob("output", "Output dB", -24, 12, 0);
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"eqIn", 1}, "In", true));
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"limiter", 2}, "Limiter", false));
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"power", 2}, "Power", true));
    knob("threshold", "Threshold dB", -18, 0, 0);
    return l;
}

class Processor : public juce::AudioProcessor {
public:
    Processor() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo(), true)
                                                  .withOutput("Out", juce::AudioChannelSet::stereo(), true)),
                  state(*this, &undo, "state", layout()) {
        for (int i = 0; i < numParams; ++i) raw[i] = state.getRawParameterValue(ids[i]);
    }

    const juce::String getName() const override { return "ManleyLike EQ"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.2; }
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        const auto out = b.getMainOutputChannelSet();
        return out == b.getMainInputChannelSet()
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay(double sr, int samples) override {
        // Run the model at 176.4/192 kHz: 4x at 44.1/48, 2x at 88.2/96, 1x above.
        const int stages = sr <= 50000 ? 2 : sr <= 100000 ? 1 : 0;
        os = std::make_unique<juce::dsp::Oversampling<float>>((size_t) getTotalNumOutputChannels(), (size_t) stages,
              juce::dsp::Oversampling<float>::filterHalfBandFIREquiripple, true, true);
        os->initProcessing((size_t) samples);
        maxBlock = samples;
        rate = sr * (1 << stages);
        for (auto& c : channels) c.prepare(rate);
        limiter.prepare(rate);
        meter = 0;
        for (int i = 0; i < numParams; ++i) current[i] = raw[i]->load();
        setLatencySamples(juce::roundToInt(os->getLatencyInSamples()));
    }
    void releaseResources() override {}
    void reset() override {
        if (os) os->reset();
        for (auto& c : channels) c.prepare(rate);
        limiter.prepare(rate);
    }

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        juce::dsp::AudioBlock<float> all(buffer);
        for (size_t start = 0; start < all.getNumSamples(); start += (size_t) maxBlock) {
            auto block = all.getSubBlock(start, juce::jmin((size_t) maxBlock, all.getNumSamples() - start));
            auto up = os->processSamplesUp(block);
            const size_t n = up.getNumSamples(), step = 64;
            for (size_t pos = 0; pos < n; pos += step) process(up, pos, juce::jmin(step, n - pos));
            os->processSamplesDown(block);
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& d) override {
        auto tree = state.copyState();
        if (auto xml = tree.createXml()) copyXmlToBinary(*xml, d);
    }
    void setStateInformation(const void* data, int size) override {
        if (auto xml = getXmlFromBinary(data, size)) {
            auto tree = juce::ValueTree::fromXml(*xml);
            if (!tree.isValid()) return;
            state.replaceState(tree);
        }
    }

    juce::UndoManager undo;
    Apvts state;
    std::atomic<float> meter { 0 };

private:
    void process(juce::dsp::AudioBlock<float>& up, size_t pos, size_t len) {
        // glide continuous controls to avoid zipper noise; switches jump
        const float glide = 1.0f - std::exp(-(float) len / (float) (0.02 * rate));
        for (int i = 0; i < numParams; ++i) {
            const float t = raw[i]->load();
            const bool isSwitch = i == pLowSel || i == pHighSel || i == pCutSel
                               || i == pEqIn || i == pLimiter || i == pPower;
            current[i] = isSwitch ? t : current[i] + glide * (t - current[i]);
        }
        // EQ In and Power bypass the whole plugin, limiter and output level included
        if (current[pPower] < 0.5f || current[pEqIn] < 0.5f) { meter = 0; limiterWas = false; return; }

        mleq::Settings s;
        s.lowBoost = current[pLowBoost]; s.lowCut = current[pLowCut]; s.lowSel = (int) current[pLowSel];
        s.highBoost = current[pHighBoost]; s.bandwidth = current[pBandwidth]; s.highSel = (int) current[pHighSel];
        s.highCut = current[pHighCut]; s.cutSel = (int) current[pCutSel];
        const auto design = mleq::design(s, rate);
        const double out = juce::Decibels::decibelsToGain((double) current[pOutput]);
        const bool limit = current[pLimiter] > 0.5f;
        limiter.setThreshold(current[pThreshold]);
        if (limit && !limiterWas) limiter.prepare(rate);
        limiterWas = limit;

        // signal order: EQ with tubes, iron and top-end roll-off -> limiter -> output level
        const int n = (int) juce::jmin((size_t) 2, up.getNumChannels());
        float* x[2] {};
        for (int ch = 0; ch < n; ++ch) x[ch] = up.getChannelPointer((size_t) ch) + pos;
        for (size_t i = 0; i < len; ++i) {
            double v[2] {};
            for (int ch = 0; ch < n; ++ch) v[ch] = channels[ch].run(design, x[ch][i], 1.0, true);
            if (limit) limiter.run(v, n);
            for (int ch = 0; ch < n; ++ch) x[ch][i] = (float) (out * v[ch]);
        }
        meter = limit ? (float) limiter.meterDb() : 0.0f;
    }

    std::atomic<float>* raw[numParams] {};
    float current[numParams] {};
    mleq::Channel channels[2];
    mleq::Limiter limiter;
    bool limiterWas = false;
    std::unique_ptr<juce::dsp::Oversampling<float>> os;
    double rate = 192000;
    int maxBlock = 512;
};

constexpr int kW = 1180, kH = 450;
const juce::Colour ink(0xffece8e0), plum(0xff322a33), bar(0xff141416);

class Look : public juce::LookAndFeel_V4 {
public:
    Look() {
        setColour(juce::TextButton::buttonColourId, juce::Colours::transparentBlack);
        setColour(juce::TextButton::textColourOffId, ink.withAlpha(0.85f));
    }
    void drawButtonBackground(juce::Graphics& g, juce::Button& b, const juce::Colour&, bool over, bool) override {
        if (over && b.isEnabled()) {
            g.setColour(juce::Colours::white.withAlpha(0.08f));
            g.fillRoundedRectangle(b.getLocalBounds().toFloat(), 6.0f);
        }
    }
    // Black knob with a bar pointer. Sliders named "sel" are stepped selectors.
    void drawRotarySlider(juce::Graphics& g, int x, int y, int w, int h, float pos,
                          float a0, float a1, juce::Slider& s) override {
        const auto c = juce::Rectangle<int>(x, y, w, h).toFloat().getCentre();
        if (s.getName() == "thr") { consoleKnob(g, c, a0 + pos * (a1 - a0)); return; }
        const float r = s.getName() == "sel" ? 27.0f : 33.0f;
        const float a = a0 + pos * (a1 - a0);
        g.setColour(juce::Colours::black.withAlpha(0.45f));
        g.fillEllipse(juce::Rectangle<float>(2 * r + 6, 2 * r + 6).withCentre(c.translated(2, 6)));
        g.setGradientFill({ juce::Colour(0xff3a383b), c.x - r, c.y - r, juce::Colour(0xff0b0a0c), c.x + r, c.y + r, false });
        g.fillEllipse(juce::Rectangle<float>(2 * r, 2 * r).withCentre(c));
        juce::Path grip;
        grip.addRoundedRectangle(-8.0f, -r - 2, 16.0f, 2 * r + 4, 6.0f);
        grip.applyTransform(juce::AffineTransform::rotation(a).translated(c));
        g.setColour(juce::Colour(0xff1d1b1f));
        g.fillPath(grip);
        g.setColour(juce::Colours::white.withAlpha(0.12f));
        g.strokePath(grip, juce::PathStrokeType(1.0f));
        g.setColour(ink);
        g.drawLine({ c.getPointOnCircumference(r * 0.25f, a), c.getPointOnCircumference(r, a) }, 3.0f);
    }
    // Vintage console knob: ribbed grey skirt, red cap, white pointer.
    static void consoleKnob(juce::Graphics& g, juce::Point<float> c, float a) {
        auto disc = [&](float r, juce::Colour top, juce::Colour bottom) {
            g.setGradientFill({ top, c.x - r * 0.5f, c.y - r, bottom, c.x + r * 0.5f, c.y + r, false });
            g.fillEllipse(juce::Rectangle<float>(2 * r, 2 * r).withCentre(c));
        };
        g.setColour(juce::Colours::black.withAlpha(0.4f));
        g.fillEllipse(juce::Rectangle<float>(72, 72).withCentre(c.translated(3, 7)));
        disc(34.0f, juce::Colour(0xffb9bec2), juce::Colour(0xff50555a));
        g.setColour(juce::Colour(0xff30353a));
        for (int i = 0; i < 36; ++i) {
            const float t = a + juce::MathConstants<float>::twoPi * (float) i / 36.0f;
            g.drawLine({ c.getPointOnCircumference(29.0f, t), c.getPointOnCircumference(34.0f, t) }, 1.6f);
        }
        disc(26.0f, juce::Colour(0xffd4d8da), juce::Colour(0xff6c7277));
        disc(20.0f, juce::Colour(0xffe2584a), juce::Colour(0xff86201a));
        g.setColour(juce::Colours::white);
        g.drawLine({ c.getPointOnCircumference(3.0f, a), c.getPointOnCircumference(26.0f, a) }, 3.0f);
    }
};

// Square illuminated push button for the limiter.
class LimiterButton : public juce::Button {
public:
    LimiterButton() : juce::Button("Limiter") { setClickingTogglesState(true); }
    void paintButton(juce::Graphics& g, bool over, bool down) override {
        auto r = getLocalBounds().toFloat().reduced(2.0f);
        g.setColour(juce::Colour(0xff111214));
        g.fillRoundedRectangle(r, 4.0f);
        auto cap = r.reduced(5.0f).translated(0.0f, down ? 1.0f : 0.0f);
        auto col = getToggleState() ? juce::Colour(0xffd9503c) : juce::Colour(0xff8d918f);
        if (over) col = col.brighter(0.15f);
        g.setGradientFill({ col.brighter(0.25f), 0, cap.getY(), col.darker(0.35f), 0, cap.getBottom(), false });
        g.fillRoundedRectangle(cap, 3.0f);
        g.setColour(getToggleState() ? juce::Colours::white : juce::Colour(0xff16171a));
        g.setFont(juce::FontOptions(14.0f, juce::Font::bold));
        g.drawText("LIMIT", cap, juce::Justification::centred);
    }
};

// Metal toggle switch, up = on.
class Toggle : public juce::Button {
public:
    Toggle() : juce::Button("toggle") { setClickingTogglesState(true); }
    void paintButton(juce::Graphics& g, bool, bool) override {
        const auto c = getLocalBounds().toFloat().getCentre();
        g.setColour(juce::Colour(0xff8c8a86));
        g.fillEllipse(juce::Rectangle<float>(22, 22).withCentre(c));
        const auto tip = c.translated(0, getToggleState() ? -11.0f : 11.0f);
        g.setColour(juce::Colour(0xffd8d5ce));
        g.drawLine({ c, tip }, 7.0f);
        g.fillEllipse(juce::Rectangle<float>(11, 11).withCentre(tip));
    }
};

class PowerButton : public juce::Button {
public:
    PowerButton() : juce::Button("power") { setClickingTogglesState(true); }
    void paintButton(juce::Graphics& g, bool, bool) override {
        const auto c = getLocalBounds().toFloat().getCentre();
        g.setColour(getToggleState() ? juce::Colour(0xff7fa8ff) : juce::Colour(0xff66666c));
        juce::Path p;
        p.addCentredArc(c.x, c.y, 10, 10, 0, 0.65f, juce::MathConstants<float>::twoPi - 0.65f, true);
        g.strokePath(p, juce::PathStrokeType(2.4f));
        g.drawLine(c.x, c.y - 13, c.x, c.y - 2, 2.4f);
    }
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer {
    struct Knob {
        const char* id; const char* title; int x, y;
        juce::StringArray marks;    // printed around the dial
        bool selector;
    };
public:
    explicit Editor(Processor& p) : AudioProcessorEditor(p), proc(p) {
        setLookAndFeel(&look);
        const juce::StringArray ten { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10" };
        auto choices = [&](const char* id) {
            return dynamic_cast<juce::AudioParameterChoice*>(p.state.getParameter(id))->choices;
        };
        defs = {
            { "lowSel",    "LOW\nFREQUENCY",  95,  175, choices("lowSel"),  true  },
            { "lowBoost",  "LOW BOOST",       213, 175, ten,                false },
            { "lowCut",    "LOW ATTEN",       331, 175, ten,                false },
            { "highSel",   "HIGH\nFREQUENCY", 464, 175, choices("highSel"), true  },
            { "highBoost", "HIGH BOOST",      587, 175, ten,                false },
            { "bandwidth", "BANDWIDTH",       705, 175, { "1", "2", "3", "4", "5", "6", "7", "8", "9", "10" }, false },
            { "highCut",   "HIGH ATTEN",      823, 175, ten,                false },
            { "cutSel",    "ATTEN SEL",       940, 175, choices("cutSel"),  true  },
            { "threshold", "THRESHOLD dB",    400, 372, { "-18", "", "", "-12", "", "", "-6", "", "", "0" }, false },
            { "output",    "OUTPUT dB",       940, 372, { "-24", "", "", "-15", "", "", "-6", "", "0", "", "", "9", "12" }, false },
        };
        for (auto& d : defs) {
            auto* s = knobs.add(new juce::Slider(juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::NoTextBox));
            s->setName(juce::String(d.id) == "threshold" ? "thr" : d.selector ? "sel" : "knob");
            s->setRotaryParameters(juce::MathConstants<float>::pi * 1.25f, juce::MathConstants<float>::pi * 2.75f, true);
            s->setPopupDisplayEnabled(!d.selector, false, this);
            s->setBounds(juce::Rectangle<int>(96, 96).withCentre({ d.x, d.y }));
            addAndMakeVisible(s);
            links.add(new Apvts::SliderAttachment(p.state, d.id, *s));
            if (auto* param = dynamic_cast<juce::RangedAudioParameter*>(p.state.getParameter(d.id)))
                s->setDoubleClickReturnValue(true, param->convertFrom0to1(param->getDefaultValue()));
        }
        auto add = [&](juce::Component& c, juce::Rectangle<int> r) { c.setBounds(r); addAndMakeVisible(c); };
        add(eqIn,    { 1053, 194, 30, 44 });
        add(limit,   { 508, 338, 68, 68 });
        add(power,   { kW - 46, 6, 32, 32 });
        eqLink    = std::make_unique<Apvts::ButtonAttachment>(p.state, "eqIn", eqIn);
        limitLink = std::make_unique<Apvts::ButtonAttachment>(p.state, "limiter", limit);
        powerLink = std::make_unique<Apvts::ButtonAttachment>(p.state, "power", power);

        add(undo,  { 14, 7, 56, 30 });   add(redo, { 74, 7, 56, 30 });
        add(slotA, { 880, 7, 34, 30 });  add(slotB, { 918, 7, 34, 30 });
        add(copy,  { 966, 7, 58, 30 });  add(paste, { 1030, 7, 62, 30 });
        undo.onClick = [this] { proc.undo.undo(); };
        redo.onClick = [this] { proc.undo.redo(); };
        slotA.onClick = [this] { select(0); };
        slotB.onClick = [this] { select(1); };
        copy.onClick = [this] { clipboard = snapshot(); };
        paste.onClick = [this] { apply(clipboard); };
        slots[0] = slots[1] = snapshot();
        timerCallback();
        startTimerHz(30);
        setSize(kW, kH);
    }
    ~Editor() override { setLookAndFeel(nullptr); }

    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff202022));
        g.setColour(bar);
        g.fillRect(0, 0, kW, 44);
        rack(g, { 6, 58, kW - 12, 206 });
        rack(g, { 6, 270, kW - 12, 174 });

        const juce::Rectangle<float> module(318.0f, 280.0f, 544.0f, 154.0f);
        g.setGradientFill({ juce::Colour(0xff66788a), 0, module.getY(), juce::Colour(0xff44525f), 0, module.getBottom(), false });
        g.fillRoundedRectangle(module, 4.0f);
        g.setColour(juce::Colours::black.withAlpha(0.5f));
        g.drawRoundedRectangle(module, 4.0f, 1.5f);
        for (float x : { module.getX() + 13, module.getRight() - 13 })
            for (float y : { module.getY() + 13, module.getBottom() - 13 }) screw(g, x, y, 6.0f, x + y);

        g.setColour(ink.withAlpha(0.8f));
        for (int x : { 397, 1000 }) g.fillRect(x, 92, 1, 154);
        for (size_t i = 0; i < defs.size(); ++i) dial(g, defs[i]);

        g.setColour(ink);
        g.setFont(juce::FontOptions(32.0f, juce::Font::bold));
        g.drawText("ML EQ", 1008, 96, 120, 34, juce::Justification::centred);
        g.setFont(juce::FontOptions(12.0f));
        g.drawText("PROGRAM EQUALIZER", 1004, 130, 128, 16, juce::Justification::centred);
        const bool on = eqIn.getToggleState() && power.getToggleState();
        g.setColour(on ? juce::Colour(0xffb6f25a) : juce::Colour(0xff39402c));
        g.fillEllipse(1060, 156, 16, 16);
        text(g, "EQ IN", 1068, 184);
        text(g, "BYPASS", 1068, 245);
        text(g, "LIMITER", 542, 324);
        text(g, "50 ms", 542, 421);

        meterFace(g, { 624.0f, 294.0f, 204.0f, 126.0f });
    }

private:
    using Values = std::array<float, numParams>;

    static void text(juce::Graphics& g, const juce::String& t, int cx, int cy) {
        g.setColour(ink);
        g.setFont(juce::FontOptions(13.0f));
        g.drawText(t, cx - 70, cy - 8, 140, 16, juce::Justification::centred);
    }
    // Gain reduction meter: rests at 0 on the left and swings right, ballistics of a PPM.
    void meterFace(juce::Graphics& g, juce::Rectangle<float> box) const {
        g.setColour(juce::Colours::black.withAlpha(0.35f));
        g.fillRoundedRectangle(box.translated(2, 4), 8.0f);
        g.setGradientFill({ juce::Colour(0xff34373a), 0, box.getY(), juce::Colour(0xff08090a), 0, box.getBottom(), false });
        g.fillRoundedRectangle(box, 8.0f);
        const auto face = box.reduced(9.0f);
        g.setGradientFill({ juce::Colour(0xfff6f0da), 0, face.getY(), juce::Colour(0xffd9d0b0), 0, face.getBottom(), false });
        g.fillRoundedRectangle(face, 3.0f);
        const juce::Point<float> pivot(face.getCentreX(), face.getBottom() + 14.0f);
        const float radius = 90.0f, sweep = 0.80f;
        auto angle = [&](float db) { return -sweep + 2.0f * sweep * juce::jlimit(0.0f, 20.0f, db) / 20.0f; };
        const juce::Colour print(0xff221c14);
        g.setColour(print);
        juce::Path arc;
        arc.addCentredArc(pivot.x, pivot.y, radius, radius, 0, -sweep, sweep, true);
        g.strokePath(arc, juce::PathStrokeType(1.4f));
        g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
        for (int db = 0; db <= 20; db += 2) {
            const float a = angle((float) db);
            const bool major = db % 4 == 0;
            g.drawLine({ pivot.getPointOnCircumference(radius, a),
                         pivot.getPointOnCircumference(radius + (major ? 8.0f : 4.0f), a) }, major ? 1.6f : 1.0f);
            if (major)
                g.drawText(juce::String(db), juce::Rectangle<float>(22, 12)
                               .withCentre(pivot.getPointOnCircumference(radius + 15.0f, a)),
                           juce::Justification::centred);
        }
        g.drawText("GAIN REDUCTION dB", face.withTrimmedTop(56).withHeight(14), juce::Justification::centred);
        juce::Graphics::ScopedSaveState clip(g);
        g.reduceClipRegion(face.toNearestInt());
        g.setColour(juce::Colour(0xffb02a1c));
        g.drawLine({ pivot, pivot.getPointOnCircumference(radius + 6.0f, angle(shownGr)) }, 1.8f);
        g.setColour(print);
        g.fillEllipse(juce::Rectangle<float>(34, 34).withCentre(pivot));
    }
    static void rack(juce::Graphics& g, juce::Rectangle<int> r) {
        g.setGradientFill({ juce::Colour(0xffa9a59f), 0, (float) r.getY(), juce::Colour(0xff6f6b67), 0, (float) r.getBottom(), false });
        g.fillRoundedRectangle(r.toFloat(), 5.0f);
        g.setColour(plum);
        g.fillRoundedRectangle(r.reduced(36, 12).toFloat(), 6.0f);
        for (int x : { r.getX() + 19, r.getRight() - 19 })
            for (int y : { r.getY() + 24, r.getBottom() - 24 })
                screw(g, (float) x, (float) y, 12.0f, (float) (x + 3 * y));
    }
    // Domed pan-head screw on a washer, with a recessed cross.
    static void screw(juce::Graphics& g, float x, float y, float r, float seed) {
        const juce::Point<float> c(x, y);
        auto circle = [&](float rad, juce::Point<float> at) { return juce::Rectangle<float>(2 * rad, 2 * rad).withCentre(at); };
        g.setColour(juce::Colours::black.withAlpha(0.45f));
        g.fillEllipse(circle(r * 1.22f, c.translated(r * 0.15f, r * 0.3f)));
        g.setGradientFill({ juce::Colour(0xffe6e3dd), x - r, y - r, juce::Colour(0xff4a4744), x + r, y + r, false });
        g.fillEllipse(circle(r * 1.15f, c));
        g.setColour(juce::Colour(0xff17161a));
        g.fillEllipse(circle(r * 0.92f, c));
        g.setGradientFill({ juce::Colour(0xff8d8a90), x - r * 0.35f, y - r * 0.45f, juce::Colour(0xff121114), x + r * 0.6f, y + r * 0.8f, true });
        g.fillEllipse(circle(r * 0.84f, c));
        const auto turn = juce::AffineTransform::rotation(std::fmod(seed * 0.13f, 1.5f)).translated(x, y);
        juce::Path cross;
        cross.addRoundedRectangle(-r * 0.55f, -r * 0.13f, r * 1.1f, r * 0.26f, r * 0.08f);
        cross.addRoundedRectangle(-r * 0.13f, -r * 0.55f, r * 0.26f, r * 1.1f, r * 0.08f);
        g.setColour(juce::Colours::white.withAlpha(0.35f));
        g.fillPath(cross, turn.translated(0.0f, r * 0.09f));
        g.setColour(juce::Colour(0xff050506));
        g.fillPath(cross, turn);
        g.setColour(juce::Colours::white.withAlpha(0.45f));
        g.fillEllipse(circle(r * 0.13f, c.translated(-r * 0.38f, -r * 0.45f)));
    }
    void dial(juce::Graphics& g, const Knob& k) const {
        g.setColour(ink);
        g.setFont(juce::FontOptions(14.0f));
        g.drawFittedText(k.title, k.x - 65, k.y - 87, 130, 32, juce::Justification::centred, 2);
        const juce::Point<float> c((float) k.x, (float) k.y);
        const int n = k.marks.size();
        const float r = k.selector ? 34.0f : 39.0f;
        g.setFont(juce::FontOptions(11.0f));
        for (int i = 0; i < n; ++i) {
            float pos = (float) i / (float) (n - 1);
            if (juce::String(k.id) == "bandwidth")
                pos = proc.state.getParameter(k.id)->convertTo0to1((float) (i + 1));
            const float a = juce::MathConstants<float>::pi * (1.25f + 1.5f * pos);
            g.drawLine({ c.getPointOnCircumference(r, a), c.getPointOnCircumference(r + 4, a) }, 1.2f);
            const auto t = c.getPointOnCircumference(r + 13, a);
            g.drawText(k.marks[i], juce::Rectangle<float>(28, 12).withCentre(t), juce::Justification::centred);
        }
    }

    Values snapshot() const {
        Values v {};
        for (int i = 0; i < numParams; ++i) v[(size_t) i] = proc.state.getParameter(ids[i])->getValue();
        return v;
    }
    void apply(const Values& v) {
        proc.undo.beginNewTransaction();
        for (int i = 0; i < numParams; ++i) proc.state.getParameter(ids[i])->setValueNotifyingHost(v[(size_t) i]);
    }
    void select(int s) {
        if (s == slot) return;
        slots[slot] = snapshot();
        slot = s;
        apply(slots[s]);
    }
    void timerCallback() override {
        if (!juce::ModifierKeys::currentModifiers.isAnyMouseButtonDown()) proc.undo.beginNewTransaction();
        undo.setEnabled(proc.undo.canUndo());
        redo.setEnabled(proc.undo.canRedo());
        slotA.setAlpha(slot == 0 ? 1.0f : 0.4f);
        slotB.setAlpha(slot == 1 ? 1.0f : 0.4f);
        shownGr = proc.meter.load();   // ballistics are applied in the limiter
        repaint();
    }

    Processor& proc;
    Look look;
    std::vector<Knob> defs;
    juce::OwnedArray<juce::Slider> knobs;
    juce::OwnedArray<Apvts::SliderAttachment> links;
    Toggle eqIn;
    LimiterButton limit;
    PowerButton power;
    std::unique_ptr<Apvts::ButtonAttachment> eqLink, limitLink, powerLink;
    juce::TextButton undo { "Undo" }, redo { "Redo" }, slotA { "A" }, slotB { "B" }, copy { "Copy" }, paste { "Paste" };
    Values slots[2], clipboard = snapshot();
    int slot = 0;
    float shownGr = 0;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
} // namespace

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
