#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Eq.h"
#include <BinaryData.h>

namespace {
using Apvts = juce::AudioProcessorValueTreeState;

const char* const ids[] = { "lowBoost", "lowCut", "lowSel", "highBoost", "bandwidth", "highSel",
                            "highCut", "cutSel", "output", "eqIn", "limiter", "threshold" };
enum { pLowBoost, pLowCut, pLowSel, pHighBoost, pBandwidth, pHighSel, pHighCut, pCutSel,
       pOutput, pEqIn, pLimiter, pThreshold, numParams };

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
    knob("threshold", "Threshold dB", -18, 0, 0);
    return l;
}

class Processor : public juce::AudioProcessor {
public:
    Processor() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo(), true)
                                                  .withOutput("Out", juce::AudioChannelSet::stereo(), true)),
                  state(*this, nullptr, "state", layout()) {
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

    Apvts state;
    std::atomic<float> meter { 0 };

private:
    void process(juce::dsp::AudioBlock<float>& up, size_t pos, size_t len) {
        // glide continuous controls to avoid zipper noise; switches jump
        const float glide = 1.0f - std::exp(-(float) len / (float) (0.02 * rate));
        for (int i = 0; i < numParams; ++i) {
            const float t = raw[i]->load();
            const bool isSwitch = i == pLowSel || i == pHighSel || i == pCutSel
                               || i == pEqIn || i == pLimiter;
            current[i] = isSwitch ? t : current[i] + glide * (t - current[i]);
        }
        // EQ In bypasses the whole plugin, limiter and output level included
        if (current[pEqIn] < 0.5f) { meter = 0; limiterWas = false; return; }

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

// The artwork is rendered by tools/render_ui.py. Everything below is laid out in the
// renderer's design units; the whole panel is scaled to the window by one transform.
constexpr int kDesignW = 2163, kDesignH = 712;
constexpr int kW = 1180, kH = 388;

juce::Image art(const char* data, int size) { return juce::ImageCache::getFromMemory(data, size); }
#define ART(name) art(BinaryData::name##_png, BinaryData::name##_pngSize)

// Vertical strip of square frames; draws frame i over the whole of the target.
void frame(juce::Graphics& g, const juce::Image& strip, int i, juce::Rectangle<int> to) {
    const int side = strip.getWidth(), last = strip.getHeight() / side - 1;
    g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);
    g.drawImage(strip, to.getX(), to.getY(), to.getWidth(), to.getHeight(),
                0, side * juce::jlimit(0, last, i), side, side);
}

// A knob with one rendered frame per step, so its light and shadow stay put while it turns.
class Knob : public juce::Slider {
public:
    explicit Knob(juce::Image s) : juce::Slider(RotaryHorizontalVerticalDrag, NoTextBox), strip(std::move(s)) {}
    void paint(juce::Graphics& g) override {
        frame(g, strip, juce::roundToInt(getValue() - getMinimum()), getLocalBounds());
    }
    bool hitTest(int x, int y) override {
        return juce::Point<int>(x, y).getDistanceFrom(getLocalBounds().getCentre()) <= getWidth() * 2 / 5;
    }
private:
    juce::Image strip;
};

// Square illuminated red push button.
class LimiterButton : public juce::Button {
public:
    LimiterButton() : juce::Button("Limiter") { setClickingTogglesState(true); }
    void paintButton(juce::Graphics& g, bool over, bool down) override {
        const auto r = getLocalBounds().translated(0, down ? 3 : 0);
        frame(g, strip, getToggleState() ? 1 : 0, r);
        g.setFont(juce::FontOptions(32.0f, juce::Font::bold));
        g.setColour(getToggleState() ? juce::Colours::white : juce::Colour(over ? 0xffe8c8c0 : 0xffc9a49c));
        g.drawText("LIMIT", r, juce::Justification::centred);
    }
private:
    juce::Image strip = ART(limit);
};

// EQ In lamp with the bypass push button under it.
class BypassButton : public juce::Button {
public:
    BypassButton() : juce::Button("EQ In") { setClickingTogglesState(true); }
    void paintButton(juce::Graphics& g, bool, bool down) override {
        const bool on = getToggleState();
        const juce::Point<int> light(getWidth() / 2, 30);   // panel y = 166
        if (on) {
            g.setGradientFill({ juce::Colour(0x709dff55), light.toFloat(),
                                juce::Colour(0x009dff55), light.translated(30, 0).toFloat(), true });
            g.fillEllipse(juce::Rectangle<int>(60, 60).withCentre(light).toFloat());
        }
        frame(g, lamp, on ? 1 : 0, juce::Rectangle<int>(60, 60).withCentre(light));
        frame(g, cap, 0, juce::Rectangle<int>(80, 80).withCentre({ getWidth() / 2, down ? 115 : 113 }));
    }
private:
    juce::Image lamp = ART(lamp), cap = ART(bypass);
};

// Gain reduction needle: rests at 0 on the left and swings right, ballistics of a PPM.
// The dial itself is part of the panel; this draws the needle and the glass over it.
class Meter : public juce::Component {
public:
    static constexpr int x = 1177, y = 383, w = 416, h = 205;
    Meter() { setInterceptsMouseClicks(false, false); }
    void set(float db) {
        if (std::abs(db - shown) > 0.02f) { shown = db; repaint(); }
    }
    void paint(juce::Graphics& g) override {
        const juce::Point<float> pivot(1385.0f - x, 644.0f - y);
        const float sweep = 0.80f, a = -sweep + 2.0f * sweep * juce::jlimit(0.0f, 20.0f, shown) / 20.0f;
        const auto tip = pivot.getPointOnCircumference(214.0f, a);
        g.setColour(juce::Colours::black.withAlpha(0.22f));
        g.drawLine({ pivot.translated(7, 9), tip.translated(7, 9) }, 4.5f);
        juce::Path needle;
        needle.addTriangle(pivot.getPointOnCircumference(5.0f, a - 1.57f), tip,
                           pivot.getPointOnCircumference(5.0f, a + 1.57f));
        g.setColour(juce::Colour(0xffa82216));
        g.fillPath(needle);
        juce::Path glare;
        glare.addQuadrilateral(0.0f, 0.0f, w * 0.52f, 0.0f, w * 0.24f, (float) h, 0.0f, (float) h);
        g.setGradientFill({ juce::Colours::white.withAlpha(0.17f), 0, 0,
                            juce::Colours::white.withAlpha(0.02f), w * 0.3f, (float) h, false });
        g.fillPath(glare);
    }
private:
    float shown = 0;
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer {
    struct Panel : juce::Component {
        juce::Image image = ART(panel);
        void paint(juce::Graphics& g) override {
            g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);
            g.drawImage(image, getLocalBounds().toFloat());
        }
    };
    struct Def { const char* id; juce::Image strip; int x, y, side; };
public:
    explicit Editor(Processor& p) : AudioProcessorEditor(p), proc(p) {
        panel.setBounds(0, 0, kDesignW, kDesignH);
        panel.setTransform(juce::AffineTransform::scale((float) kW / kDesignW, (float) kH / kDesignH));
        addAndMakeVisible(panel);

        const Def defs[] = {
            { "lowSel",    ART(sel5),       190, 191, 180 },
            { "lowBoost",  ART(knob),       418, 191, 200 },
            { "lowCut",    ART(knob),       648, 191, 200 },
            { "highSel",   ART(sel11),      913, 191, 180 },
            { "highBoost", ART(knob),      1140, 191, 200 },
            { "bandwidth", ART(bandwidth), 1352, 191, 200 },
            { "highCut",   ART(knob),      1578, 191, 200 },
            { "cutSel",    ART(sel5),      1788, 191, 180 },
            { "threshold", ART(threshold),  732, 522, 236 },
            { "output",    ART(output),    1890, 522, 236 },
        };
        for (const auto& d : defs) {
            auto* s = knobs.add(new Knob(d.strip));
            const bool selector = juce::String(d.id).endsWith("Sel");
            s->setRotaryParameters(juce::MathConstants<float>::pi * 1.25f, juce::MathConstants<float>::pi * 2.75f, true);
            s->setPopupDisplayEnabled(!selector, false, this);
            s->setBounds(juce::Rectangle<int>(d.side, d.side).withCentre({ d.x, d.y }));
            panel.addAndMakeVisible(s);
            links.add(new Apvts::SliderAttachment(p.state, d.id, *s));
            if (auto* param = dynamic_cast<juce::RangedAudioParameter*>(p.state.getParameter(d.id)))
                s->setDoubleClickReturnValue(true, param->convertFrom0to1(param->getDefaultValue()));
        }
        auto add = [&](juce::Component& c, juce::Rectangle<int> r) { c.setBounds(r); panel.addAndMakeVisible(c); };
        add(limit,  juce::Rectangle<int>(150, 150).withCentre({ 1007, 503 }));
        add(bypass, { 1958, 136, 80, 150 });
        add(meter,  { Meter::x, Meter::y, Meter::w, Meter::h });
        eqLink    = std::make_unique<Apvts::ButtonAttachment>(p.state, "eqIn", bypass);
        limitLink = std::make_unique<Apvts::ButtonAttachment>(p.state, "limiter", limit);
        startTimerHz(30);
        setSize(kW, kH);
    }

private:
    void timerCallback() override { meter.set(proc.meter.load()); }   // ballistics are applied in the limiter

    Processor& proc;
    Panel panel;
    juce::OwnedArray<Knob> knobs;
    juce::OwnedArray<Apvts::SliderAttachment> links;
    BypassButton bypass;
    LimiterButton limit;
    Meter meter;
    std::unique_ptr<Apvts::ButtonAttachment> eqLink, limitLink;
};
#undef ART

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
} // namespace

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
