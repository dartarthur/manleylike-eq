#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Eq.h"

namespace {
using Apvts = juce::AudioProcessorValueTreeState;

const char* const ids[] = { "lowBoost", "lowCut", "lowSel", "highBoost", "bandwidth", "highSel",
                            "highCut", "cutSel", "drive", "output", "eqIn", "analog" };
constexpr int numParams = 12;

struct Preset { const char* name; float v[numParams]; };
const Preset presets[] = {
    { "Default", { 0, 0, 2, 0, 5, 3, 0, 2, 0, 0, 1, 1 } },
    { "Kick",    { 5, 0, 0, 10, 5, 2, 0, 2, 0, 0, 1, 1 } },
    { "Snare",   { 7, 0, 4, 7, 5, 3, 0, 2, 0, 0, 1, 1 } },
};
constexpr int numPresets = 3;

Apvts::ParameterLayout layout() {
    Apvts::ParameterLayout l;
    auto knob = [&](const char* id, const char* name, float lo, float hi, float def) {
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name,
              juce::NormalisableRange<float>(lo, hi, 0.01f), def));
    };
    auto choice = [&](const char* id, const char* name, juce::StringArray c, int def) {
        l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{id, 1}, name, c, def));
    };
    knob("lowBoost", "LF Boost", 0, 10, 0);
    knob("lowCut", "LF Atten", 0, 10, 0);
    choice("lowSel", "LF Freq", {"20", "30", "60", "90", "120"}, 2);
    knob("highBoost", "HF Boost", 0, 10, 0);
    knob("bandwidth", "Bandwidth", 1, 10, 5);
    choice("highSel", "HF Freq", {"1k", "1.5k", "2k", "3k", "4k", "5k", "8k", "10k", "12k", "14k", "16k"}, 3);
    knob("highCut", "HF Atten", 0, 10, 0);
    choice("cutSel", "Atten Freq", {"4k", "8k", "12k", "16k", "20k"}, 2);
    knob("drive", "Drive dB", -12, 18, 0);
    knob("output", "Output dB", -24, 12, 0);
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"eqIn", 1}, "In", true));
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"analog", 1}, "Tubes + Iron", true));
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

    void prepareToPlay(double sr, int blockSize) override {
        // Run the model at 176.4/192 kHz: 4x at 44.1/48, 2x at 88.2/96, 1x above.
        const int stages = sr <= 50000 ? 2 : sr <= 100000 ? 1 : 0;
        os = std::make_unique<juce::dsp::Oversampling<float>>((size_t) getTotalNumOutputChannels(), (size_t) stages,
              juce::dsp::Oversampling<float>::filterHalfBandFIREquiripple, true, true);
        os->initProcessing((size_t) blockSize);
        maxBlock = blockSize;
        rate = sr * (1 << stages);
        for (auto& c : channels) c.prepare(rate);
        for (int i = 0; i < numParams; ++i) current[i] = raw[i]->load();
        setLatencySamples(juce::roundToInt(os->getLatencyInSamples()));
    }
    void releaseResources() override {}
    void reset() override {
        if (os) os->reset();
        for (auto& c : channels) c.prepare(rate);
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

    int getNumPrograms() override { return numPresets; }
    int getCurrentProgram() override { return program; }
    void setCurrentProgram(int i) override {
        if (i < 0 || i >= numPresets) return;
        program = i;
        for (int p = 0; p < numParams; ++p) {
            auto* param = state.getParameter(ids[p]);
            param->setValueNotifyingHost(param->convertTo0to1(presets[i].v[p]));
        }
    }
    const juce::String getProgramName(int i) override { return presets[juce::jlimit(0, numPresets - 1, i)].name; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& d) override {
        auto tree = state.copyState();
        tree.setProperty("program", program, nullptr);
        if (auto xml = tree.createXml()) copyXmlToBinary(*xml, d);
    }
    void setStateInformation(const void* data, int size) override {
        if (auto xml = getXmlFromBinary(data, size)) {
            auto tree = juce::ValueTree::fromXml(*xml);
            if (!tree.isValid()) return;
            program = juce::jlimit(0, numPresets - 1, (int) tree.getProperty("program", 0));
            state.replaceState(tree);
        }
    }

    Apvts state;

private:
    void process(juce::dsp::AudioBlock<float>& up, size_t pos, size_t len) {
        // glide continuous controls to avoid zipper noise; switches jump
        const float glide = 1.0f - std::exp(-(float) len / (float) (0.02 * rate));
        for (int i = 0; i < numParams; ++i) {
            const float t = raw[i]->load();
            const bool isSwitch = i == 2 || i == 5 || i == 7 || i >= 10;
            current[i] = isSwitch ? t : current[i] + glide * (t - current[i]);
        }
        mleq::Settings s;
        s.lowBoost = current[0]; s.lowCut = current[1]; s.lowSel = (int) current[2];
        s.highBoost = current[3]; s.bandwidth = current[4]; s.highSel = (int) current[5];
        s.highCut = current[6]; s.cutSel = (int) current[7];
        const auto design = mleq::design(s, rate);
        const double drive = juce::Decibels::decibelsToGain((double) current[8]);
        const double out = juce::Decibels::decibelsToGain((double) current[9]);
        if (current[10] < 0.5f) return;
        const bool analog = current[11] > 0.5f;
        for (size_t ch = 0; ch < juce::jmin((size_t) 2, up.getNumChannels()); ++ch) {
            auto* x = up.getChannelPointer(ch) + pos;
            for (size_t i = 0; i < len; ++i)
                x[i] = (float) (out * channels[ch].run(design, x[i], drive, analog));
        }
    }

    std::atomic<float>* raw[numParams] {};
    float current[numParams] {};
    mleq::Channel channels[2];
    std::unique_ptr<juce::dsp::Oversampling<float>> os;
    double rate = 192000;
    int maxBlock = 512, program = 0;
};

class Look : public juce::LookAndFeel_V4 {
public:
    Look() {
        setColour(juce::Slider::textBoxTextColourId, juce::Colour(0xffe8e2d6));
        setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        setColour(juce::ComboBox::backgroundColourId, juce::Colour(0xff17131a));
        setColour(juce::ComboBox::textColourId, juce::Colour(0xffe8e2d6));
        setColour(juce::ToggleButton::textColourId, juce::Colour(0xffe8e2d6));
    }
    void drawRotarySlider(juce::Graphics& g, int x, int y, int w, int h, float pos,
                          float a0, float a1, juce::Slider&) override {
        auto area = juce::Rectangle<int>(x, y, w, h).toFloat();
        const auto c = area.getCentre();
        const float r = juce::jmin(area.getWidth(), area.getHeight()) * 0.5f - 4.0f;
        g.setColour(juce::Colour(0xff9a93a0));
        for (int i = 0; i <= 10; ++i) {
            const float a = a0 + (a1 - a0) * (float) i / 10.0f;
            g.drawLine({ c.getPointOnCircumference(r - 2, a), c.getPointOnCircumference(r + 3, a) }, 1.2f);
        }
        g.setColour(juce::Colour(0xff0c0b0d));
        g.fillEllipse(juce::Rectangle<float>(2 * r - 10, 2 * r - 10).withCentre(c));
        g.setColour(juce::Colour(0xfff4efe4));
        const float a = a0 + pos * (a1 - a0);
        g.drawLine({ c.getPointOnCircumference(r * 0.25f, a), c.getPointOnCircumference(r - 7, a) }, 3.0f);
    }
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit Editor(Processor& p) : AudioProcessorEditor(p), proc(p) {
        setLookAndFeel(&look);
        const char* knobIds[] = { "lowBoost", "lowCut", "highBoost", "bandwidth", "highCut", "drive", "output" };
        const char* choiceIds[] = { "lowSel", "highSel", "cutSel" };
        for (int i = 0; i < 7; ++i) {
            knobs[i].setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            knobs[i].setTextBoxStyle(juce::Slider::TextBoxBelow, false, 70, 18);
            addAndMakeVisible(knobs[i]);
            knobLinks[i] = std::make_unique<Apvts::SliderAttachment>(p.state, knobIds[i], knobs[i]);
        }
        for (int i = 0; i < 3; ++i) {
            auto* c = dynamic_cast<juce::AudioParameterChoice*>(p.state.getParameter(choiceIds[i]));
            boxes[i].addItemList(c->choices, 1);
            addAndMakeVisible(boxes[i]);
            boxLinks[i] = std::make_unique<Apvts::ComboBoxAttachment>(p.state, choiceIds[i], boxes[i]);
        }
        in.setButtonText("In");
        analog.setButtonText("Tubes + Iron");
        addAndMakeVisible(in);
        addAndMakeVisible(analog);
        inLink = std::make_unique<Apvts::ButtonAttachment>(p.state, "eqIn", in);
        analogLink = std::make_unique<Apvts::ButtonAttachment>(p.state, "analog", analog);
        for (int i = 0; i < numPresets; ++i) preset.addItem(presets[i].name, i + 1);
        preset.onChange = [this] { proc.setCurrentProgram(preset.getSelectedId() - 1); };
        addAndMakeVisible(preset);
        timerCallback();
        startTimerHz(10);
        setSize(900, 300);
    }
    ~Editor() override { setLookAndFeel(nullptr); }

    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff2b2130));
        g.setColour(juce::Colour(0xffe8e2d6));
        g.setFont(juce::FontOptions(20.0f, juce::Font::bold));
        g.drawText("ManleyLike EQ", 16, 10, 300, 28, juce::Justification::centredLeft);
        g.setFont(juce::FontOptions(13.0f));
        auto label = [&](const char* t, const juce::Component& c) {
            g.drawText(t, c.getX() - 10, c.getY() - 20, c.getWidth() + 20, 16, juce::Justification::centred);
        };
        const char* k[] = { "LF BOOST", "LF ATTEN", "HF BOOST", "BANDWIDTH", "HF ATTEN", "DRIVE dB", "OUTPUT dB" };
        const char* b[] = { "LOW Hz", "HIGH", "ATTEN" };
        for (int i = 0; i < 7; ++i) label(k[i], knobs[i]);
        for (int i = 0; i < 3; ++i) label(b[i], boxes[i]);
    }

    void resized() override {
        preset.setBounds(getWidth() - 176, 12, 160, 26);
        for (int i = 0; i < 5; ++i) knobs[i].setBounds(20 + i * 125, 70, 110, 110);
        knobs[5].setBounds(660, 70, 100, 110);
        knobs[6].setBounds(775, 70, 100, 110);
        boxes[0].setBounds(82, 220, 110, 28);
        boxes[1].setBounds(332, 220, 110, 28);
        boxes[2].setBounds(520, 220, 110, 28);
        in.setBounds(670, 222, 60, 26);
        analog.setBounds(750, 222, 130, 26);
    }

private:
    void timerCallback() override {
        preset.setSelectedId(proc.getCurrentProgram() + 1, juce::dontSendNotification);
    }
    Processor& proc;
    Look look;
    juce::Slider knobs[7];
    juce::ComboBox boxes[3], preset;
    juce::ToggleButton in, analog;
    std::unique_ptr<Apvts::SliderAttachment> knobLinks[7];
    std::unique_ptr<Apvts::ComboBoxAttachment> boxLinks[3];
    std::unique_ptr<Apvts::ButtonAttachment> inLink, analogLink;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
} // namespace

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
