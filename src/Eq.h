// Passive program EQ + tube/transformer model. Plain C++, no JUCE.
// Curve data was read by eye from the EQP-1A manual graphs.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>

namespace mleq {

constexpr double kPi = 3.14159265358979323846;

constexpr double kLowFreqs[]  = {20, 30, 60, 90, 120};
constexpr double kLowZero[]   = {101, 192, 365, 582, 876};   // boost shelf zero, Hz
constexpr double kLowCut[]    = {18.7, 36.3, 72, 110, 171};  // cut shelf zero, Hz
constexpr double kHighFreqs[] = {1000, 1500, 2000, 3000, 4000, 5000, 8000, 10000, 12000, 14000, 16000};
constexpr double kCutFreqs[]  = {4000, 8000, 12000, 16000, 20000};
constexpr double kCutCorner[] = {4200, 5200, 7500, 11000, 17000};

struct Settings {
    double lowBoost = 0, lowCut = 0, highBoost = 0, bandwidth = 5, highCut = 0; // knobs 0..10
    int lowSel = 2, highSel = 3, cutSel = 2;
};

struct Coeffs { double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0; };

struct State {
    double z1 = 0, z2 = 0;
    double run(const Coeffs& c, double x) {
        const double y = c.b0 * x + z1;
        z1 = c.b1 * x - c.a1 * y + z2;
        z2 = c.b2 * x - c.a2 * y;
        return y;
    }
};

// Bilinear transform of (n2 s^2 + n1 s + n0)/(d2 s^2 + d1 s + d0) with s = k (1-z^-1)/(1+z^-1).
inline Coeffs bilinear(double n2, double n1, double n0, double d2, double d1, double d0, double k) {
    const double a0 = d2 * k * k + d1 * k + d0;
    return { (n2 * k * k + n1 * k + n0) / a0, 2 * (n0 - n2 * k * k) / a0, (n2 * k * k - n1 * k + n0) / a0,
             2 * (d0 - d2 * k * k) / a0, (d2 * k * k - d1 * k + d0) / a0 };
}
inline double warpK(double f, double fs) {
    f = std::min(f, 0.45 * fs);
    return 2 * kPi * f / std::tan(kPi * f / fs);
}

struct Design { Coeffs low, high, cut; };

inline Design design(const Settings& s, double fs) {
    Design d;
    // Low end: boost and cut networks sum in parallel (H = B + C - 1), which gives the Pultec dip.
    {
        const double gb = 16.0 * std::pow(s.lowBoost / 10.0, 1.1);
        const double gc = 20.0 * std::pow(s.lowCut / 10.0, 1.6);
        const double zb = 2 * kPi * kLowZero[s.lowSel], pb = zb * std::pow(10.0, -gb / 20);
        const double zc = 2 * kPi * kLowCut[s.lowSel],  pc = zc * std::pow(10.0, gc / 20);
        // (s+zb)/(s+pb) + (s+zc)/(s+pc) - 1
        d.low = bilinear(1.0, zb + zc, zb * pc + zc * pb - pb * pc,
                         1.0, pb + pc, pb * pc, warpK(kLowZero[s.lowSel] * 0.5, fs));
    }
    // High boost: peaking. Bandwidth 1 = sharp (20 dB max), 10 = broad (11 dB max).
    {
        const double t = std::clamp((s.bandwidth - 1.0) / 9.0, 0.0, 1.0);
        const double g = (20.0 - 9.0 * t) * (s.highBoost / 10.0);
        const double q = 0.66 * std::pow(0.32 / 0.66, t);
        const double A = std::pow(10.0, g / 40), f = kHighFreqs[s.highSel], w = 2 * kPi * f;
        d.high = bilinear(1, w * A / q, w * w, 1, w / (A * q), w * w, warpK(f, fs));
    }
    // High cut: first-order shelf down to -21 dB.
    {
        const double g = 21.0 * std::pow(s.highCut / 10.0, 1.6);
        const double f = kCutCorner[s.cutSel], A = std::pow(10.0, -g / 20), w = 2 * kPi * f;
        const double wz = w / std::sqrt(A), wp = w * std::sqrt(A);
        d.cut = bilinear(0, A, A * wz, 0, 1, wp, warpK(f, fs));
        // first order: drop the redundant pole/zero at z = -1
        const double k = warpK(f, fs), a0 = k + wp;
        d.cut = { A * (k + wz) / a0, A * (wz - k) / a0, 0, (wp - k) / a0, 0 };
    }
    return d;
}

inline double magnitudeDb(const Coeffs& c, double f, double fs) {
    const auto z = std::polar(1.0, -2 * kPi * f / fs);
    return 20 * std::log10(std::abs((c.b0 + c.b1 * z + c.b2 * z * z) / (1.0 + c.a1 * z + c.a2 * z * z)));
}

// Asymmetric soft clipper with unit slope at zero and f(0) = 0.
inline double shaper(double x, double k, double bias) {
    const double t = std::tanh(bias);
    return (std::tanh(k * x + bias) - t) / (k * (1 - t * t));
}

// Transformer: saturation acts on flux (integrated signal), so it grows as frequency falls.
struct Transformer {
    double a = 0, flux = 0, prev = 0;
    void prepare(double fs, double cornerHz) { a = std::exp(-2 * kPi * cornerHz / fs); flux = prev = 0; }
    double run(double x, double drive) {
        flux = a * flux + (1 - a) * x;
        const double k = std::max(1.0e-6, drive);
        const double sat = std::tanh(k * flux) / k;       // odd harmonics
        const double extra = sat - flux;
        const double y = x + (extra - a * prev) / (1 - a); // exact inverse of the integrator
        prev = extra;
        return y;
    }
};

struct DcBlock {
    double r = 0.999, x1 = 0, y1 = 0;
    void prepare(double fs, double hz = 4.0) { r = std::exp(-2 * kPi * hz / fs); x1 = y1 = 0; }
    double run(double x) { y1 = x - x1 + r * y1; x1 = x; return y1; }
};

// Diode-bridge limiter in the manner of the Neve 2264: fixed 4 ms attack, 50 ms recovery,
// threshold -3 dBFS. Modelled, not measured.
class Limiter {
public:
    static constexpr double kThresholdDb = -3.0, kAttack = 0.004, kRecovery = 0.050, kKneeDb = 2.0;

    void prepare(double fs) {
        att = std::exp(-1.0 / (kAttack * fs));
        rel = std::exp(-1.0 / (kRecovery * fs));
        for (auto& c : ch) { c.tx.prepare(fs, 30); c.dc.prepare(fs); }
        peak = gr = 0;
    }
    double reductionDb() const { return gr; }

    // Stereo-linked, one call per sample. n is 1 or 2.
    void run(double* x, int n) {
        double in = 0;
        for (int i = 0; i < n; ++i) in = std::max(in, std::abs(x[i]));
        peak = std::max(in, peak * rel);                  // peak detector
        const double over = 20 * std::log10(peak + 1.0e-12) - kThresholdDb;
        double target = 0;
        if (over > kKneeDb / 2)       target = over;
        else if (over > -kKneeDb / 2) target = (over + kKneeDb / 2) * (over + kKneeDb / 2) / (2 * kKneeDb);
        target *= 0.99;                                   // about 100:1
        gr = target > gr ? att * gr + (1 - att) * target : target;
        const double g = std::pow(10.0, -gr / 20);
        // the bridge gets dirtier the harder it works
        const double k = 0.15 + 0.02 * std::min(gr, 20.0);
        for (int i = 0; i < n; ++i)
            x[i] = ch[i].dc.run(ch[i].tx.run(shaper(x[i] * g, k, 0.05), 0.6));
    }

private:
    struct Path { Transformer tx; DcBlock dc; };
    Path ch[2];
    double att = 0, rel = 0, peak = 0, gr = 0;
};

// Manley iron and tubes, fitted to PluginDoctor measurements of UADx Manley VOXBOX
// (sine at -6 dBFS): H2 = -71 dBc at every frequency; odd harmonics fall 12 dB/oct with
// H3 = -58.5 dBc at 100 Hz and H5..H17 matching the series of u*|u|.
struct Iron {
    static constexpr double kOdd = 1.4, kFluxHz = 10.0;
    double a = 0, flux = 0;
    void prepare(double fs) { a = std::exp(-2 * kPi * kFluxHz / fs); flux = 0; }
    double run(double x, double amount) {
        flux = a * flux + (1 - a) * x;
        const double u = std::clamp(flux, -1.0, 1.0);
        return x - amount * kOdd * u * std::abs(u);
    }
};
constexpr double kTubeEven = 1.127e-3; // x^2 term

class Channel {
public:
    void prepare(double sampleRate) {
        inTx.prepare(sampleRate); outTx.prepare(sampleRate); dc.prepare(sampleRate, 3.5);
        low = {}; high = {}; cut = {};
    }
    // drive: 1 = nominal. analog = false bypasses the nonlinear stages.
    double run(const Design& d, double x, double drive, bool analog) {
        if (analog) x = inTx.run(x, 0.5 * drive);        // half of the iron before the EQ
        x = cut.run(d.cut, high.run(d.high, low.run(d.low, x)));
        if (analog) {
            x += drive * kTubeEven * std::clamp(x * x, 0.0, 16.0); // tube stage, 2nd harmonic
            x = dc.run(outTx.run(x, 0.5 * drive));
        }
        return x;
    }
private:
    Iron inTx, outTx;
    DcBlock dc;
    State low, high, cut;
};

} // namespace mleq
