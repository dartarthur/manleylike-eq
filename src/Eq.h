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

struct DcBlock {
    double r = 0.999, x1 = 0, y1 = 0;
    void prepare(double fs, double hz = 4.0) { r = std::exp(-2 * kPi * hz / fs); x1 = y1 = 0; }
    double run(double x) { y1 = x - x1 + r * y1; x1 = x; return y1; }
};

// Diode-bridge limiter in the manner of the Neve 33609: 4 ms attack, 50 ms recovery, adjustable threshold.
// Harmonics and low-end roll-off fitted to PluginDoctor measurements of Arturia Comp DIODE-609.
// The unit was measured with its threshold at 0 dBFS. Even harmonics depend on absolute level;
// odd harmonics appear as the output approaches the threshold.
class Limiter {
public:
    static constexpr double kAttack = 0.004, kRecovery = 0.050, kHeadroomDb = 1.5;
    static constexpr double kEven = 2.83e-4;                              // x^2: diode bridge
    // H3, H5 ... H25 with the output at threshold, dB
    static constexpr double kOddDb[] = {-70, -84.3, -101.5, -92.3, -110, -115, -121, -111, -124, -120.5, -125, -121};
    static constexpr int kOrder = 25;

    void prepare(double fs) {
        att = std::exp(-1.0 / (kAttack * fs));
        rel = std::exp(-1.0 / (kRecovery * fs));
        memory = std::exp(-1.0 / (0.200 * fs));
        // output transformer roll-off: 2nd order at 11.8 Hz (Q 1) and 1st order at 6.8 Hz
        const double w2 = 2 * kPi * 11.8, w1 = 2 * kPi * 6.8;
        hp2 = bilinear(1, 0, 0, 1, w2 / 1.0, w2 * w2, warpK(11.8, fs));
        hp1 = bilinear(0, 1, 0, 0, 1, w1, warpK(6.8, fs));
        for (int i = 0; i < 12; ++i) odds[i] = std::pow(10.0, kOddDb[i] / 20);
        holdRel = std::exp(-1.0 / (0.5 * fs));
        hold = 0;
        for (auto& c : ch) c = {};
        needleUp = 1 - std::exp(-1.0 / (0.006 * fs));
        needleDown = 24.0 / 2.8 / fs;
        peak = reached = gr = needle = 0;
    }
    void setThreshold(double db) { thresholdDb = std::clamp(db, -18.0, 0.0); }
    double reductionDb() const { return gr; }
    // Gain reduction as a PPM-style needle reads it: 10 ms integration, 24 dB return in 2.8 s.
    double meterDb() const { return needle; }

    // Stereo-linked, one call per sample. n is 1 or 2.
    void run(double* x, int n) {
        const double T = std::pow(10.0, thresholdDb / 20);
        double in = 0;
        for (int i = 0; i < n; ++i) in = std::max(in, std::abs(x[i]));
        peak = std::max(in, peak * rel);                  // peak detector
        const double over = 20 * std::log10(peak + 1.0e-12) - thresholdDb;
        // hard knee, about 100:1, as on the measured unit
        const double target = over > 0 ? 0.99 * over : 0.0;
        // `reached` is how deep the 4 ms attack has got. It charges only while the signal really is
        // above threshold, so a short spike cannot keep it charging through the detector's release.
        // Up to that depth the gain follows the detector (in-cycle ripple: the 609's odd harmonics).
        // It aims 1.5 dB past the target so that sustained material ends up following the detector.
        const double goal = target + kHeadroomDb;
        if (in > T && goal > reached) reached = att * reached + (1 - att) * goal;
        else                          reached *= memory;
        gr = std::min(target, reached);
        needle = gr > needle ? needle + needleUp * (gr - needle) : std::max(gr, needle - needleDown);
        const double g = std::pow(10.0, -gr / 20);
        // a slow hold of the output level, so the static harmonics do not flutter at low frequencies
        hold = std::max(std::min(in, peak) * g, hold * holdRel);
        double w = std::min(1.0, hold / T);
        w = w * w * w; w *= w;

        for (int i = 0; i < n; ++i) {
            Path& c = ch[i];
            const double v = x[i] * g, u = std::clamp(v / T, -1.0, 1.0);
            const double r = std::clamp(v, -4.0, 4.0);       // wide: clipping here adds H4, H8...
            double prev = u, cur = 2 * u * u - 1, odd = 0;  // Chebyshev polynomials T1, T2
            for (int k = 3; k <= kOrder; ++k) {
                const double next = 2 * u * cur - prev;
                prev = cur; cur = next;
                if (k & 1) odd += odds[(k - 3) / 2] * cur;
            }
            const double y = v + kEven * r * r + T * w * odd;
            x[i] = c.s1.run(hp1, c.s2.run(hp2, y));
        }
    }

private:
    struct Path { State s2, s1; };
    Path ch[2];
    Coeffs hp2, hp1;
    double odds[12] {}, hold = 0, holdRel = 0, thresholdDb = -3.0, needleUp = 0, needleDown = 0, needle = 0;
    double att = 0, rel = 0, memory = 0, peak = 0, reached = 0, gr = 0;
};

// Manley iron and tubes, fitted to PluginDoctor measurements of UADx Manley VOXBOX
// (sine at -6 dBFS): H2 = -73.5 dBc at every frequency; odd harmonics fall 12 dB/oct with
// H3 = -58.5 dBc at 100 Hz and H5..H17 matching the series of u*|u|.
struct Iron {
    static constexpr double kOdd = 1.4, kFluxHz = 10.0;
    double a = 0, flux = 0;
    void prepare(double fs) { a = std::exp(-2 * kPi * kFluxHz / fs); flux = 0; }
    // what the core takes away from x
    double distortion(double x, double amount) {
        flux = a * flux + (1 - a) * x;
        const double u = std::clamp(flux, -1.0, 1.0);
        return amount * kOdd * u * std::abs(u);
    }
};
constexpr double kTubeEven = 8.52e-4; // x^2 term

// Top end of the measured VOXBOX: a gentle droop (-0.3 dB at 20 kHz) and a steep cut above 24 kHz
// (8th-order elliptic, analog prototype normalised to its pass-band edge).
struct TopEnd {
    static constexpr double kEdge = 25300.0;
    static constexpr double kSos[4][6] = {
        {0.001, 0, 0.02287271853, 1, 0.9579220493, 0.3220958199},
        {1, 0, 3.312007171, 1, 0.593387082, 0.6503828439},
        {1, 0, 1.814679732, 1, 0.2663583483, 0.9303192191},
        {1, 0, 1.487470292, 1, 0.07199011862, 1.055288451}};
    Coeffs c[5];
    State z[5];
    void prepare(double fs) {
        const double w = 2 * kPi * kEdge, k = warpK(kEdge, fs);
        for (int i = 0; i < 4; ++i) {
            const double* s = kSos[i];
            c[i] = bilinear(s[0], s[1] * w, s[2] * w * w, s[3], s[4] * w, s[5] * w * w, k);
        }
        const double wd = 2 * kPi * 74000.0;
        c[4] = bilinear(0, 0, wd, 0, 1, wd, warpK(20000.0, fs));
        for (auto& s : z) s = {};
    }
    double run(double x) {
        for (int i = 0; i < 5; ++i) x = z[i].run(c[i], x);
        return x;
    }
};

class Channel {
public:
    void prepare(double sampleRate) {
        inTx.prepare(sampleRate); outTx.prepare(sampleRate); dc.prepare(sampleRate, 3.5);
        low = {}; high = {}; cut = {};
        lowD = {}; highD = {}; cutD = {};
        top.prepare(sampleRate);
    }
    // drive: 1 = nominal. analog = false bypasses the nonlinear stages.
    // Every distortion product is worked out from the undistorted signal and added once, so one
    // stage never re-distorts another's output: the VOXBOX has H2 and odd harmonics, no H4, H6...
    double run(const Design& d, double x, double drive, bool analog) {
        double y = cut.run(d.cut, high.run(d.high, low.run(d.low, x)));
        if (analog) {
            // half of the iron sits before the EQ, so its distortion goes through the EQ too
            const double before = cutD.run(d.cut, highD.run(d.high, lowD.run(d.low, inTx.distortion(x, 0.5 * drive))));
            const double tube = drive * kTubeEven * std::clamp(y * y, 0.0, 16.0); // 2nd harmonic
            y = dc.run(y + tube - before - outTx.distortion(y, 0.5 * drive));
        }
        return top.run(y);
    }
private:
    Iron inTx, outTx;
    DcBlock dc;
    State low, high, cut, lowD, highD, cutD;
    TopEnd top;
};

} // namespace mleq
