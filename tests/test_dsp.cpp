#include "../src/Eq.h"
#include <cstdio>
#include <vector>
using namespace mleq;
static int fails = 0;
static void check(const char* n, double got, double want, double tol) {
    const bool ok = std::abs(got - want) <= tol;
    std::printf("%-34s %8.2f  want %7.2f  %s\n", n, got, want, ok ? "ok" : "FAIL");
    fails += !ok;
}
int main() {
    const double fs = 192000;
    Settings s; s.lowBoost = 10; s.lowSel = 0;
    check("boost10 @20Hz, 12.5", magnitudeDb(design(s, fs).low, 12.5, fs), 13.4, 1.5);
    check("boost10 @20Hz, 61", magnitudeDb(design(s, fs).low, 61, fs), 5.3, 1.5);
    s.lowSel = 4;
    check("boost10 @120Hz, 400", magnitudeDb(design(s, fs).low, 400, fs), 6.9, 1.5);
    s.lowCut = 10; s.lowSel = 0;
    check("boost+cut @20Hz, dip 115", magnitudeDb(design(s, fs).low, 115, fs), -5.3, 1.5);
    Settings h; h.highBoost = 10; h.bandwidth = 1; h.highSel = 2;
    check("high sharp peak 2k", magnitudeDb(design(h, fs).high, 2000, fs), 20, 0.1);
    h.bandwidth = 10;
    check("high broad peak 2k", magnitudeDb(design(h, fs).high, 2000, fs), 11, 0.1);
    Settings c; c.highCut = 10; c.cutSel = 0;
    check("high cut floor", magnitudeDb(design(c, fs).cut, 90000, fs), -21, 0.5);
    check("flat low", magnitudeDb(design(Settings{}, fs).low, 50, fs), 0, 0.01);

    // Manley stage against the VOXBOX measurements, sine at -6 dBFS, EQ flat. dBc per harmonic.
    struct Ref { double f, h2, h3, h5, h7; };
    for (const Ref r : { Ref{100, -73.5, -58.5, -75, -84}, Ref{246, -73.5, -74, -90.5, -100},
                         Ref{277, -73.4, -76.1, -92.7, -101.9}, Ref{996, -73.5, -98.5, -115, -123.5} }) {
        Channel ch; ch.prepare(fs); const auto d = design(Settings{}, fs);
        const int n = (int) fs; std::vector<double> y(n);
        for (int i = 0; i < 3 * n; ++i) {
            const double v = ch.run(d, 0.5012 * std::sin(2 * kPi * r.f * i / fs), 1.0, true);
            if (i >= 2 * n) y[i - 2 * n] = v;
        }
        auto level = [&](int k) {
            std::complex<double> acc = 0;
            for (int i = 0; i < n; ++i) acc += y[i] * std::polar(1.0, -2 * kPi * r.f * k * i / fs);
            return 20 * std::log10(2 * std::abs(acc) / n + 1e-15);
        };
        const double h1 = level(1);
        std::printf("  %g Hz\n", r.f);
        check("fundamental dBFS", h1, -6, 0.1);
        check("H2 dBc", level(2) - h1, r.h2, 1.5);
        check("H3 dBc", level(3) - h1, r.h3, 1.5);
        check("H5 dBc", level(5) - h1, r.h5, 2.0);
        check("H7 dBc", level(7) - h1, r.h7, 2.0);
        for (int k : { 4, 6, 8 })       // the VOXBOX has none above its noise floor
            check("even harmonic absent", std::max(level(k) - h1, -140.0), -140, 8);
    }
    // limiter: 1 kHz steady sine, output peak and gain reduction
    for (double level : {-6.0, 6.0, 12.0}) {
        Limiter lim; lim.prepare(fs);
        const double a = std::pow(10.0, level / 20); double pk = 0;
        for (int i = 0; i < (int) fs; ++i) {
            double x = a * std::sin(2 * kPi * 1000 * i / fs);
            lim.run(&x, 1);
            if (i > fs / 2) pk = std::max(pk, std::abs(x));
        }
        std::printf("  limiter in %g dBFS, GR %.2f dB\n", level, lim.reductionDb());
        check("limiter output peak dB", 20 * std::log10(pk), std::min(level, -3.0), 0.8);
    }
    // limiter against DIODE-609, same settings as measured: threshold 0 dBFS, same input levels
    struct L { double f, level; std::vector<std::pair<int, double>> h; double tol; };
    for (const L& r : { L{96.9,  6, {{2,-77},{3,-32},{5,-38},{7,-42.5}}, 2},
                        L{246,   6, {{2,-77},{3,-39.5},{5,-45},{7,-48.5}}, 2.5},
                        L{996,   6, {{2,-77},{3,-51},{5,-56.5},{7,-60}}, 3.5},
                        L{96.9,  0, {{2,-77},{3,-70},{5,-84},{7,-100},{9,-92.5},{11,-109.5},{17,-111}}, 2.5},
                        L{996,   0, {{2,-77},{3,-70},{5,-84.5},{7,-102.5},{9,-92.5},{11,-110.5},{17,-111}}, 2},
                        L{96.9, -6, {{2,-83.5}}, 1}, L{996, -18, {{2,-95}}, 1} }) {
        Limiter lim; lim.prepare(fs); lim.setThreshold(0);
        const double a = std::pow(10.0, r.level / 20);
        const int n = (int) (10 * fs); std::vector<double> y(n);
        for (int i = 0; i < n + (int) fs; ++i) {
            double x = a * std::sin(2 * kPi * r.f * i / fs);
            lim.run(&x, 1);
            if (i >= fs) y[i - (int) fs] = x;
        }
        auto level = [&](int k) {
            std::complex<double> acc = 0;
            for (int i = 0; i < n; ++i) acc += y[i] * std::polar(1.0, -2 * kPi * r.f * k * i / fs);
            return 20 * std::log10(2 * std::abs(acc) / n + 1e-15);
        };
        const double h1 = level(1);
        std::printf("  limiter %g Hz, %g dBFS\n", r.f, r.level);
        for (const auto& [k, want] : r.h) {
            char name[16]; std::snprintf(name, sizeof name, "H%d dBc", k);
            check(name, level(k) - h1, want, r.tol);
        }
        if (r.level <= 0) check("H4 absent (below -120)", std::max(-120.0, level(4) - h1), -120, 0.1);
    }
    // short peaks must see the 4 ms attack, not be stretched by the detector's release
    for (double ms : {0.3, 1.0, 4.0, 20.0}) {
        Limiter lim; lim.prepare(fs); lim.setThreshold(0); double most = 0;
        for (int i = 0; i < (int) (0.3 * fs); ++i) {
            double x = i < ms * 1e-3 * fs ? 2.0 * std::cos(2 * kPi * 1000 * i / fs) : 0.0;
            lim.run(&x, 1);
            most = std::max(most, lim.reductionDb());
        }
        std::printf("  burst %g ms\n", ms);
        check("max GR dB", most, 5.96 * (1 - std::exp(-ms / 4)), 0.4);
    }
    // the first cycles of a hit still follow the 4 ms attack
    {
        Limiter lim; lim.prepare(fs);
        for (int i = 0; i < (int) (0.001 * fs); ++i) { double x = 1.0; lim.run(&x, 1); }
        check("GR 1 ms after onset, dB", lim.reductionDb(), 0.9, 0.3);
    }
    // threshold knob
    for (double t : {-18.0, -10.0, 0.0}) {
        Limiter lim; lim.prepare(fs); lim.setThreshold(t); double pk = 0;
        for (int i = 0; i < (int) fs; ++i) {
            double x = std::sin(2 * kPi * 1000 * i / fs) * 1.41;
            lim.run(&x, 1);
            if (i > fs / 2) pk = std::max(pk, std::abs(x));
        }
        check("output follows threshold, dB", 20 * std::log10(pk), t, 0.8);
    }
    // needle: nearly full reading after a short burst, slow return
    {
        Limiter lim; lim.prepare(fs); lim.setThreshold(-18);
        for (int i = 0; i < (int) (0.2 * fs); ++i) { double x = 1.0; lim.run(&x, 1); }
        const double full = lim.meterDb();
        check("needle steady, dB", full, 0.99 * 18, 0.3);
        for (int i = 0; i < (int) (1.0 * fs); ++i) { double x = 0; lim.run(&x, 1); }
        check("needle 1 s later, dB", lim.meterDb(), full - 24.0 / 2.8, 0.5);
    }
    // top end against the VOXBOX sweep
    {
        TopEnd top; top.prepare(fs);
        auto mag = [&](double f) { double m = 0; for (const auto& c : top.c) m += magnitudeDb(c, f, fs); return m; };
        check("top 1 kHz", mag(1000), 0, 0.1);
        check("top 10 kHz", mag(10000), -0.08, 0.1);
        check("top 20 kHz", mag(20000), -0.3, 0.1);
        check("top 26 kHz", mag(26000), -5, 2);
        check("top 40 kHz below -40", std::max(0.0, mag(40000) + 40), 0, 0.01);
    }
    // small-signal response of the limiter (an impulse, as analysers use) against DIODE-609
    {
        Limiter lim; lim.prepare(fs);
        const double f[] = {5.9, 11.7, 17.6, 23.5, 50, 100, 1000};
        const double want[] = {-14.7, -0.9, 0.75, 0.27, 0, 0, 0};
        const double amp = std::pow(10.0, -3.0 / 20);
        std::complex<double> acc[7] {};
        for (int i = 0; i < (int) (2 * fs); ++i) {
            double x = i ? 0.0 : amp; lim.run(&x, 1);
            for (int k = 0; k < 7; ++k) acc[k] += x * std::polar(1.0, -2 * kPi * f[k] * i / fs);
        }
        for (int k = 0; k < 7; ++k) {
            std::printf("  impulse %g Hz\n", f[k]);
            check("limiter response dB", 20 * std::log10(std::abs(acc[k]) / amp), want[k], 0.6);
        }
    }
    return fails;
}
