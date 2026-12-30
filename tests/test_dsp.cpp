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
    for (const Ref r : { Ref{100, -71, -58.5, -75, -84}, Ref{246, -71, -74, -90.5, -100},
                         Ref{996, -71, -98.5, -115, -123.5} }) {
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
    return fails;
}
