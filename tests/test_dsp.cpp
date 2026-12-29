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

    // THD of a 1 kHz and 40 Hz sine at -18 dBFS
    for (double f : {1000.0, 40.0}) {
        Channel ch; ch.prepare(fs); const auto d = design(Settings{}, fs);
        const int n = (int) fs; std::vector<double> y(n);
        for (int i = 0; i < 2 * n; ++i) {
            const double v = ch.run(d, 0.126 * std::sin(2 * kPi * f * i / fs), 1.0, true);
            if (i >= n) y[i - n] = v;
        }
        double h1 = 0, rest = 0;
        for (int k = 1; k <= 6; ++k) {
            std::complex<double> acc = 0;
            for (int i = 0; i < n; ++i) acc += y[i] * std::polar(1.0, -2 * kPi * f * k * i / fs);
            const double m = 2 * std::abs(acc) / n;
            if (k == 1) h1 = m; else rest += m * m;
            std::printf("  %g Hz harmonic %d: %.1f dBc\n", f, k, 20 * std::log10(m / h1 + 1e-12));
        }
        check("THD percent", 100 * std::sqrt(rest) / h1, 0.25, 0.25);
    }
    // limiter: 1 kHz steady sine, output peak and gain reduction
    for (double level : {-20.0, -3.0, 6.0}) {
        Limiter lim; lim.prepare(fs);
        const double a = std::pow(10.0, level / 20); double pk = 0;
        for (int i = 0; i < (int) fs; ++i) {
            double x = a * std::sin(2 * kPi * 1000 * i / fs);
            lim.run(&x, 1);
            if (i > fs / 2) pk = std::max(pk, std::abs(x));
        }
        std::printf("  limiter in %g dBFS, GR %.2f dB\n", level, lim.reductionDb());
        check("limiter output peak dB", 20 * std::log10(pk), std::min(level, -7.0), 0.8);
    }
    return fails;
}
