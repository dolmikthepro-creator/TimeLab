// Research-only batch equivalent of the Python OHLC exit simulators.
#include <algorithm>
#include <cstdint>

extern "C" __declspec(dllexport) void exit_grid(
    const double* opens, const double* highs, const double* lows, const double* closes,
    const int64_t* entries, const int64_t* planned, const int8_t* signs, const double* atr,
    int64_t count, const double* sls, const double* aux, int grids, int mode,
    double notional, double cost, double* pnl_out, int64_t* exit_out, uint8_t* ambiguous_out) {
    for (int g=0; g<grids; ++g) {
        for (int64_t t=0; t<count; ++t) {
            const int64_t entry_idx=entries[t], planned_idx=planned[t], dest=int64_t(g)*count+t;
            const double entry=opens[entry_idx], a=atr[t];
            const bool is_long=signs[t]>0;
            double stop=is_long ? entry-a*sls[g] : entry+a*sls[g];
            const double target=is_long ? entry+a*aux[g] : entry-a*aux[g];
            const double distance=a*aux[g];
            double price=closes[planned_idx];
            int64_t actual=planned_idx;
            uint8_t ambiguous=0;
            if (mode!=0) for (int64_t i=entry_idx; i<=planned_idx; ++i) {
                const double o=opens[i], h=highs[i], l=lows[i];
                if (is_long ? o<=stop : o>=stop) { price=o; actual=i; break; }
                if (mode==2 && (is_long ? o>=target : o<=target)) { price=o; actual=i; break; }
                const bool stop_hit=is_long ? l<=stop : h>=stop;
                const bool target_hit=mode==2 && (is_long ? h>=target : l<=target);
                if (stop_hit && target_hit) ambiguous=1;
                if (stop_hit) { price=stop; actual=i; break; }
                if (target_hit) { price=target; actual=i; break; }
                if (mode==3) stop=is_long ? std::max(stop,h-distance) : std::min(stop,l+distance);
            }
            const double raw=(price-entry)/entry;
            pnl_out[dest]=(is_long ? raw : -raw)*notional-cost;
            exit_out[dest]=actual;
            ambiguous_out[dest]=ambiguous;
        }
    }
}
