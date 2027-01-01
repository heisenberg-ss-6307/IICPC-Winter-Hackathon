// Fast external-sampling MCCFR / CFR+ trainer for the Guillotine Hold'em
// BLUEPRINT.  It uses the exact state_key / action-slot schema of my_bot.py,
// and a precomputed pool of deals (card-abstraction buckets + showdown
// winners).  Several independent CFR+ runs are performed per CPU thread and
// their linearly-weighted average strategies are merged in the parent.
//
// Build (MSYS2 UCRT64):
//   g++ -O3 -std=c++17 -pthread train_blueprint.cpp -o train_blueprint_cpp.exe
//
// Run:
//   train_blueprint_cpp.exe --pool training_cache/pool.bin \
//       --old training_cache/old_blueprint.bin \
//       --out training_cache/trained_probs.bin \
//       --threads 4 --iterations-per-thread 1000000 --seed 20261230
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int STACK = 5000;
constexpr int SB = 10;
constexpr int BB = 20;
constexpr int MAX_KEY = 5 * 2 * 169 * 3 * 6 * 6 * 4 * 3; // 2,190,240

struct Deal {
    int16_t pre[2];
    int16_t flop[2];
    int16_t turn[2];
    int16_t guil[2];
    int16_t river[3][2];
    int8_t win[3];
};

struct Entry {
    uint32_t key = 0;
    double regret[5] = {0, 0, 0, 0, 0};
    double strat[5] = {0, 0, 0, 0, 0};
    uint64_t visits = 0;
    uint64_t visits_fold = 0;
    double delta_sum[5] = {0, 0, 0, 0, 0};
    double u_sum[5] = {0, 0, 0, 0, 0};
    double val_sum = 0.0;
};

static std::vector<Deal> load_pool(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open pool: " << path << "\n";
        std::exit(2);
    }
    int32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    if (!f || n <= 0) {
        std::cerr << "bad pool header\n";
        std::exit(2);
    }
    std::vector<int16_t> pre(static_cast<size_t>(n) * 2);
    std::vector<int16_t> flop(static_cast<size_t>(n) * 2);
    std::vector<int16_t> turn(static_cast<size_t>(n) * 2);
    std::vector<int16_t> guil(static_cast<size_t>(n) * 2);
    std::vector<int16_t> river(static_cast<size_t>(n) * 6);
    std::vector<int8_t> win(static_cast<size_t>(n) * 3);
    f.read(reinterpret_cast<char*>(pre.data()), pre.size() * 2);
    f.read(reinterpret_cast<char*>(flop.data()), flop.size() * 2);
    f.read(reinterpret_cast<char*>(turn.data()), turn.size() * 2);
    f.read(reinterpret_cast<char*>(guil.data()), guil.size() * 2);
    f.read(reinterpret_cast<char*>(river.data()), river.size() * 2);
    f.read(reinterpret_cast<char*>(win.data()), win.size());
    if (!f) {
        std::cerr << "truncated pool\n";
        std::exit(2);
    }
    std::vector<Deal> deals(n);
    for (int i = 0; i < n; ++i) {
        Deal& d = deals[i];
        d.pre[0] = pre[2 * i]; d.pre[1] = pre[2 * i + 1];
        d.flop[0] = flop[2 * i]; d.flop[1] = flop[2 * i + 1];
        d.turn[0] = turn[2 * i]; d.turn[1] = turn[2 * i + 1];
        d.guil[0] = guil[2 * i]; d.guil[1] = guil[2 * i + 1];
        for (int o = 0; o < 3; ++o) {
            d.river[o][0] = river[6 * i + 2 * o];
            d.river[o][1] = river[6 * i + 2 * o + 1];
            d.win[o] = win[3 * i + o];
        }
    }
    return deals;
}

struct OldTable {
    int n = 0;
    std::vector<uint32_t> keys;
    std::vector<std::array<uint8_t, 5>> probs;
};

static OldTable load_old(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open old table: " << path << "\n";
        std::exit(2);
    }
    int32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    if (!f || n <= 0) {
        std::cerr << "bad old table header\n";
        std::exit(2);
    }
    OldTable t;
    t.n = n;
    t.keys.resize(n);
    std::vector<uint8_t> p(static_cast<size_t>(n) * 5);
    f.read(reinterpret_cast<char*>(t.keys.data()), static_cast<size_t>(n) * 4);
    f.read(reinterpret_cast<char*>(p.data()), static_cast<size_t>(n) * 5);
    if (!f) {
        std::cerr << "truncated old table\n";
        std::exit(2);
    }
    t.probs.resize(n);
    for (int i = 0; i < n; ++i) {
        for (int a = 0; a < 5; ++a) t.probs[i][a] = p[5 * i + a];
        if (t.keys[i] >= static_cast<uint32_t>(MAX_KEY)) {
            std::cerr << "old key out of range: " << t.keys[i] << "\n";
            std::exit(2);
        }
    }
    return t;
}

class Trainer {
public:
    Trainer(const std::vector<Deal>& deals, const OldTable& old, uint64_t seed,
            double init_scale, double prior_weight, bool avg_reach,
            bool linear_weight, bool plus_clamp, bool preserve_nested)
        : deals_(deals), old_(old), key_index_(MAX_KEY, -1), rng_state_(seed),
          init_scale_(init_scale), prior_weight_(prior_weight),
          avg_reach_(avg_reach), linear_weight_(linear_weight),
          plus_clamp_(plus_clamp), preserve_nested_(preserve_nested) {
        entries_.reserve(static_cast<size_t>(old.n) + 4096);
        for (int i = 0; i < old.n; ++i) {
            Entry e;
            e.key = old.keys[i];
            for (int a = 0; a < 5; ++a) {
                double p = static_cast<double>(old.probs[i][a]);
                e.regret[a] = p * init_scale_;
                e.strat[a] = p * prior_weight_;
            }
            key_index_[e.key] = static_cast<int>(entries_.size());
            entries_.push_back(e);
        }
    }

    uint64_t next_rand() {
        uint64_t x = rng_state_;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state_ = x;
        return x * 2685821657736338717ULL;
    }

    double rand01() {
        return static_cast<double>(next_rand() >> 11) * (1.0 / 9007199254740992.0);
    }

    void run(int64_t iterations, bool report, const char* label) {
        const uint64_t n = deals_.size();
        for (int64_t it = 1; it <= iterations; ++it) {
            int di = static_cast<int>(next_rand() % n);
            int button = static_cast<int>(next_rand() & 1ULL);
            cur_deal_ = &deals_[di];
            cur_button_ = button;
            cur_trav_ = static_cast<int>(it & 1LL);
            cur_weight_ = linear_weight_ ? static_cast<double>(it) : 1.0;
            if (button == 0) {
                // seat 0 is button/SB, seat 1 is BB
                root_bet(0, 0, SB, BB, SB, BB, 0, 0, -1, -1, 0, 1.0);
            } else {
                // seat 1 is button/SB, seat 0 is BB
                root_bet(0, 1, BB, SB, BB, SB, 0, 0, -1, -1, 0, 1.0);
            }
            if (report && it % 1000000 == 0) {
                std::fprintf(stderr, "[%s] %lld iters keys=%zu\n", label,
                             static_cast<long long>(it), entries_.size());
            }
        }
    }

    // Only old-table rows are needed for the final blueprint; new keys are
    // used internally during traversal.
    std::vector<std::array<double, 5>> old_strategy_rows() const {
        std::vector<std::array<double, 5>> out(old_.n);
        for (int i = 0; i < old_.n; ++i) {
            for (int a = 0; a < 5; ++a) out[i][a] = entries_[i].strat[a];
        }
        return out;
    }

    std::vector<std::array<double, 5>> old_current_rows() const {
        std::vector<std::array<double, 5>> out(old_.n);
        for (int i = 0; i < old_.n; ++i) {
            const Entry& e = entries_[i];
            double sum = 0.0;
            for (int a = 0; a < 5; ++a) sum += e.regret[a];
            for (int a = 0; a < 5; ++a) {
                out[i][a] = (sum > 0.0) ? e.regret[a] / sum : 0.2;
            }
        }
        return out;
    }

    void debug_entry(uint32_t key) const {
        int idx = (key < key_index_.size()) ? key_index_[key] : -1;
        if (idx < 0) {
            std::fprintf(stderr, "DEBUG key=%u absent\n", key);
            return;
        }
        const Entry& e = entries_[idx];
        std::fprintf(stderr,
                     "DEBUG key=%u idx=%d visits=%llu visits_fold=%llu "
                     "regret=[%.3f %.3f %.3f %.3f %.3f] "
                     "strat=[%.3f %.3f %.3f %.3f %.3f]\n",
                     key, idx,
                     static_cast<unsigned long long>(e.visits),
                     static_cast<unsigned long long>(e.visits_fold),
                     e.regret[0], e.regret[1], e.regret[2], e.regret[3],
                     e.regret[4], e.strat[0], e.strat[1], e.strat[2],
                     e.strat[3], e.strat[4]);
        std::fprintf(stderr,
                     "DEBUG key=%u delta=[%.3f %.3f %.3f %.3f %.3f] "
                     "u=[%.3f %.3f %.3f %.3f %.3f] val=%.3f\n",
                     key, e.delta_sum[0], e.delta_sum[1], e.delta_sum[2],
                     e.delta_sum[3], e.delta_sum[4], e.u_sum[0], e.u_sum[1],
                     e.u_sum[2], e.u_sum[3], e.u_sum[4], e.val_sum);
    }

    std::vector<uint64_t> old_visit_rows() const {
        std::vector<uint64_t> out(old_.n * 2);
        for (int i = 0; i < old_.n; ++i) {
            out[2 * i] = entries_[i].visits;
            out[2 * i + 1] = entries_[i].visits_fold;
        }
        return out;
    }

    size_t entry_count() const { return entries_.size(); }

    int old_index_for_key(uint32_t key) const {
        return (key < key_index_.size()) ? key_index_[key] : -1;
    }

    uint64_t old_key_to_index(uint32_t key) const {
        return static_cast<uint64_t>(old_index_for_key(key));
    }

private:
    const std::vector<Deal>& deals_;
    const OldTable& old_;
    std::vector<int> key_index_;
    std::vector<Entry> entries_;
    uint64_t rng_state_;
    double init_scale_;
    double prior_weight_;
    bool avg_reach_;
    bool linear_weight_;
    bool plus_clamp_;
    bool preserve_nested_;

    const Deal* cur_deal_ = nullptr;
    int cur_button_ = 0;
    int cur_trav_ = 0;
    double cur_weight_ = 1.0;

    inline int entry_index(uint32_t key) {
        int idx = key_index_[key];
        if (idx < 0) {
            idx = static_cast<int>(entries_.size());
            Entry e;
            e.key = key;
            entries_.push_back(e);
            key_index_[key] = idx;
        }
        return idx;
    }

    inline uint32_t make_key(int street, int is_bb, int b, int sac, int pot,
                             int cost, int raises, int aggr) const {
        int potc = (pot > 45) + (pot > 130) + (pot > 380) + (pot > 1100) + (pot > 3000);
        int facing = 0;
        if (cost > 0) {
            double q = static_cast<double>(cost) / static_cast<double>(pot);
            facing = 1 + (q > 0.36) + (q > 0.55) + (q > 0.75) + (q > 0.9);
        }
        uint32_t k = static_cast<uint32_t>(street);
        k = k * 2 + static_cast<uint32_t>(is_bb);
        k = k * 169 + static_cast<uint32_t>(b);
        k = k * 3 + static_cast<uint32_t>(sac);
        k = k * 6 + static_cast<uint32_t>(potc);
        k = k * 6 + static_cast<uint32_t>(facing);
        k = k * 4 + static_cast<uint32_t>(raises > 3 ? 3 : raises);
        k = k * 3 + static_cast<uint32_t>(aggr);
        return k;
    }

    inline void strategy(const Entry& e, const int* legal, int nlegal,
                         double* probs) const {
        constexpr double ZERO[5] = {0, 0, 0, 0, 0};
        for (int a = 0; a < 5; ++a) probs[a] = ZERO[a];
        double sum = 0.0;
        for (int i = 0; i < nlegal; ++i) {
            int a = legal[i];
            double r = e.regret[a];
            if (r > 0.0) {
                probs[a] = r;
                sum += r;
            }
        }
        if (sum <= 0.0) {
            double u = 1.0 / static_cast<double>(nlegal);
            for (int i = 0; i < nlegal; ++i) probs[legal[i]] = u;
            return;
        }
        double inv = 1.0 / sum;
        for (int i = 0; i < nlegal; ++i) probs[legal[i]] *= inv;
    }

    inline int sample_action(const double* probs, const int* legal, int nlegal) {
        double x = rand01();
        double acc = 0.0;
        for (int i = 0; i < nlegal; ++i) {
            int a = legal[i];
            acc += probs[a];
            if (x <= acc) return a;
        }
        return legal[nlegal - 1];
    }

    inline double showdown_util(int put0, int put1, int outcome) const {
        int w = static_cast<int>(cur_deal_->win[outcome]);
        if (w == 0) return 0.0;
        if (w > 0) { // seat 0 wins
            return (cur_trav_ == 0) ? static_cast<double>(put1) : -static_cast<double>(put1);
        }
        // seat 1 wins
        return (cur_trav_ == 1) ? static_cast<double>(put0) : -static_cast<double>(put0);
    }

    double root_bet(int street, int t, int put0, int put1, int wag0, int wag1,
                    int acted, int raises, int last_raiser, int last_agg,
                    int outcome, double reach) {
        return bet(street, t, put0, put1, wag0, wag1, acted, raises,
                   last_raiser, last_agg, outcome, reach);
    }

    double bet(int street, int t, int put0, int put1, int wag0, int wag1,
               int acted, int raises, int last_raiser, int last_agg,
               int outcome, double reach) {
        const int o = 1 - t;
        int put[2] = {put0, put1};
        int wager[2] = {wag0, wag1};
        const int pot = put0 + put1;
        const int behind_t = STACK - put[t];
        const int behind_o = STACK - put[o];
        int cost = wager[o] - wager[t];
        if (cost < 0) cost = 0;
        if (cost > behind_t) cost = behind_t;

        int b;
        if (street == 0) b = cur_deal_->pre[t];
        else if (street == 1) b = cur_deal_->flop[t];
        else if (street == 2) b = cur_deal_->turn[t];
        else b = cur_deal_->river[outcome][t];

        int sac = 0;
        if (street == 4) {
            if (outcome == 1) sac = (t == 0) ? 1 : 2;
            else if (outcome == 2) sac = (t == 0) ? 2 : 1;
        }
        const int aggr = (last_agg < 0) ? 0 : (last_agg == t ? 1 : 2);
        const uint32_t key = make_key(street, (t != cur_button_) ? 1 : 0, b, sac,
                                      pot, cost, raises, aggr);
        const int idx = entry_index(key);

        int legal[5];
        int nlegal = 0;
        if (cost > 0) legal[nlegal++] = 0;
        legal[nlegal++] = 1;

        int to2 = -1, to3 = -1, to4 = -1;
        const bool can_raise = (behind_o > 0 && behind_t > cost);
        const int cap = (street == 0) ? 4 : 3;
        if (can_raise && raises < cap) {
            const int high = wager[t] + std::min(behind_t, behind_o + cost);
            const int low = std::min(high, wager[t] + cost + std::max(cost, 20));
            const double fracs[2] = {
                (street == 0) ? 0.75 : 0.45,
                (street == 0) ? 1.50 : 1.00
            };
            int sizes[2];
            for (int j = 0; j < 2; ++j) {
                const double raw = static_cast<double>(wager[t]) + cost +
                                   fracs[j] * static_cast<double>(pot + cost);
                int to = static_cast<int>(raw);
                if (to < low) to = low;
                else if (to > high) to = high;
                if (static_cast<double>(to - wager[t]) >
                    0.6 * static_cast<double>(behind_t)) {
                    to = high;
                }
                sizes[j] = to;
            }
            to2 = sizes[0];
            legal[nlegal++] = 2;
            if (sizes[1] != sizes[0]) {
                to3 = sizes[1];
                legal[nlegal++] = 3;
            }
            if (high != sizes[0] && high != sizes[1]) {
                to4 = high;
                legal[nlegal++] = 4;
            } else {
                to4 = high;
            }
        }

        double probs[5];
        strategy(entries_[idx], legal, nlegal, probs);

        if (t == cur_trav_) {
            entries_[idx].visits++;
            if (cost > 0) entries_[idx].visits_fold++;
            double old_reg[5];
            for (int a = 0; a < 5; ++a) old_reg[a] = entries_[idx].regret[a];
            double us[5] = {0, 0, 0, 0, 0};
            double value = 0.0;
            for (int li = 0; li < nlegal; ++li) {
                const int a = legal[li];
                double u;
                if (a == 0) {
                    u = -static_cast<double>(put[t]);
                } else if (a == 1) {
                    const double nr = reach * probs[a];
                    int np0 = put0, np1 = put1, nw0 = wag0, nw1 = wag1;
                    if (cost > 0) {
                        if (t == 0) { np0 += cost; nw0 += cost; }
                        else { np1 += cost; nw1 += cost; }
                    }
                    const int n_acted = acted + 1;
                    bool closed = (n_acted >= 2 && nw0 == nw1);
                    if (cost > 0 && (STACK - np0 == 0 || STACK - np1 == 0)) closed = true;
                    if (closed) {
                        u = advance(street, np0, np1, last_agg, last_raiser, outcome, nr);
                    } else {
                        u = bet(street, 1 - t, np0, np1, nw0, nw1, n_acted,
                                raises, last_raiser, last_agg, outcome, nr);
                    }
                } else {
                    const int to = (a == 2) ? to2 : (a == 3) ? to3 : to4;
                    int np0 = put0, np1 = put1, nw0 = wag0, nw1 = wag1;
                    if (t == 0) { np0 += to - wag0; nw0 = to; }
                    else { np1 += to - wag1; nw1 = to; }
                    u = bet(street, 1 - t, np0, np1, nw0, nw1, acted + 1,
                            raises + 1, t, last_agg, outcome,
                            reach * probs[a]);
                }
                us[a] = u;
                value += probs[a] * u;
            }
            Entry& e = entries_[idx];
            e.val_sum += value;
            for (int li = 0; li < nlegal; ++li) {
                const int a = legal[li];
                const double d = us[a] - value;
                e.delta_sum[a] += d;
                e.u_sum[a] += us[a];
                double nr = (preserve_nested_ ? e.regret[a] : old_reg[a]) + d;
                e.regret[a] = plus_clamp_ ? ((nr > 0.0) ? nr : 0.0) : nr;
            }
            const double w = cur_weight_ * (avg_reach_ ? reach : 1.0);
            if (w > 0.0) {
                for (int li = 0; li < nlegal; ++li) {
                    const int a = legal[li];
                    e.strat[a] += w * probs[a];
                }
            }
            return value;
        }

        // Opponent node: sample one action and traverse it.
        const int a = sample_action(probs, legal, nlegal);
        if (a == 0) {
            return (t == cur_trav_) ? -static_cast<double>(put[t])
                                    : static_cast<double>(put[t]);
        }
        if (a == 1) {
            int np0 = put0, np1 = put1, nw0 = wag0, nw1 = wag1;
            if (cost > 0) {
                if (t == 0) { np0 += cost; nw0 += cost; }
                else { np1 += cost; nw1 += cost; }
            }
            const int n_acted = acted + 1;
            bool closed = (n_acted >= 2 && nw0 == nw1);
            if (cost > 0 && (STACK - np0 == 0 || STACK - np1 == 0)) closed = true;
            if (closed) {
                return advance(street, np0, np1, last_agg, last_raiser, outcome, reach);
            }
            return bet(street, 1 - t, np0, np1, nw0, nw1, n_acted, raises,
                       last_raiser, last_agg, outcome, reach);
        }
        const int to = (a == 2) ? to2 : (a == 3) ? to3 : to4;
        int np0 = put0, np1 = put1, nw0 = wag0, nw1 = wag1;
        if (t == 0) { np0 += to - wag0; nw0 = to; }
        else { np1 += to - wag1; nw1 = to; }
        return bet(street, 1 - t, np0, np1, nw0, nw1, acted + 1, raises + 1,
                   t, last_agg, outcome, reach);
    }

    double advance(int street, int put0, int put1, int last_agg,
                   int last_raiser, int outcome, double reach) {
        if (street == 4) return showdown_util(put0, put1, outcome);
        const int aggr = (last_raiser != -1) ? last_raiser : last_agg;
        const bool allin = (STACK - put0 == 0) || (STACK - put1 == 0);
        if (allin) return guillotine(put0, put1, aggr, reach);
        if (street == 0) {
            return bet(1, 1 - cur_button_, put0, put1, 0, 0, 0, 0, -1, aggr,
                       outcome, reach);
        }
        if (street == 1) {
            return bet(2, 1 - cur_button_, put0, put1, 0, 0, 0, 0, -1, aggr,
                       outcome, reach);
        }
        // street == 2 -> turn closed -> guillotine
        return guillotine(put0, put1, aggr, reach);
    }

    double guillotine(int put0, int put1, int last_agg, double reach) {
        uint32_t keys[2];
        const int pot = put0 + put1;
        for (int p = 0; p < 2; ++p) {
            const int aggr = (last_agg < 0) ? 0 : (last_agg == p ? 1 : 2);
            keys[p] = make_key(3, (p != cur_button_) ? 1 : 0, cur_deal_->guil[p],
                               0, pot, 0, 0, aggr);
        }
        const int idx0 = entry_index(keys[0]);
        const int idx1 = entry_index(keys[1]);
        const int my_idx = (cur_trav_ == 0) ? idx0 : idx1;
        const int opp_idx = (cur_trav_ == 0) ? idx1 : idx0;
        const int legal[2] = {0, 1};
        double opp_probs[5], my_probs[5];
        strategy(entries_[opp_idx], legal, 2, opp_probs);
        strategy(entries_[my_idx], legal, 2, my_probs);
        const int opp_act = (rand01() <= opp_probs[0]) ? 0 : 1;
        entries_[my_idx].visits++;

        double old_reg[5];
        for (int a = 0; a < 5; ++a) old_reg[a] = entries_[my_idx].regret[a];
        double us[2] = {0.0, 0.0};
        double value = 0.0;
        const bool allin = (STACK - put0 == 0) || (STACK - put1 == 0);
        for (int a = 0; a < 2; ++a) {
            int a0, a1;
            if (cur_trav_ == 0) { a0 = a; a1 = opp_act; }
            else { a0 = opp_act; a1 = a; }
            int outcome;
            if (a0 && a1) outcome = 0;
            else if (a0) outcome = 1;
            else if (a1) outcome = 2;
            else outcome = 0;
            const double nrch = reach * my_probs[a];
            double u;
            if (allin) {
                u = showdown_util(put0, put1, outcome);
            } else {
                u = bet(4, 1 - cur_button_, put0, put1, 0, 0, 0, 0, -1,
                        last_agg, outcome, nrch);
            }
            us[a] = u;
            value += my_probs[a] * u;
        }
        Entry& e = entries_[my_idx];
        e.val_sum += value;
        for (int a = 0; a < 2; ++a) {
            const double d = us[a] - value;
            e.delta_sum[a] += d;
            e.u_sum[a] += us[a];
            double nr = old_reg[a] + d;
            e.regret[a] = plus_clamp_ ? ((nr > 0.0) ? nr : 0.0) : nr;
        }
        const double w = cur_weight_ * (avg_reach_ ? reach : 1.0);
        if (w > 0.0) {
            for (int a = 0; a < 2; ++a) e.strat[a] += w * my_probs[a];
        }
        return value;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string pool_path = "training_cache/pool.bin";
    std::string old_path = "training_cache/old_blueprint.bin";
    std::string out_path = "training_cache/trained_probs.bin";
    std::string current_out_path;
    std::string visits_out_path;
    std::vector<uint32_t> debug_keys;
    int threads = 4;
    int64_t iterations_per_thread = 1000000;
    uint64_t seed = 20261230ULL;
    double init_scale = 100.0;
    double prior_weight = 50.0;
    bool avg_reach = true;
    bool linear_weight = true;
    bool plus_clamp = true;
    bool preserve_nested = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pool") pool_path = need();
        else if (a == "--old") old_path = need();
        else if (a == "--out") out_path = need();
        else if (a == "--out-current") current_out_path = need();
        else if (a == "--out-visits") visits_out_path = need();
        else if (a == "--debug-key") debug_keys.push_back(static_cast<uint32_t>(std::strtoul(need(), nullptr, 10)));
        else if (a == "--threads") threads = std::atoi(need());
        else if (a == "--iterations-per-thread") iterations_per_thread = std::atoll(need());
        else if (a == "--seed") seed = std::strtoull(need(), nullptr, 10);
        else if (a == "--init-scale") init_scale = std::atof(need());
        else if (a == "--prior-weight") prior_weight = std::atof(need());
        else if (a == "--avg-reach") avg_reach = std::atoi(need()) != 0;
        else if (a == "--linear-weight") linear_weight = std::atoi(need()) != 0;
        else if (a == "--plus") plus_clamp = std::atoi(need()) != 0;
        else if (a == "--preserve-nested") preserve_nested = std::atoi(need()) != 0;
        else {
            std::cerr << "unknown arg " << a << "\n";
            return 2;
        }
    }
    if (threads < 1) threads = 1;
    const auto t_load0 = std::chrono::steady_clock::now();
    std::vector<Deal> deals = load_pool(pool_path);
    OldTable old = load_old(old_path);
    const auto t_train0 = std::chrono::steady_clock::now();
    std::cerr << "loaded " << deals.size() << " deals, old rows=" << old.n
              << ", threads=" << threads
              << ", iterations/thread=" << iterations_per_thread << "\n";

    std::vector<std::vector<std::array<double, 5>>> per_thread(threads);
    std::vector<std::vector<std::array<double, 5>>> per_thread_current(threads);
    std::vector<std::vector<uint64_t>> per_thread_visits(threads);
    std::vector<size_t> per_thread_entries(threads, 0);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (int ti = 0; ti < threads; ++ti) {
        workers.emplace_back([&, ti]() {
            uint64_t s = seed + 1000003ULL * static_cast<uint64_t>(ti) + 17ULL;
            if (s == 0) s = 1;
            Trainer tr(deals, old, s, init_scale, prior_weight, avg_reach, linear_weight, plus_clamp, preserve_nested);
            char label[32];
            std::snprintf(label, sizeof(label), "t%d", ti);
            tr.run(iterations_per_thread, ti == 0, label);
            per_thread[ti] = tr.old_strategy_rows();
            per_thread_current[ti] = tr.old_current_rows();
            per_thread_visits[ti] = tr.old_visit_rows();
            per_thread_entries[ti] = tr.entry_count();
            if (ti == 0) {
                for (uint32_t k : debug_keys) tr.debug_entry(k);
            }
        });
    }
    for (auto& th : workers) th.join();
    const auto t_train1 = std::chrono::steady_clock::now();
    double train_s = std::chrono::duration<double>(t_train1 - t_train0).count();
    double load_s = std::chrono::duration<double>(t_train0 - t_load0).count();

    std::vector<std::array<double, 5>> sum(old.n);
    for (int i = 0; i < old.n; ++i) {
        for (int a = 0; a < 5; ++a) {
            double v = 0.0;
            for (int ti = 0; ti < threads; ++ti) v += per_thread[ti][i][a];
            sum[i][a] = v;
        }
    }
    std::vector<double> probs(static_cast<size_t>(old.n) * 5);
    for (int i = 0; i < old.n; ++i) {
        double s = 0.0;
        for (int a = 0; a < 5; ++a) s += sum[i][a];
        if (s <= 0.0) {
            s = 0.0;
            for (int a = 0; a < 5; ++a) s += old.probs[i][a];
            for (int a = 0; a < 5; ++a) {
                probs[5 * i + a] = (s > 0.0) ? old.probs[i][a] / s : 0.2;
            }
        } else {
            for (int a = 0; a < 5; ++a) probs[5 * i + a] = sum[i][a] / s;
        }
    }
    {
        std::ofstream f(out_path, std::ios::binary);
        if (!f) {
            std::cerr << "cannot write " << out_path << "\n";
            return 2;
        }
        int32_t n = old.n;
        f.write(reinterpret_cast<const char*>(&n), 4);
        f.write(reinterpret_cast<const char*>(old.keys.data()),
                static_cast<size_t>(old.n) * 4);
        f.write(reinterpret_cast<const char*>(probs.data()),
                static_cast<size_t>(old.n) * 5 * sizeof(double));
    }
    if (!current_out_path.empty()) {
        std::vector<double> cur(static_cast<size_t>(old.n) * 5);
        for (int i = 0; i < old.n; ++i) {
            double s = 0.0;
            for (int a = 0; a < 5; ++a) {
                double v = 0.0;
                for (int ti = 0; ti < threads; ++ti) v += per_thread_current[ti][i][a];
                cur[5 * i + a] = v;
                s += v;
            }
            if (s > 0.0) {
                for (int a = 0; a < 5; ++a) cur[5 * i + a] /= s;
            } else {
                for (int a = 0; a < 5; ++a) cur[5 * i + a] = 0.2;
            }
        }
        std::ofstream f(current_out_path, std::ios::binary);
        int32_t n = old.n;
        f.write(reinterpret_cast<const char*>(&n), 4);
        f.write(reinterpret_cast<const char*>(old.keys.data()),
                static_cast<size_t>(old.n) * 4);
        f.write(reinterpret_cast<const char*>(cur.data()),
                static_cast<size_t>(old.n) * 5 * sizeof(double));
    }
    if (!visits_out_path.empty()) {
        std::vector<uint64_t> visits(static_cast<size_t>(old.n) * 2, 0);
        for (int i = 0; i < old.n; ++i) {
            for (int ti = 0; ti < threads; ++ti) {
                visits[2 * i] += per_thread_visits[ti][2 * i];
                visits[2 * i + 1] += per_thread_visits[ti][2 * i + 1];
            }
        }
        std::ofstream f(visits_out_path, std::ios::binary);
        int32_t n = old.n;
        f.write(reinterpret_cast<const char*>(&n), 4);
        f.write(reinterpret_cast<const char*>(old.keys.data()),
                static_cast<size_t>(old.n) * 4);
        f.write(reinterpret_cast<const char*>(visits.data()),
                static_cast<size_t>(old.n) * 2 * sizeof(uint64_t));
    }
    const int64_t total_iters = iterations_per_thread * static_cast<int64_t>(threads);
    std::cerr << "TRAIN_SUMMARY total_iterations=" << total_iters
              << " threads=" << threads
              << " iterations_per_thread=" << iterations_per_thread
              << " training_seconds=" << train_s
              << " load_seconds=" << load_s
              << " old_rows=" << old.n
              << " entries_t0=" << per_thread_entries[0] << "\n";
    return 0;
}
