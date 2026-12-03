// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>

#include "eval.hpp"

namespace eclipse::eval_cache {

// Direct-mapped, lockless cache of static evaluations keyed by Zobrist hash.
//
// The NNUE eval is a pure function of the board, and with the wide net the
// layers after the feature transformer are the bulk of a node's cost, so
// alpha-beta (which re-evaluates every transposition, every IID / singular /
// re-search revisit of a node) gets real nodes per second out of this.
//
// Each entry is ONE 64-bit word: the key's upper 32 bits in the high half and
// the score in the low half, written and read with a single relaxed atomic, so
// a concurrent store can never pair one position's key with another's score.
// The low kSizeBits of the key pick the slot, so a hit means 32 + kSizeBits
// key bits matched.
//
// Must be cleared whenever the net changes (setoption EvalFile).

constexpr int           kSizeBits = 21;            // 2M entries x 8 B = 16 MB
constexpr std::uint64_t kSize     = 1ull << kSizeBits;
constexpr std::uint64_t kMask     = kSize - 1;

extern std::atomic<std::uint64_t> g_table[kSize];

inline bool probe(std::uint64_t key, Score& out) noexcept {
    const std::uint64_t e = g_table[key & kMask].load(std::memory_order_relaxed);
    if ((e >> 32) != (key >> 32) || e == 0) return false;
    out = static_cast<Score>(static_cast<std::int32_t>(static_cast<std::uint32_t>(e)));
    return true;
}

inline void store(std::uint64_t key, Score score) noexcept {
    const std::uint64_t e = (key & 0xFFFFFFFF00000000ull)
                          | static_cast<std::uint32_t>(static_cast<std::int32_t>(score));
    g_table[key & kMask].store(e, std::memory_order_relaxed);
}

void clear() noexcept;

}  // namespace eclipse::eval_cache
