// SPDX-License-Identifier: GPL-3.0-or-later
#include "eval_cache.hpp"

namespace eclipse::eval_cache {

std::atomic<std::uint64_t> g_table[kSize];

void clear() noexcept {
    for (auto& e : g_table) e.store(0, std::memory_order_relaxed);
}

}  // namespace eclipse::eval_cache
