// SPDX-License-Identifier: GPL-3.0-or-later
#include "policy.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "types.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <memory>
#ifdef ECLIPSE_HAVE_ONNX
#include <onnxruntime_cxx_api.h>
#ifdef __APPLE__
#include <coreml_provider_factory.h>
#endif
#endif

namespace eclipse::policy {

namespace {

#ifdef ECLIPSE_HAVE_ONNX
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "EclipsePolicy");
Ort::SessionOptions session_options;
std::unique_ptr<Ort::Session> session;
#else
// Built without ONNX Runtime: there is never a session, so every ONNX path
// takes its no-session fallback (NNUE priors / neutral root info).
struct NoSession {};
std::unique_ptr<NoSession> session;
#endif

// Default to NNUE-derived priors; the ONNX path stays available for A/B and
// can be re-enabled via the UCI `PolicyMode onnx` option.
Mode g_mode = Mode::Nnue;

const int kInputPlanes = 112;
const int kBoardSize = 8;
const int kPolicySize = 1858;

// Map from UCI move string to Lc0 policy index.
std::map<std::string, int> uci_to_idx;
std::vector<std::string> idx_to_uci;

[[maybe_unused]] bool init_policy_map(const std::string& path) {
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec).string();
    std::cout << "info string Trying to open policy map: " << path << " in " << cwd << std::endl;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cout << "info string Failed to open: " << path << std::endl;
        return false;
    }

    uci_to_idx.clear();
    idx_to_uci.clear();
    idx_to_uci.resize(kPolicySize);

    std::string line;
    int count = 0;
    while (std::getline(file, line)) {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        
        try {
            int idx = std::stoi(line.substr(0, colon));
            std::string uci = line.substr(colon + 1);
            if (idx >= 0 && idx < kPolicySize) {
                idx_to_uci[static_cast<size_t>(idx)] = uci;
                uci_to_idx[uci] = idx;
                count++;
            }
        } catch (...) {
            continue;
        }
    }
    
    if (count > 0) {
        std::cout << "info string Loaded " << count << " policy moves from " << path << std::endl;
        return true;
    }
    return false;
}

// Lc0 112-plane encoding.
//
// Plane layout (matches lczero classical position encoder):
//   0..103   : 8 history frames * 13 planes each
//                per frame: 6 our piece types, 6 their piece types, 1 repetition
//   104..107 : castling rights (us KS, us QS, them KS, them QS)
//   108      : side-to-move (1 if Black to move)
//   109      : 50-move counter / 100 (normalized [0, 1])
//   110      : all 1s (positional bias / "always-on" plane)
//   111      : always 0
//
// We don't thread move history through MCTS yet, so the 8 history frames are
// all filled with the *current* position. Lc0 nets saw identical-frames inputs
// during early-game training (before move 8), so degraded gracefully - we
// recover most of the policy quality this way without a search-side refactor.
// True history threading can come as Phase 5.
[[maybe_unused]] void tensorize(const Position& pos, float* input) {
    std::fill(input, input + kInputPlanes * kBoardSize * kBoardSize, 0.0f);

    const Color us   = pos.side_to_move();
    const Color them = ~us;

    // Fill the 13 planes of one history frame at plane_base.
    auto fill_frame = [&](int plane_base) {
        // Our pieces - 6 planes (P, N, B, R, Q, K -> 0..5)
        for (int pt = Pawn; pt <= King; ++pt) {
            Bitboard b = pos.pieces(us, PieceType(pt));
            while (b) {
                Square s = pop_lsb(b);
                const int sq_idx = (us == White) ? static_cast<int>(s)
                                                  : static_cast<int>(s ^ 56);
                input[(plane_base + (pt - Pawn)) * 64 + sq_idx] = 1.0f;
            }
        }
        // Their pieces - 6 planes (offsets 6..11)
        for (int pt = Pawn; pt <= King; ++pt) {
            Bitboard b = pos.pieces(them, PieceType(pt));
            while (b) {
                Square s = pop_lsb(b);
                const int sq_idx = (us == White) ? static_cast<int>(s)
                                                  : static_cast<int>(s ^ 56);
                input[(plane_base + 6 + (pt - Pawn)) * 64 + sq_idx] = 1.0f;
            }
        }
        // Plane base+12: repetition indicator - left zero (we don't track
        // 3-fold rep at the policy layer; MCTS already terminates on it).
    };

    // 8 history frames * 13 planes = 104 planes (0..103).
    for (int frame = 0; frame < 8; ++frame) {
        fill_frame(frame * 13);
    }

    // Castling rights, perspective-relative.
    const CastlingRights cr = pos.castling_rights();
    const CastlingRights us_ks   = (us == White) ? WhiteKingside  : BlackKingside;
    const CastlingRights us_qs   = (us == White) ? WhiteQueenside : BlackQueenside;
    const CastlingRights them_ks = (us == White) ? BlackKingside  : WhiteKingside;
    const CastlingRights them_qs = (us == White) ? BlackQueenside : WhiteQueenside;
    if (cr & us_ks)   std::fill_n(input + 104 * 64, 64, 1.0f);
    if (cr & us_qs)   std::fill_n(input + 105 * 64, 64, 1.0f);
    if (cr & them_ks) std::fill_n(input + 106 * 64, 64, 1.0f);
    if (cr & them_qs) std::fill_n(input + 107 * 64, 64, 1.0f);

    // Side-to-move marker. Lc0 convention is 1 if Black to move. Note that
    // the board has already been mirrored to "us"'s frame above, so this
    // plane gives the network a small bias signal about whose POV it's in.
    if (us == Black) std::fill_n(input + 108 * 64, 64, 1.0f);

    // 50-move counter / 100, clipped. Capped at 100 plies so the plane stays
    // in [0, 1].
    const float rule50 = std::min(100, pos.halfmove_clock()) / 100.0f;
    std::fill_n(input + 109 * 64, 64, rule50);

    // Always-on plane 110.
    std::fill_n(input + 110 * 64, 64, 1.0f);
    // Plane 111 stays zero.
}

} // namespace

bool load(const std::string& path) {
#ifndef ECLIPSE_HAVE_ONNX
    std::cout << "info string PolicyFile ignored: this build has no ONNX Runtime "
                 "(rebuild with -DECLIPSE_ONNX=ON): " << path << std::endl;
    return false;
#else
    std::cout << "info string Loading policy from: " << path << std::endl;
    try {
        // IntraOpNumThreads=1: critical for multi-threaded MCTS. Each MCTS
        // worker calls session.Run() concurrently from its own thread. If we
        // let each Run() grab all cores (IntraOp=0), N workers contend over
        // the same N cores and net throughput collapses to ~1-worker
        // performance. With IntraOp=1, N workers can actually run in parallel
        // on N cores. Costs ~3-5x on threads=1 workloads but is the right
        // default for the Lichess-bot / production use case (Threads>=4).
        //
        // Inter-op stays at 1: we never run multiple ops of one model in
        // parallel; concurrency comes from concurrent Run() calls, not from
        // splitting a single inference.
        //
        // ORT_ENABLE_ALL graph optimization unchanged - cheap, helps both
        // single- and multi-threaded paths.
        session_options.SetIntraOpNumThreads(1);
        session_options.SetInterOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef __APPLE__
        // CoreML EP: dispatches supported ops to the Apple Neural Engine
        // (Apple Silicon) or the discrete/integrated GPU via Metal (Intel
        // Macs with Radeon Vega / Iris). Ops the EP can't handle silently
        // fall back to the CPU EP, so this is safe to always enable. Honor
        // ECLIPSE_DISABLE_COREML=1 as an escape hatch for triage.
        //
        // First-run cost: ORT compiles supported subgraphs to MLProgram
        // format, which can take a few seconds on a large transformer. The
        // result is cached in /tmp by default; survives within a process but
        // not across processes (would need ModelCacheDirectory for that).
        bool coreml_disabled = false;
        if (const char* env_disable = std::getenv("ECLIPSE_DISABLE_COREML")) {
            coreml_disabled = env_disable[0] != '\0' && env_disable[0] != '0';
        }
        if (!coreml_disabled) {
            try {
                uint32_t coreml_flags = COREML_FLAG_USE_NONE;
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CoreML(
                    session_options, coreml_flags));
                std::cout << "info string CoreML EP enabled "
                             "(falls back to CPU for unsupported ops)" << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "info string CoreML EP unavailable, using CPU only: "
                          << e.what() << std::endl;
            }
        }
#endif

        session = std::make_unique<Ort::Session>(env, path.c_str(), session_options);
        std::cout << "info string Policy NN loaded: " << path << std::endl;

        // Resolve lc0_policy_map.txt relative to the .onnx we just opened.
        // The canonical home is `data/lc0_policy_map.txt`; we also look in the
        // same directory as `path` (handy if the user keeps weights in a
        // non-standard location) and finally the CWD.
        std::vector<std::string> candidates;
        auto slash = path.find_last_of('/');
        if (slash != std::string::npos) {
            candidates.push_back(path.substr(0, slash + 1) + "lc0_policy_map.txt");
        }
        candidates.push_back("data/lc0_policy_map.txt");
        candidates.push_back("lc0_policy_map.txt");

        bool loaded_map = false;
        for (const auto& c : candidates) {
            if (init_policy_map(c)) { loaded_map = true; break; }
        }
        if (!loaded_map) {
            std::cerr << "info string Warning: lc0_policy_map.txt not found; "
                         "policy net will fall back to uniform priors "
                         "(expect very weak play)." << std::endl;
        }
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading policy net: " << e.what() << std::endl;
        return false;
    }
#endif
}

RootInfo get_root_info(const Position& pos) {
    RootInfo result;  // defaults: 60 plies left, 0 cp
    if (!session) return result;
#ifndef ECLIPSE_HAVE_ONNX
    (void)pos;
    return result;
#else

    std::vector<float> input_tensor_values(1 * kInputPlanes * kBoardSize * kBoardSize);
    tensorize(pos, input_tensor_values.data());

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> input_shape = {1, kInputPlanes, kBoardSize, kBoardSize};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_tensor_values.data(), input_tensor_values.size(),
        input_shape.data(), input_shape.size());

    // Request WDL + MLH only. Policy is computed by the network anyway but
    // we don't read it - that's get_policy()'s job.
    const char* input_names[]  = {"/input/planes"};
    const char* output_names[] = {"/output/policy", "/output/wdl", "/output/mlh"};
    auto output_tensors = session->Run(Ort::RunOptions{nullptr},
                                        input_names, &input_tensor, 1,
                                        output_names, 3);

    const float* wdl = output_tensors[1].GetTensorMutableData<float>();
    const float  pw = wdl[0], pd = wdl[1], pl = wdl[2];

    // Convert WDL to a centipawn-ish score. Two reasonable choices:
    //   (a) cheap linear:  cp = 410 * (pw - pl)
    //   (b) log-odds:      cp = 410 * 0.5 * ln((pw + pd/2) / (pl + pd/2))
    // (b) better matches the sigmoid-trained NNUE scale at the extremes but
    // both are dominated by NNUE in current usage. Going with (a) for speed.
    result.value_cp = static_cast<int>(410.0f * (pw - pl));

    const float mlh = output_tensors[2].GetTensorMutableData<float>()[0];
    // The MLH head outputs an unbounded positive scalar; clamp to a sane
    // window so a bad prediction can't make time management nonsensical.
    result.mlh_plies = std::clamp(mlh, 2.0f, 200.0f);

    return result;
#endif
}

namespace {

// Softmax temperature in centipawns. T=200 puts a 1-pawn improvement at
// e^0.5 ≈ 1.65x prior weight and a queen-worth swing (~900cp) at e^4.5 ≈ 90x,
// which roughly matches the spread Lc0's policy net gives in tactical
// positions while keeping quiet moves close-to-uniform.
constexpr float kPolicyTempCp   = 200.0f;
// Clamp evaluations before the softmax so mate scores (which NNUE returns
// near ±kMateScore) don't blow up exp(). 2000cp is "completely winning" —
// any higher and the prior is effectively 1.0 anyway.
constexpr float kMaxAbsPriorCp  = 2000.0f;

std::map<Move, float> get_policy_nnue_impl(const Position& pos) {
    MoveList moves;
    Position temp = pos;
    generate_legal_moves(temp, moves);

    std::map<Move, float> distribution;
    if (moves.size == 0) return distribution;

    // Prime the accumulator so each do_move stays on the incremental fast
    // path. If NNUE isn't loaded, evaluate() falls back to material eval and
    // acc.computed stays false — that's fine, do_move just skips the
    // accumulator update and refresh-on-read handles it lazily.
    (void) nnue::evaluate(temp);

    std::vector<nnue::Accumulator> accs(static_cast<std::size_t>(moves.size));
    std::vector<Color> stms(static_cast<std::size_t>(moves.size));
    for (int i = 0; i < moves.size; ++i) {
        StateInfo st;
        temp.do_move(moves[i], st);
        accs[static_cast<std::size_t>(i)] = temp.accumulator();
        // After do_move, side_to_move is the opponent.
        stms[static_cast<std::size_t>(i)] = temp.side_to_move();
        temp.undo_move(moves[i], st);
    }

    std::vector<Score> scores(static_cast<std::size_t>(moves.size));
    nnue::evaluate_batch(accs.data(), stms.data(), scores.data(), moves.size);

    std::vector<float> evals(static_cast<std::size_t>(moves.size));
    for (int i = 0; i < moves.size; ++i) {
        // nnue::evaluate_batch returns scores from side-to-move's perspective.
        // After do_move, side-to-move is the opponent, so we negate to get
        // the score from *our* (the caller's) perspective. Higher = better.
        const float v = -static_cast<float>(scores[static_cast<std::size_t>(i)]);
        evals[static_cast<std::size_t>(i)] = std::clamp(v, -kMaxAbsPriorCp, kMaxAbsPriorCp);
    }

    // Numerically-stable softmax: subtract max before exp.
    float max_v = evals[0];
    for (float v : evals) if (v > max_v) max_v = v;

    float sum = 0.0f;
    for (float& v : evals) {
        v = std::exp((v - max_v) / kPolicyTempCp);
        sum += v;
    }

    if (sum > 0.0f) {
        for (int i = 0; i < moves.size; ++i) {
            distribution[moves[i]] = evals[static_cast<std::size_t>(i)] / sum;
        }
    } else {
        const float uniform = 1.0f / static_cast<float>(moves.size);
        for (const Move m : moves) distribution[m] = uniform;
    }
    return distribution;
}

std::map<Move, float> get_policy_onnx_impl(const Position& pos);

}  // namespace

void set_mode(Mode m) noexcept { g_mode = m; }
Mode get_mode() noexcept       { return g_mode; }

std::map<Move, float> get_policy(const Position& pos) {
    if (g_mode == Mode::Nnue) return get_policy_nnue_impl(pos);
    return get_policy_onnx_impl(pos);
}

namespace {

std::map<Move, float> get_policy_onnx_impl(const Position& pos) {
    if (!session || uci_to_idx.empty()) {
        // Fallback to uniform if no session or no map
        MoveList moves;
        Position temp_pos = pos;
        generate_legal_moves(temp_pos, moves);
        std::map<Move, float> distribution;
        if (moves.size == 0) return distribution;
        float prob = 1.0f / static_cast<float>(moves.size);
        for (const Move m : moves) distribution[m] = prob;
        return distribution;
    }
#ifndef ECLIPSE_HAVE_ONNX
    return {};  // unreachable: no session without ONNX Runtime
#else

    std::vector<float> input_tensor_values(1 * kInputPlanes * kBoardSize * kBoardSize);
    tensorize(pos, input_tensor_values.data());

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> input_shape = {1, kInputPlanes, kBoardSize, kBoardSize};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_tensor_values.data(), input_tensor_values.size(), 
        input_shape.data(), input_shape.size());

    // Tensor names match what `lc0 leela2onnx` emits for modern T-series nets
    // (attention-policy + WDL head). The old "input"/"policy"/"value" naming
    // belonged to the legacy CNN export path.
    //
    // WDL output is requested but ignored here - we only consume policy. If a
    // future caller wants game-result probabilities for value-net usage, read
    // output_tensors[1] which is a 3-element [P(win), P(draw), P(loss)] tensor.
    const char* input_names[]  = {"/input/planes"};
    const char* output_names[] = {"/output/policy", "/output/wdl"};

    auto output_tensors = session->Run(Ort::RunOptions{nullptr},
                                        input_names, &input_tensor, 1,
                                        output_names, 2);
    auto& policy_tensor = output_tensors[0];

    float* policy_logits = policy_tensor.GetTensorMutableData<float>();

    // Per-call debug print is noisy in real search; uncomment when triaging.
    // std::cout << "info string Logits: " << policy_logits[0] << ", " << policy_logits[1] << std::endl;

    // Softmax over legal moves
    MoveList moves;
    Position temp_pos = pos;
    generate_legal_moves(temp_pos, moves);
    
    std::map<Move, float> distribution;
    if (moves.size == 0) return distribution;

    Color us = pos.side_to_move();
    float sum = 0.0f;

    for (const Move m : moves) {
        Move model_m = m;
        if (us == Black) {
            Square f = flip_rank(m.from());
            Square t = flip_rank(m.to());
            if (m.type() == Move::Promotion) {
                model_m = Move::make_promotion(f, t, m.promotion_piece());
            } else if (m.type() == Move::EnPassant) {
                model_m = Move::make_en_passant(f, t);
            } else if (m.type() == Move::Castling) {
                model_m = Move::make_castling(f, t);
            } else {
                model_m = Move(f, t);
            }
        }
        
        std::string uci = model_m.to_uci();
        float logit = -10.0f; 
        auto it = uci_to_idx.find(uci);
        if (it != uci_to_idx.end()) {
            logit = policy_logits[it->second];
        }
        
        float prob = std::exp(logit);
        distribution[m] = prob;
        sum += prob;
    }

    if (sum > 0) {
        for (auto& [move, prob] : distribution) {
            prob /= sum;
        }
    } else {
        float uniform = 1.0f / static_cast<float>(moves.size);
        for (const Move m : moves) distribution[m] = uniform;
    }

    return distribution;
#endif
}

}  // namespace

}  // namespace eclipse::policy
