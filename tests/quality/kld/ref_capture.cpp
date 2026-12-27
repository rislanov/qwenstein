#include <ggml-backend.h>
#include <llama.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;
constexpr int vocab = 248320;
constexpr int context = 4096;
constexpr int batch_size = 512;
constexpr uint32_t topk = 256;
constexpr uint32_t magic = 0x324c4b51; // QKL2
static_assert(std::endian::native == std::endian::little);

struct Options {
    bool record;
    bool cuda;
    bool generate;
    int cpu_moe = 26;
    int threads = 6;
    int score_threads = 1;
    int ubatch = batch_size;
    std::string model;
    fs::path corpus, out, reference;
};

Options options(int argc, char** argv) {
    if (argc < 2 || (argc - 2) % 2 != 0) throw std::runtime_error("invalid arguments");
    const std::string action = argv[1];
    if (action != "record" && action != "compare" && action != "generate") {
        throw std::runtime_error("expected record, compare or generate");
    }
    Options cfg{};
    cfg.record = action == "record";
    cfg.generate = action == "generate";
    std::string backend;
    for (int i = 2; i < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--backend") backend = value;
        else if (flag == "--model") cfg.model = value;
        else if (flag == "--corpus") cfg.corpus = value;
        else if (flag == "--out") cfg.out = value;
        else if (flag == "--ref") cfg.reference = value;
        else if (flag == "--n-cpu-moe" || flag == "--threads" || flag == "--score-threads" || flag == "--ubatch") {
            int count;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
            const int min = flag == "--n-cpu-moe" ? 0 : 1;
            const int max = flag == "--n-cpu-moe" ? 40 : flag == "--ubatch" ? batch_size : 20;
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || count < min || count > max) {
                throw std::runtime_error("invalid count for " + flag);
            }
            if (flag == "--n-cpu-moe") cfg.cpu_moe = count;
            else if (flag == "--threads") cfg.threads = count;
            else if (flag == "--score-threads") cfg.score_threads = count;
            else cfg.ubatch = count;
        } else throw std::runtime_error("unknown option: " + flag);
    }
    if (backend != "cpu" && backend != "cuda") throw std::runtime_error("expected --backend cpu|cuda");
    cfg.cuda = backend == "cuda";
    if (cfg.model.empty() || cfg.corpus.empty() || cfg.out.empty() || (action == "compare" && cfg.reference.empty())) {
        throw std::runtime_error("required: --model <shard1> --corpus <json> --out <path> and --ref <dir> for compare");
    }
    return cfg;
}

template<class T> void write(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template<class T> void read(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
}

struct Row {
    float tail;
    std::array<uint32_t, topk> ids;
    std::array<ggml_fp16_t, topk> half;
};

using Rank = std::array<uint32_t, topk>;
using LogWeights = std::array<double, topk + 1>;

Rank ranking(const float* logits, std::vector<uint32_t>& index) {
    if (!std::all_of(logits, logits + vocab, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("non-finite logits");
    }
    std::iota(index.begin(), index.end(), 0);
    std::partial_sort(index.begin(), index.begin() + topk, index.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    Rank ids;
    std::copy_n(index.begin(), topk, ids.begin());
    return ids;
}

Row distribution(const float* logits, const Rank& ids, std::vector<uint8_t>& selected) {
    std::fill(selected.begin(), selected.end(), 0);
    double peak = -std::numeric_limits<double>::infinity();
    for (uint32_t id : ids) {
        if (id >= vocab || selected[id]) throw std::runtime_error("invalid reference token IDs");
        selected[id] = 1;
        peak = std::max(peak, static_cast<double>(logits[id]));
    }
    double tail_peak = -std::numeric_limits<double>::infinity();
    for (int id = 0; id < vocab; ++id) {
        if (!selected[id]) tail_peak = std::max(tail_peak, static_cast<double>(logits[id]));
    }
    double tail_sum = 0.0;
    for (int id = 0; id < vocab; ++id) {
        if (!selected[id]) tail_sum += std::exp(static_cast<double>(logits[id]) - tail_peak);
    }
    Row row{};
    row.tail = static_cast<float>(tail_peak - peak + std::log(tail_sum));
    row.ids = ids;
    for (uint32_t i = 0; i < topk; ++i) {
        row.half[i] = ggml_fp32_to_fp16(static_cast<float>(logits[ids[i]] - peak));
    }
    return row;
}

LogWeights read_log_weights(const Row& row) {
    LogWeights weights;
    for (uint32_t i = 0; i < topk; ++i) weights[i] = ggml_fp16_to_fp32(row.half[i]);
    weights.back() = row.tail;
    if (!std::all_of(weights.begin(), weights.end(), [](double w) { return std::isfinite(w); })) {
        throw std::runtime_error("non-finite reference log weight");
    }
    return weights;
}

double logsumexp(const LogWeights& weights) {
    const double max = *std::max_element(weights.begin(), weights.end());
    double sum = 0.0;
    for (double w : weights) sum += std::exp(w - max);
    return max + std::log(sum);
}

double divergence(const Row& ref, const Row& candidate) {
    const auto p = read_log_weights(ref);
    const auto q = read_log_weights(candidate);
    const double lse_p = logsumexp(p), lse_q = logsumexp(q);
    double kl = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double log_p = p[i] - lse_p, log_q = q[i] - lse_q;
        kl += std::exp(log_p) * (log_p - log_q);
    }
    if (!std::isfinite(kl) || kl < -1e-12) throw std::runtime_error("invalid grouped KLD");
    return std::max(kl, 0.0);
}

struct Measure {
    double kl;
    bool top1;
    int top5;
    double margin;
};

Measure compare(const Row& ref, const Rank& rank, const float* logits, std::vector<uint8_t>& selected) {
    const double margin = static_cast<double>(ggml_fp16_to_fp32(ref.half[0])) - ggml_fp16_to_fp32(ref.half[1]);
    if (!std::isfinite(margin) || margin < 0) throw std::runtime_error("invalid reference margin");
    Measure result{divergence(ref, distribution(logits, ref.ids, selected)), ref.ids[0] == rank[0], 0, margin};
    for (uint32_t j = 0; j < 5; ++j) {
        if (std::find(rank.begin(), rank.begin() + 5, ref.ids[j]) != rank.begin() + 5) ++result.top5;
    }
    return result;
}

void write_measure(std::ostream& out, const std::string& set, size_t seq, size_t pos, const Measure& result) {
    out << "{\"set\":" << json(set).dump() << ",\"sequence\":" << seq << ",\"pos\":" << pos
        << ",\"kld\":" << result.kl << ",\"top1\":" << result.top1 << ",\"top5\":" << result.top5 / 5.0
        << ",\"margin\":" << result.margin << "}\n";
}

struct ScoreScratch {
    std::vector<uint32_t> index = std::vector<uint32_t>(vocab);
    std::vector<uint8_t> selected = std::vector<uint8_t>(vocab);
};

void score_batch(const float* logits, int count, std::vector<ScoreScratch>& scratch,
                 Row* rows, Measure* measures) {
    const auto threads = std::min<int>(count, static_cast<int>(scratch.size()));
    const auto score = [&](int thread) {
        auto& [index, selected] = scratch[thread];
        for (int i = count * thread / threads; i < count * (thread + 1) / threads; ++i) {
            const float* row = logits + static_cast<size_t>(i) * vocab;
            const auto rank = ranking(row, index);
            if (measures) measures[i] = compare(rows[i], rank, row, selected);
            else rows[i] = distribution(row, rank, selected);
        }
    };
    if (threads <= 1) { if (count) score(0); return; }
    std::vector<std::future<void>> workers;
    workers.reserve(threads);
    for (int thread = 0; thread < threads; ++thread) {
        workers.push_back(std::async(std::launch::async, score, thread));
    }
    for (auto& worker : workers) worker.get();
}

void check_grouped_kld() {
    std::vector<float> logits(vocab, 0.0f);
    logits[0] = 32.0f;
    std::vector<uint8_t> selected(vocab);
    std::vector<uint32_t> index(vocab);
    const auto support = ranking(logits.data(), index);
    const auto base = distribution(logits.data(), support, selected);
    for (float& logit : logits) logit += 1.0f / 64;
    const auto shifted = distribution(logits.data(), support, selected);
    if (divergence(base, base) != 0 || divergence(base, shifted) != 0) throw std::runtime_error("grouped KL shifted self-test failed");

    logits[1000] = logits[0];
    const auto extra_tail = distribution(logits.data(), support, selected);
    const double rest = std::exp(-32.0);
    const double sum_p = 1 + (vocab - 1) * rest, sum_q = 2 + (vocab - 2) * rest;
    const double p_tail = (vocab - topk) * rest / sum_p;
    const double q_tail = (1 + (vocab - topk - 1) * rest) / sum_q;
    const double want = (1 - p_tail) * std::log(sum_q / sum_p) + p_tail * std::log(p_tail / q_tail);
    const double observed = divergence(base, extra_tail);
    if (std::abs(observed - want) > 1e-6) throw std::runtime_error("grouped KL tail self-test failed");

    std::vector<float> two(2 * vocab);
    two[0] = 32.0f;
    std::copy(logits.begin(), logits.end(), two.begin() + vocab);
    std::array<Row, 2> serial{base, base}, parallel{base, base};
    std::array<Measure, 2> one{}, many{};
    std::vector<ScoreScratch> sole_scratch(1), parallel_scratch(2);
    score_batch(two.data(), 2, sole_scratch, serial.data(), one.data());
    score_batch(two.data(), 2, parallel_scratch, parallel.data(), many.data());
    for (size_t i = 0; i < one.size(); ++i) {
        if (one[i].kl != many[i].kl || one[i].top1 != many[i].top1 || one[i].top5 != many[i].top5) {
            throw std::runtime_error("parallel scorer changed grouped KL or rankings");
        }
    }
    std::cout << "QKL2 self=0, shift=0, tail=" << observed << ", FP64=" << want << ", serial=parallel\n";
}

void generate(llama_context* ctx, const llama_vocab* vocabulary, const json& panel, const fs::path& out) {
    if (fs::exists(out)) throw std::runtime_error("generation output already exists");
    std::ofstream report;
    report.exceptions(std::ios::badbit | std::ios::failbit);
    report.open(out, std::ios::binary);
    const auto batch = llama_batch_init(batch_size, 0, 1);
    struct FreeBatch { llama_batch b; ~FreeBatch() { llama_batch_free(b); } } free_batch{batch};
    auto decode = [&](std::span<const llama_token> ids, size_t position, bool last_logits) {
        auto input = batch;
        input.n_tokens = static_cast<int>(ids.size());
        for (int i = 0; i < input.n_tokens; ++i) {
            input.token[i] = ids[i];
            input.pos[i] = static_cast<llama_pos>(position + i);
            input.n_seq_id[i] = 1;
            input.seq_id[i][0] = 0;
            input.logits[i] = last_logits && i + 1 == input.n_tokens;
        }
        if (llama_decode(ctx, input) != 0) throw std::runtime_error("reference generation decode failed");
    };
    for (const auto& step : panel.at("steps")) {
        const auto ids = step.at("input_ids").get<std::vector<llama_token>>();
        const size_t limit = step.at("max_tokens").get<size_t>();
        if (ids.empty() || limit == 0 || limit > 256 || ids.size() + limit > context ||
            std::any_of(ids.begin(), ids.end(), [](auto id) { return id < 0 || id >= vocab; })) {
            throw std::runtime_error("invalid reference generation sequence");
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t first = 0; first < ids.size(); first += batch_size) {
            const auto count = std::min<size_t>(batch_size, ids.size() - first);
            decode({ids.data() + first, count}, first, first + count == ids.size());
        }
        std::vector<llama_token> generated;
        for (size_t i = 0; i < limit; ++i) {
            const auto* logits = llama_get_logits_ith(ctx, -1);
            if (!logits || !std::all_of(logits, logits + vocab, [](float x) { return std::isfinite(x); })) {
                throw std::runtime_error("missing or non-finite generation logits");
            }
            const auto token = static_cast<llama_token>(std::max_element(logits, logits + vocab) - logits);
            generated.push_back(token);
            if (llama_vocab_is_eog(vocabulary, token) || i + 1 == limit) break;
            decode({&token, 1}, ids.size() + i, true);
        }
        report << json{{"id", step.at("id")}, {"panel_sha256", panel.at("panel_sha256")},
                       {"prompt_sha256", step.at("ids_sha256")}, {"generated_ids", generated}}.dump() << '\n';
        report.flush();
    }
}

void run(const Options& cfg) {
    std::ifstream corpus_file(cfg.corpus);
    if (!corpus_file) throw std::runtime_error("could not open corpus");
    const auto corpus = json::parse(corpus_file);

    ggml_backend_load_all();
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.cuda ? 99 : 0;
    mparams.load_mtp = false;
    ggml_backend_dev_t cpu_only[] = {nullptr};
    if (!cfg.cuda) {
        mparams.devices = cpu_only;
        mparams.no_host = true;
    }
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (cfg.cuda) {
        patterns.reserve(cfg.cpu_moe);
        for (int l = 0; l < cfg.cpu_moe; ++l) {
            patterns.push_back("blk\\." + std::to_string(l) + "\\.ffn_(gate|up|down|gate_up)_exps\\.weight");
            overrides.push_back({patterns.back().c_str(), ggml_backend_cpu_buffer_type()});
        }
        overrides.push_back({nullptr, nullptr});
        mparams.tensor_buft_overrides = overrides.data();
    }
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(cfg.model.c_str(), mparams), llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != vocab) throw std::runtime_error("unexpected model or vocabulary");

    auto params = llama_context_default_params();
    params.n_ctx = params.n_batch = context;
    params.n_ubatch = cfg.ubatch;
    params.n_threads = params.n_threads_batch = cfg.threads;
    params.n_seq_max = 1;
    params.offload_kqv = cfg.cuda;
    params.op_offload = cfg.cuda;
    params.type_k = params.type_v = GGML_TYPE_Q8_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) throw std::runtime_error("could not initialize reference context");
    if (cfg.generate) {
        generate(ctx.get(), llama_model_get_vocab(model.get()), corpus, cfg.out);
        return;
    }
    const auto score_from = corpus.at("score_from").get<size_t>();

    std::ofstream report;
    if (cfg.record) {
        if (!fs::create_directory(cfg.out)) throw std::runtime_error("record requires a new output directory");
    } else {
        if (fs::exists(cfg.out)) throw std::runtime_error("comparison output already exists");
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report.open(cfg.out, std::ios::binary);
        report << std::setprecision(std::numeric_limits<double>::max_digits10);
    }

    std::vector<ScoreScratch> scratch(cfg.score_threads);
    std::vector<Row> batch_rows(batch_size);
    std::vector<Measure> measures(batch_size);
    const auto batch = llama_batch_init(batch_size, 0, 1);
    struct FreeBatch { llama_batch b; ~FreeBatch() { llama_batch_free(b); } } free_batch{batch};
    for (const auto& [set, sequences] : corpus.at("sets").items()) {
        if (set.empty() || set.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos) {
            throw std::runtime_error("invalid corpus set name");
        }
        if (!sequences.is_array() || sequences.empty()) throw std::runtime_error("expected nonempty sequence array");
        if (cfg.record) fs::create_directory(cfg.out / set);
        for (size_t seq = 0; seq < sequences.size(); ++seq) {
            const auto ids = sequences.at(seq).get<std::vector<llama_token>>();
            if (ids.size() <= score_from || ids.size() > context || std::any_of(ids.begin(), ids.end(), [](auto id) { return id < 0 || id >= vocab; })) {
                throw std::runtime_error("invalid corpus token sequence");
            }
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            const std::string filename = std::to_string(seq) + ".bin";
            const auto n_pos = static_cast<uint32_t>(ids.size() - score_from);
            std::ofstream destination;
            std::ifstream reference;
            if (cfg.record) {
                destination.exceptions(std::ios::badbit | std::ios::failbit);
                destination.open(cfg.out / set / filename, std::ios::binary);
                write(destination, std::array<uint32_t, 3>{magic, n_pos, topk});
            } else {
                reference.exceptions(std::ios::badbit | std::ios::failbit);
                const auto path = cfg.reference / set / filename;
                constexpr uint32_t row_bytes = sizeof(float) + topk * (sizeof(uint32_t) + sizeof(ggml_fp16_t));
                if (fs::file_size(path) != 3 * sizeof(uint32_t) + n_pos * row_bytes) {
                    throw std::runtime_error("reference file length mismatch: " + path.string());
                }
                reference.open(path, std::ios::binary);
                std::array<uint32_t, 3> header{};
                read(reference, header);
                if (header != std::array<uint32_t, 3>{magic, n_pos, topk}) throw std::runtime_error("reference shape or format mismatch");
            }

            for (size_t first = 0; first < ids.size(); first += batch_size) {
                auto input = batch;
                input.n_tokens = static_cast<int>(std::min<size_t>(batch_size, ids.size() - first));
                for (int i = 0; i < input.n_tokens; ++i) {
                    input.token[i] = ids[first + i];
                    input.pos[i] = static_cast<llama_pos>(first + i);
                    input.n_seq_id[i] = 1;
                    input.seq_id[i][0] = 0;
                    input.logits[i] = 1;
                }
                if (llama_decode(ctx.get(), input) != 0) throw std::runtime_error("reference decode failed");
                const int skip = score_from > first ? static_cast<int>(std::min<size_t>(score_from - first, input.n_tokens)) : 0;
                const int scored = input.n_tokens - skip;
                const float* logits = llama_get_logits(ctx.get());
                if (!logits) throw std::runtime_error("missing requested logits");
                if (!cfg.record) {
                    for (int i = 0; i < scored; ++i) {
                        read(reference, batch_rows[i].tail);
                        read(reference, batch_rows[i].ids);
                        read(reference, batch_rows[i].half);
                    }
                }
                score_batch(logits + static_cast<size_t>(skip) * vocab, scored, scratch,
                            batch_rows.data(), cfg.record ? nullptr : measures.data());
                for (int i = 0; i < scored; ++i) {
                    if (cfg.record) {
                        const auto& row = batch_rows[i];
                        write(destination, row.tail);
                        write(destination, row.ids);
                        write(destination, row.half);
                    } else {
                        write_measure(report, set, seq, first + skip + i, measures[i]);
                    }
                }
            }
            if (cfg.record) destination.close();
            std::cerr << set << '/' << seq << ": " << n_pos << " scored positions\n";
        }
    }
    if (!cfg.record) report.close();
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            check_grouped_kld();
            return 0;
        }
        run(options(argc, argv));
        llama_backend_free();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qw_ref_capture: " << error.what() << '\n';
        return 1;
    }
}
