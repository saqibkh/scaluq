#include "profile.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <scaluq/profile.hpp>
#include <string_view>
#include <vector>

namespace scaluq {
namespace {
using Steps = std::vector<std::pair<std::uint64_t, ExecutionSpace>>;
using Rules = std::map<std::pair<std::string, std::string>, Steps>;
std::optional<Rules> active_rules;

std::optional<std::uint64_t> threshold_override() {
    if (const char* value = std::getenv("SCALUQ_HOST_PARALLEL_THRESHOLD")) {
        const auto end = value + std::string_view(value).size();
        std::uint64_t bytes;
        const auto [ptr, ec] = std::from_chars(value, end, bytes);
        if (ec != std::errc{} || ptr != end) {
            throw std::invalid_argument("SCALUQ_HOST_PARALLEL_THRESHOLD expects unsigned bytes");
        }
        return bytes;
    }
    return std::nullopt;
}

std::uint64_t unsigned_bytes(const Json& value) {
    if (!value.is_number_unsigned()) throw std::invalid_argument("Expected unsigned byte count");
    return value.get<std::uint64_t>();
}

// log2(bytes per complex amplitude), shared by validation and size calculation.
unsigned complex_byte_shift(const std::string& precision) {
    if (precision == "f64") return 4;
    if (precision == "f32") return 3;
    if (precision == "f16" || precision == "bf16") return 2;
    throw std::invalid_argument("Unknown precision " + precision);
}

Rules parse_rules(const Json& thresholds) {
    if (!thresholds.is_object()) throw std::invalid_argument("Expected thresholds by state kind");
    Rules rules;
    for (const auto& [kind, precisions] : thresholds.items()) {
        if ((kind != "StateVector" && kind != "StateVectorBatched" && kind != "DensityMatrix") ||
            !precisions.is_object()) {
            throw std::invalid_argument("Invalid thresholds for " + kind);
        }
        for (const auto& [precision, steps] : precisions.items()) {
            if (!steps.is_array() || steps.empty())
                throw std::invalid_argument("Expected placement steps");
            complex_byte_shift(precision);
            auto& parsed = rules[{kind, precision}];
            // Compare names before mapping Host and Default to the same CPU space.
            constexpr std::array names{"host_serial", "host", "default"};
            constexpr std::array spaces{
                ExecutionSpace::HostSerial, ExecutionSpace::Host, ExecutionSpace::Default};
            auto next = names.begin();
            for (const auto& step : steps) {
                const auto size = unsigned_bytes(step.at("min_bytes"));
                const auto name = step.at("space").get<std::string>();
                const auto it = std::find(next, names.end(), name);
                if (step.size() != 2 || it == names.end() ||
                    (parsed.empty() ? size != 0 : size <= parsed.back().first)) {
                    throw std::invalid_argument(
                        "Expected increasing bytes and spaces starting at zero");
                }
                parsed.emplace_back(size, spaces[it - names.begin()]);
                next = it + 1;
            }
        }
    }
    return rules;
}

void ensure_initialized() {
    if (is_finalized()) throw std::runtime_error("Kokkos has already been finalized");
    if (!is_initialized()) Kokkos::initialize();
}

void activate(const std::filesystem::path& path, std::optional<std::uint64_t> override_bytes) try {
    std::ifstream file(path, std::ios::binary);
    if (!file || std::filesystem::is_directory(path)) {
        throw std::runtime_error("Cannot read profile " + path.string());
    }
    const auto data = Json::parse(file);
    if (!data.at("schema_version").is_number_unsigned() || data.at("schema_version") != 1) {
        throw std::invalid_argument("Unsupported profile schema_version");
    }
    const auto& env = data.at("environment");
    if (env.at("default_backend") != internal::default_backend()) {
        throw std::invalid_argument("Profile default_backend mismatch");
    }
    if (env.at("scaluq_version") != SCALUQ_VERSION) {
        throw std::invalid_argument("Profile scaluq_version mismatch");
    }
    const auto& threads = env.at("omp_threads");
    if (!threads.is_number_unsigned()) throw std::invalid_argument("Invalid profile omp_threads");
    auto rules = parse_rules(data.at("thresholds"));
    const auto bytes = data.contains("host_parallel_threshold_bytes")
                           ? unsigned_bytes(data.at("host_parallel_threshold_bytes"))
                           : internal::default_host_parallel_threshold;
    // The effective host concurrency is only available once Kokkos is running.
    ensure_initialized();
    const std::uint64_t concurrency = Kokkos::DefaultHostExecutionSpace().concurrency();
    if (threads.get<std::uint64_t>() != concurrency) {
        throw std::invalid_argument("Profile omp_threads mismatch");
    }
    active_rules = std::move(rules);
    set_host_parallel_threshold_bytes(override_bytes.value_or(bytes));
} catch (const Json::exception& e) {
    throw std::invalid_argument(e.what());
}
}  // namespace

void initialize(const std::filesystem::path& profile_path) {
    activate(profile_path, threshold_override());
}

void initialize() {
    const auto bytes = threshold_override();
    if (active_rules) return;
    ensure_initialized();
    const char* configured = std::getenv("SCALUQ_PROFILE");
    const auto path =
        configured ? std::filesystem::path(configured) : internal::profile_cache_path();
    try {
        if (configured || (!path.empty() && std::filesystem::exists(path))) {
            activate(path, bytes);
            return;
        }
    } catch (const std::exception& e) {
        std::cerr << "Scaluq: ignoring profile " << path << " (" << e.what()
                  << "). Using defaults.\n";
    }
    active_rules.emplace();
    set_host_parallel_threshold_bytes(bytes.value_or(internal::default_host_parallel_threshold));
}

namespace internal {
void finish_profile() { active_rules.reset(); }

std::string default_backend() {
#if defined(SCALUQ_USE_CUDA)
    return "cuda";
#elif defined(SCALUQ_USE_HIP)
    return "hip";
#elif defined(SCALUQ_USE_SYCL)
    return "sycl";
#else
    return "host";
#endif
}

Json profile_environment() {
    Json env{{"default_backend", default_backend()},
             {"omp_threads", Kokkos::DefaultHostExecutionSpace().concurrency()},
             {"scaluq_version", SCALUQ_VERSION}};
    for (const char* key : {"OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_DYNAMIC"}) {
        if (const char* value = std::getenv(key))
            env[key] = value;
        else
            env[key] = nullptr;
    }
#ifdef __linux__
    std::ifstream cpu("/proc/cpuinfo");
    for (std::string line; std::getline(cpu, line);) {
        if (line.starts_with("model name") && line.find(':') != std::string::npos) {
            const auto start = line.find_first_not_of(" \t", line.find(':') + 1);
            if (start != std::string::npos) env["cpu"] = line.substr(start);
            break;
        }
    }
#endif
    return env;
}

std::filesystem::path profile_cache_path() {
    using std::filesystem::path;
#ifdef _WIN32
    if (const auto* dir = std::getenv("LOCALAPPDATA"); dir && *dir)
        return path(dir) / "scaluq" / "profile.json";
#else
    if (const auto* dir = std::getenv("XDG_CACHE_HOME"); dir && path(dir).is_absolute())
        return path(dir) / "scaluq" / "profile.json";
    if (const auto* home = std::getenv("HOME"); home && *home)
        return path(home) / ".cache" / "scaluq" / "profile.json";
#endif
    return {};
}

std::uint64_t state_bytes(const std::string& kind,
                          const std::string& precision,
                          std::uint64_t n_qubits,
                          std::uint64_t batch_size) {
    if (n_qubits >= 64) throw std::invalid_argument("n_qubits must be in [0, 64)");
    const auto shift =
        (kind == "DensityMatrix" ? 2 * n_qubits : n_qubits) + complex_byte_shift(precision);
    if (shift >= 64 || batch_size > (std::numeric_limits<std::uint64_t>::max() >> shift)) {
        throw std::overflow_error("State byte count exceeds uint64");
    }
    return batch_size << shift;
}

ExecutionSpace recommend_execution_space(const std::string& kind,
                                         const std::string& precision,
                                         std::uint64_t n_qubits,
                                         std::uint64_t batch_size) {
    const auto bytes = state_bytes(kind, precision, n_qubits, batch_size);
    if (!active_rules) return ExecutionSpace::Default;
    const auto it = active_rules->find({kind, precision});
    if (it == active_rules->end()) return ExecutionSpace::Default;
    const auto& steps = it->second;
    for (auto step = steps.rbegin(); step != steps.rend(); ++step) {
        if (bytes >= step->first) return step->second;
    }
    return ExecutionSpace::Default;
}
}  // namespace internal
}  // namespace scaluq
