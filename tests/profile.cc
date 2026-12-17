#include "../src/base/profile.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <random>
#include <scaluq/all.hpp>
#include <type_traits>

namespace scaluq {
namespace {
#ifdef SCALUQ_FLOAT64
constexpr auto prec = Precision::F64;
#elif defined(SCALUQ_FLOAT32)
constexpr auto prec = Precision::F32;
#elif defined(SCALUQ_FLOAT16)
constexpr auto prec = Precision::F16;
#else
constexpr auto prec = Precision::BF16;
#endif

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value)
        setenv(key, value, 1);
    else
        unsetenv(key);
#endif
}

TEST(Profile, Lifecycle) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("scaluq-" + std::to_string(std::random_device{}()) + ".json");
    constexpr auto threshold = "SCALUQ_HOST_PARALLEL_THRESHOLD";
    set_env(threshold, "-1");
    EXPECT_THROW(initialize(), std::invalid_argument);
    EXPECT_FALSE(is_initialized());
    set_env(threshold, nullptr);
    EXPECT_THROW(initialize(path), std::runtime_error);
    std::ofstream(path) << "{";
    EXPECT_THROW(initialize(path), std::invalid_argument);
    EXPECT_FALSE(is_initialized());

    // Discover a malformed file once, then replace it explicitly in the same session.
    set_env("SCALUQ_PROFILE", path.string().c_str());
    testing::internal::CaptureStderr();
    initialize();
    initialize();
    auto output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("ignoring profile"), std::string::npos);
    EXPECT_EQ(output.find("ignoring profile"), output.rfind("ignoring profile"));
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 65536);

    const auto precision = internal::to_string(prec);
    Json profile{{"schema_version", 1},
                 {"environment", internal::profile_environment()},
                 {"host_parallel_threshold_bytes", 73}};
    for (const auto* kind : {"StateVector", "StateVectorBatched", "DensityMatrix"}) {
        profile["thresholds"][kind][precision] = {{{"min_bytes", 0}, {"space", "host_serial"}}};
    }
    std::ofstream(path) << profile;
    initialize(path);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 73);
    auto check = [](auto& state) {
        using State = std::remove_cvref_t<decltype(state)>;
        static_assert(State::prec == prec);
        EXPECT_EQ(state.n_qubits(), 2);
        return State::space;
    };
    EXPECT_EQ(with_auto_state<prec>(2, check), ExecutionSpace::HostSerial);
    const auto batch_space = with_auto_state_batched<prec>(3, 2, [&](auto& state) {
        EXPECT_EQ(state.batch_size(), 3);
        return check(state);
    });
    EXPECT_EQ(batch_space, ExecutionSpace::HostSerial);
    EXPECT_EQ(with_auto_density_matrix<prec>(2, check), ExecutionSpace::HostSerial);
    set_env(threshold, "0");
    initialize(path);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 0);
    set_env(threshold, nullptr);
    for (const auto* key : {"default_backend", "scaluq_version", "omp_threads"}) {
        auto incompatible = profile;
        incompatible["environment"][key] = 0;
        std::ofstream(path) << incompatible;
        EXPECT_THROW(initialize(path), std::invalid_argument);
    }
    profile["schema_version"] = 2;
    std::ofstream(path) << profile;
    EXPECT_THROW(initialize(path), std::invalid_argument);
    EXPECT_EQ(with_auto_state<prec>(2, check), ExecutionSpace::HostSerial);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 0);
    std::filesystem::remove(path);
    finalize();
    EXPECT_TRUE(is_finalized());
    EXPECT_THROW(initialize(), std::runtime_error);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 65536);
    EXPECT_EQ(internal::recommend_execution_space("StateVector", precision, 2),
              ExecutionSpace::Default);
}
}  // namespace
}  // namespace scaluq
