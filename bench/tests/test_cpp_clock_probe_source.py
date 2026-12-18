# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cross-language constants for the SM clock probes."""

import re
import subprocess
from pathlib import Path


BENCH_DIR = Path(__file__).resolve().parent.parent
CPP_DIR = BENCH_DIR / "cpp"


def _integer(source, name):
    match = re.search(rf"\b{name}\s*=\s*([\d'_]+)", source)
    assert match is not None, f"missing integer constant {name}"
    return int(match.group(1).replace("'", "").replace("_", ""))


def _string(source, name):
    match = re.search(rf'\b{name}\s*=\s*"([^"]+)"', source)
    assert match is not None, f"missing string constant {name}"
    return match.group(1)


def test_clock_probe_constants_match_python():
    source = (CPP_DIR / "BenchClockProbe.cu").read_text()
    python_source = (BENCH_DIR / "python" / "python_bench_utils.py").read_text()
    runner_source = (BENCH_DIR / "run_bench.py").read_text()

    for producer in (source, python_source):
        assert "CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ" in producer
    assert 'env["CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ"]' in runner_source

    python_tolerance = _integer(python_source, "_SM_CLOCK_MEASUREMENT_TOLERANCE_MHZ")
    assert _integer(source, "kToleranceMHz") == python_tolerance

    python_settle = re.search(
        r"start_ns\s*-\s*settle_start_ns\s*<\s*(\d+)ULL", python_source
    )
    python_sample = re.search(r"end_ns\s*-\s*start_ns\s*<\s*(\d+)ULL", python_source)
    assert python_settle is not None
    assert python_sample is not None
    assert _integer(source, "kSettleNs") == int(python_settle.group(1))
    assert _integer(source, "kSampleNs") == int(python_sample.group(1))
    assert _integer(source, "kThreads") == _integer(python_source, "_SM_CLOCK_THREADS")
    assert _integer(source, "kBlocksPerSm") == _integer(
        python_source, "_SM_CLOCK_BLOCKS_PER_SM"
    )

    for cpp_name, python_name in (
        ("kVerifiedPrefix", "_SM_CLOCK_VERIFIED_PREFIX"),
        ("kMismatchPrefix", "_SM_CLOCK_MISMATCH_PREFIX"),
        ("kVerificationErrorPrefix", "_SM_CLOCK_VERIFICATION_ERROR_PREFIX"),
        ("kDeviceErrorPrefix", "_SM_CLOCK_DEVICE_ERROR_PREFIX"),
    ):
        expected = _string(runner_source, python_name)
        assert _string(python_source, python_name) == expected
        assert _string(source, cpp_name) == expected


def test_cpp_verified_target_throttle_conversion(tmp_path):
    source = tmp_path / "blocked_clock.cpp"
    source.write_text(
        r"""#include "BenchClockProbe.hpp"
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
int main()
{
    for (float fraction : {0.f, .25f, .75f, 1.f})
    {
        float adjusted = benchutils::blockedColdThrottleThreshold(fraction, 1005, 2070000000.);
        assert(std::abs(adjusted * 2070000000. - fraction * 1005000000.) < 64.);
    }
    auto rejects = [](float fraction, int expected, double advertised) {
        try { benchutils::blockedColdThrottleThreshold(fraction, expected, advertised); }
        catch (const std::invalid_argument &) { return true; }
        return false;
    };
    for (double advertised : {0., -1., std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()})
        assert(rejects(.75f, 1005, advertised));
    for (float fraction : {-.01f, 1.01f, std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN()})
        assert(rejects(fraction, 1005, 2070000000.));
    assert(rejects(.75f, 0, 2070000000.));
    assert(rejects(.75f, -1005, 2070000000.));
}
"""
    )
    executable = tmp_path / "blocked_clock"
    subprocess.run(
        ["g++", "-std=c++17", f"-I{CPP_DIR}", str(source), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


def test_cpp_blocked_clock_lifecycle_preserves_sync_and_unbound_states(tmp_path):
    source_text = (CPP_DIR / "CppBenchUtils.hpp").read_text()
    helper = source_text.split("template<typename Func, typename ExecTags", 1)[1]
    helper = (
        "template<typename Func, typename ExecTags"
        + helper.split("\n\n} // namespace benchutils", 1)[0]
    )
    source = tmp_path / "blocked_lifecycle.cpp"
    source.write_text(
        r"""#include "BenchClockProbe.hpp"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
namespace nvbench {
template<unsigned Flags> struct Tag {
    static constexpr unsigned flags = Flags;
    constexpr operator bool() const { return Flags != 0; }
};
template<unsigned S, unsigned T> constexpr auto operator&(Tag<S>, Tag<T>) { return Tag<S & T>{}; }
// NVBench's public sync tag includes no_batch; any-bit intersection misclassifies no_batch as sync.
namespace exec_tag { constexpr Tag<0x12> sync; constexpr Tag<0x10> no_batch; }
struct launch { int get_stream() { return 0; } };
struct Device {
    double clock = 2070000000.;
    double get_sm_default_clock_rate() const { return clock; }
};
struct state {
    float fraction = .75f;
    int reads = 0, writes = 0, executions = 0;
    std::optional<Device> device{Device{}};
    const std::optional<Device> &get_device() { ++reads; return device; }
    float get_throttle_threshold() { ++reads; return fraction; }
    void set_throttle_threshold(float value) { ++writes; fraction = value; }
    template<typename Tags, typename Func> void exec(Tags, Func fn) {
        ++executions; launch run; fn(run);
    }
};
}
namespace benchutils {
int target = 0;
bool fail_probe = false;
std::string sequence;
int verifyExpectedSmClock() {
    sequence += "verify ";
    if (fail_probe) throw std::runtime_error("probe failed");
    return target;
}
template<typename Func> void warmup(int, Func) { sequence += "warmup "; }
"""
        + helper
        + r"""
}
int main(int argc, char **) {
    if (argc > 1) {
        benchutils::target = 1005;
        nvbench::state invalid;
        if (argc > 2) invalid.device.reset();
        else invalid.device->clock = 0;
        benchutils::warmup_and_exec(invalid, 200, [](int) { std::cout << "executed" << std::endl; },
                                  nvbench::exec_tag::no_batch);
        return 99;
    }
    auto call = [](int) { benchutils::sequence += "execute "; };
    for (int target : {0, 1005}) {
        benchutils::target = target;
        nvbench::state sync, blocked;
        benchutils::sequence.clear();
        benchutils::warmup_and_exec(sync, 200, call);
        assert(sync.reads == 0 && sync.writes == 0 && sync.executions == 1);
        assert(sync.fraction == .75f);
        assert(benchutils::sequence == "warmup verify execute ");
        benchutils::sequence.clear();
        benchutils::warmup_and_exec(blocked, 200, call, nvbench::exec_tag::no_batch);
        assert(blocked.executions == 1 && blocked.writes == (target ? 1 : 0));
        assert((blocked.reads != 0) == (target != 0));
        assert(benchutils::sequence == "warmup verify execute ");
        if (target) assert(std::abs(blocked.fraction * 2070000000. - .75 * 1005000000.) < 64.);
        else assert(blocked.fraction == .75f);
    }
    benchutils::fail_probe = true;
    nvbench::state state;
    try { benchutils::warmup_and_exec(state, 200, call, nvbench::exec_tag::no_batch); }
    catch (const std::runtime_error &) {
        assert(state.reads == 0 && state.writes == 0 && state.executions == 0);
        return 0;
    }
    return 1;
}
"""
    )
    executable = tmp_path / "blocked_lifecycle"
    subprocess.run(
        ["g++", "-std=c++17", f"-I{CPP_DIR}", str(source), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)
    for arguments in (["invalid-clock"], ["missing-device", "required"]):
        result = subprocess.run(
            [str(executable), *arguments], capture_output=True, text=True
        )
        assert result.returncode == 1
        assert "SM clock verification error:" in result.stderr
        assert "executed" not in result.stdout
