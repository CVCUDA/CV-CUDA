/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef CVCUDA_BENCH_CLOCK_PROBE_HPP
#define CVCUDA_BENCH_CLOCK_PROBE_HPP

#include <cmath>
#include <stdexcept>

namespace benchutils {

/** Gate a timed state and return its verified target in MHz, or zero when no target was supplied. */
int verifyExpectedSmClock();

/** Preserve the configured throttle fraction against a verified fixed clock instead of the device default. */
inline float blockedColdThrottleThreshold(float fraction, int verifiedExpectedMHz, double advertisedClockHz)
{
    if (!std::isfinite(fraction) || fraction < 0 || fraction > 1 || verifiedExpectedMHz <= 0
        || !std::isfinite(advertisedClockHz) || advertisedClockHz <= 0)
    {
        throw std::invalid_argument("invalid verified clock, advertised clock, or throttle fraction");
    }
    const auto adjusted = static_cast<float>(fraction * (verifiedExpectedMHz * 1'000'000.0 / advertisedClockHz));
    if (!std::isfinite(adjusted))
    {
        throw std::invalid_argument("invalid adjusted throttle fraction");
    }
    return adjusted;
}

} // namespace benchutils

#endif // CVCUDA_BENCH_CLOCK_PROBE_HPP
