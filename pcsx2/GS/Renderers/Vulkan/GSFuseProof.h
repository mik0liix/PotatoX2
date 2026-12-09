// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

#include <vector>

/// Which inputs a fused step's result can depend on, read off the step's optimised SPIR-V ("probe" shader:
/// flat inputs probe_src at location 0, probe_rt at 1, probe_fc at 2; outputs probe_out at 0). Input groups:
/// bits 0-3 src r,g,b,a; 4-7 rt r,g,b,a; 8 the fragment coordinate.
///
/// The analysis only ever over-approximates: every value carries the set of inputs it may depend on, per bit
/// for integers (and for floats that hold an integer converted exactly), and an operation it does not model
/// gives its result every input any operand had. Branches add their condition to everything after them. So an
/// input missing from an output's set provably cannot change that output.
struct GSFuseDeps
{
	bool ok = false;
	u16 out[4] = {}; ///< per probe_out component
};

GSFuseDeps GSFuseAnalyzeProbe(const std::vector<u32>& spv);
