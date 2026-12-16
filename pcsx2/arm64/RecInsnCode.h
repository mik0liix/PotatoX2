// SPDX-FileCopyrightText: 2026 ARMSX2 contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

// The EE recompiler's own instruction word, one per compiling thread.
//
// The interpreter executes out of cpuRegs.code. The recompiler used to decode out of the same word,
// which pinned every compile to the EE thread. Builders on other cores (the garland) would
// overwrite the word under an interpreter handler the EE thread is running. With this header the
// R5900.h field macros (_Rt_, _Imm_, ...) of a recompiler TU read g_recCode instead.
//
// Include it in every TU that decodes guest instructions at compile time. Its macro definition
// applies at expansion, so where it sits among the includes does not matter. The runtime still
// sees cpuRegs.code: the emitted FLUSH_CODE store writes the compile-time value there before any
// interpreter call.

#include "R5900.h"

extern thread_local u32 g_recCode;

#undef R5900_INSN_CODE
#define R5900_INSN_CODE g_recCode
