// SPDX-FileCopyrightText: 2026 ARMSX2 contributors
// SPDX-License-Identifier: GPL-3.0+

// The Android glue the core calls into (Java bridges, the pad's rumble, the UI's sounds), as no-ops
// for the recompiler tests built as a bare arm64 executable (ARMSX2_BUILD_RECTESTS) and run under
// qemu-aarch64 on the PC. The same set pcsx2-eerunner stubs in its Main.cpp.

#include <string>
#include <vector>

namespace Common
{
	bool PlaySoundAsync(const char* path) { return false; }
}
namespace FileSystem
{
	int OpenFDFileContent(const char* filename) { return -1; }
	std::vector<std::string> FindContentChdSiblings(const char* filename) { return {}; }
	bool CreateDirectoryViaJava(const char* path) { return false; }
	bool CreateFileViaJava(const char* path) { return false; }
}
namespace Native
{
	void onPadRumble(int pad, int largeMotor, int smallMotor) {}
}
