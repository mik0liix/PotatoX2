// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <utility>
#include <vector>

#include "common/Console.h"
#include "common/Timer.h"
#include "common/Threading.h"

#include "PerformanceMetrics.h"

#include "GS.h"
#include "GS/GSPerfMon.h"
#include "IopThread/IopPlacement.h"
#include "MTGS.h"
#include "MTVU.h"
#include "VMManager.h"

#if defined(__ANDROID__)
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <android/log.h>
#include "IopThread/IopThreadVm.h"
#include "Counters.h"
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#include "EECycleRateSampler.h"
// Bench telemetry: the EE thread's waits on the GS and VU1 threads, published by the CPU thread at
// every frame end (the tally is CPU-thread owned) and read by the GS thread in Update().
static std::atomic<u64> s_bench_ee_gs_wait_ticks{0};
static std::atomic<u64> s_bench_ee_vu_wait_ticks{0};
static std::atomic<u64> s_bench_tally_frames{0};
static std::atomic<int> s_bench_tally_ok{-1}; // -1 never asked, 0 GetTally refused, 1 got it
#endif

static const float UPDATE_INTERVAL = 0.5f;

static float s_fps = 0.0f;
static PerformanceMetrics::AverageFPS s_avg_vps;
static float s_internal_fps = 0.0f;
static float s_minimum_frame_time = 0.0f;
static float s_minimum_frame_time_accumulator = 0.0f;
static float s_average_frame_time = 0.0f;
static float s_average_frame_time_accumulator = 0.0f;
static float s_maximum_frame_time = 0.0f;
static float s_maximum_frame_time_accumulator = 0.0f;
static u32 s_frames_since_last_update = 0;
static u32 s_unskipped_frames_since_last_update = 0;
static Common::Timer s_last_update_time;
static Common::Timer s_last_frame_time;

// Session perf logging: a rolling emulog line every ~30s of presented
// frames, and a whole-session average at shutdown (LogSessionSummary).
// Gives every -logfile run a durable framerate record. Wall-clock based:
// paused time dilutes the session average but not the rolling lines.
static const float LOG_INTERVAL = 30.0f;
static Common::Timer s_session_timer;
static float s_log_accum_time = 0.0f;
static u32 s_log_accum_frames = 0;

// frame number, updated by the GS thread
static u64 s_frame_number = 0;

// internal fps heuristics
static PerformanceMetrics::InternalFPSMethod s_internal_fps_method = PerformanceMetrics::InternalFPSMethod::None;
static u32 s_gs_framebuffer_blits_since_last_update = 0;
static u32 s_gs_privileged_register_writes_since_last_update = 0;

static Threading::ThreadHandle s_cpu_thread_handle;
static u64 s_last_cpu_time = 0;

// The CPU thread's frame-work clock, in GetCPUTicks() units. It opens at the limiter's
// post-sleep return and closes at the next Throttle() entry, so it measures the frame's
// active work with the deliberate limiter sleep taken out. Zero means no period is open, which
// is how a frame the limiter did not pace is refused rather than reported.
//
// CPU-thread-owned. It uses the GetCPUTicks() domain rather than Common::Timer's: on AArch64
// that is one mrs of the architected counter instead of a vDSO call, and it is the clock the
// limiter's own target is expressed in.
static u64 s_frame_work_start = 0;
static u64 s_last_gs_time = 0;
static u64 s_last_gs_back_time = 0;
static u64 s_last_vu_time = 0;
static u64 s_last_iop_time = 0;
static u64 s_last_ticks = 0;

// The GS back thread registers itself from its own entry point and is cleared from the MTGS
// thread after the join, so unlike every other handle here this one is written by a thread
// other than the one sampling it. Handle and running total are therefore both owned by the
// mutex, which is taken twice a second at most.
static std::mutex s_gs_back_thread_mutex;
static Threading::ThreadHandle s_gs_back_thread_handle;

/// CPU time consumed by the back thread since the last call, in Threading tick units.
/// A thread that started or stopped inside the window contributes only the part of it that
/// the handle was installed for; the alternative is a u64 subtraction that wraps into a
/// nonsense percentage on the first window after a GSreopen.
static u64 SampleGSBackThreadCPUTime()
{
	std::unique_lock lock(s_gs_back_thread_mutex);
	const u64 now = s_gs_back_thread_handle ? s_gs_back_thread_handle.GetCPUTime() : s_last_gs_back_time;
	const u64 delta = (now > s_last_gs_back_time) ? (now - s_last_gs_back_time) : 0;
	s_last_gs_back_time = now;
	return delta;
}

// The IOP thread is started and stopped by the CPU thread and sampled by whichever thread presents a
// frame, so like the GS back thread its handle and running total are owned by a mutex, taken twice a
// second at most.
static std::mutex s_iop_thread_mutex;
static Threading::ThreadHandle s_iop_thread_handle;

/// CPU time consumed by the IOP thread since the last call, in Threading tick units. A thread that
/// started or stopped inside the window contributes only the part of it that the handle was installed
/// for, for the same reason as the GS back thread's.
static u64 SampleIOPThreadCPUTime()
{
	std::unique_lock lock(s_iop_thread_mutex);
	const u64 now = s_iop_thread_handle ? s_iop_thread_handle.GetCPUTime() : s_last_iop_time;
	const u64 delta = (now > s_last_iop_time) ? (now - s_last_iop_time) : 0;
	s_last_iop_time = now;
	return delta;
}

#if defined(__ANDROID__)
// ---- Android ADPF (PerformanceHintManager) ---------------------------------
// Tells the OS "these threads produce a frame every N ns, clock them to hit it."
// PS2 emulation is bursty and latency-sensitive, so Android's DVFS governor
// routinely under-clocks the CPU/GPU under it; ADPF is the purpose-built fix.
// Symbols are resolved at runtime from libandroid.so so the app still loads on
// pre-API-33 devices (there the session is never created — everything no-ops).
struct AdpfApi
{
	void* (*getManager)() = nullptr;
	void* (*createSession)(void*, const int32_t*, size_t, int64_t) = nullptr;
	int (*updateTarget)(void*, int64_t) = nullptr;
	int (*reportActual)(void*, int64_t) = nullptr;
	void (*closeSession)(void*) = nullptr;
	bool tried = false;

	bool Available()
	{
		if (!tried)
		{
			tried = true;
			if (void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL))
			{
				getManager = reinterpret_cast<decltype(getManager)>(dlsym(lib, "APerformanceHint_getManager"));
				createSession = reinterpret_cast<decltype(createSession)>(dlsym(lib, "APerformanceHint_createSession"));
				updateTarget = reinterpret_cast<decltype(updateTarget)>(dlsym(lib, "APerformanceHint_updateTargetWorkDuration"));
				reportActual = reinterpret_cast<decltype(reportActual)>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
				closeSession = reinterpret_cast<decltype(closeSession)>(dlsym(lib, "APerformanceHint_closeSession"));
			}
		}
		return getManager && createSession && updateTarget && reportActual && closeSession;
	}
};

static std::mutex s_adpf_mutex;
static AdpfApi s_adpf;
static std::vector<int32_t> s_adpf_tids;
static void* s_adpf_manager = nullptr;
static void* s_adpf_session = nullptr;
static bool s_adpf_enabled = false; // experimental, opt-in
static bool s_adpf_create_failed = false;
static bool s_adpf_report_warned = false;
static bool s_adpf_paused = false; // reporting suspended (unlimited/vsync/interrupted), edge-logged
static int64_t s_adpf_target_ns = 0;
static int64_t s_adpf_work_accum_ns = 0; // this frame's segments closed so far; -1 = frame incomplete, skip it

// Headroom-adaptive deadline. Reporting the whole frame period as the target tells the governor it
// may slow the cores until the EE's work fills the frame; on a MediaTek power HAL (POCO X8 Pro,
// MT6899, mtkpower ADPF) that is exactly what happened: cpu7 fell from 2.34 to 1.68 GHz, EE cost
// rose 10.0 -> 12.2 ms/frame and windows with a >20 ms frame went 12% -> 48%. Emulation load is
// bursty, so the governor must keep slack for the heavier frames. The target is therefore a
// fraction of the period, and that fraction adapts: a hitch (a frame over 125% of the period)
// takes 0.10 off at once, and every 4 s without one gives 0.03 back, so a device that copes is
// let down to lower clocks (less heat) and one that does not is held up.
static constexpr float kAdpfHeadroomInit = 0.70f;
static constexpr float kAdpfHeadroomMin = 0.45f;
static constexpr float kAdpfHeadroomMax = 0.90f;
static constexpr float kAdpfHeadroomHitchStep = 0.10f;
static constexpr float kAdpfHeadroomRelaxStep = 0.03f;
static constexpr u32 kAdpfHeadroomCalmWindows = 8; // update windows (0.5 s each) without a hitch
static std::atomic<float> s_adpf_headroom{kAdpfHeadroomInit};
static u32 s_adpf_calm_windows = 0;

// The frame period in ns: emulated refresh scaled by the limiter's target speed, so turbo /
// slow-motion move the deadline correctly. Returns 0 when there is no finite deadline (Unlimited,
// GetTargetSpeed()==0), so the caller pauses ADPF rather than feeding a bogus/inf target.
static int64_t AdpfFramePeriodNs()
{
	const double fps = VMManager::GetFrameRate() * static_cast<double>(VMManager::GetTargetSpeed());
	return (fps > 1.0) ? static_cast<int64_t>(1.0e9 / fps) : 0;
}

// The deadline handed to ADPF: the period scaled by the current headroom fraction.
static int64_t AdpfTargetNs()
{
	const int64_t period = AdpfFramePeriodNs();
	return static_cast<int64_t>(static_cast<double>(period) * s_adpf_headroom.load(std::memory_order_relaxed));
}

// Called once per metrics window (GS thread) with that window's worst frame time.
static void AdpfUpdateHeadroom(float max_frame_ms)
{
	std::lock_guard<std::mutex> lock(s_adpf_mutex);
	if (!s_adpf_enabled || !s_adpf_session)
		return;
	const int64_t period = AdpfFramePeriodNs();
	if (period <= 0)
		return;
	const float budget_ms = static_cast<float>(period) / 1.0e6f;
	float h = s_adpf_headroom.load(std::memory_order_relaxed);
	if (max_frame_ms > budget_ms * 1.25f)
	{
		h = std::max(kAdpfHeadroomMin, h - kAdpfHeadroomHitchStep);
		s_adpf_calm_windows = 0;
	}
	else if (++s_adpf_calm_windows >= kAdpfHeadroomCalmWindows)
	{
		h = std::min(kAdpfHeadroomMax, h + kAdpfHeadroomRelaxStep);
		s_adpf_calm_windows = 0;
	}
	s_adpf_headroom.store(h, std::memory_order_relaxed);
}

// Must hold s_adpf_mutex. Creates the session once a perf thread has registered and a finite
// deadline exists, and LOGS the real outcome — so "ACTIVE" means a session genuinely exists,
// not merely that the user flipped the toggle.
static void AdpfEnsureSession()
{
	if (s_adpf_session || s_adpf_create_failed || !s_adpf_enabled || s_adpf_tids.empty())
		return;
	if (!s_adpf.Available())
	{
		s_adpf_create_failed = true; // pre-API-33 / no libandroid; stop retrying
		Console.WriteLn("ADPF: PerformanceHintManager symbols unavailable (needs Android 13+) — clock hint inactive.");
		return;
	}
	if (!s_adpf_manager)
		s_adpf_manager = s_adpf.getManager();
	if (!s_adpf_manager)
	{
		s_adpf_create_failed = true;
		Console.WriteLn("ADPF: getManager() returned null — clock hint inactive.");
		return;
	}
	const int64_t target = AdpfTargetNs();
	if (target <= 0)
		return; // no finite deadline yet (Unlimited / VM not paced); retry once one exists
	s_adpf_session = s_adpf.createSession(s_adpf_manager, s_adpf_tids.data(), s_adpf_tids.size(), target);
	if (!s_adpf_session)
	{
		s_adpf_create_failed = true;
		Console.Warning("ADPF: createSession() over %zu threads failed — clock hint inactive.", s_adpf_tids.size());
		return;
	}
	s_adpf_target_ns = target;
	s_adpf_report_warned = false;
	s_adpf_paused = false;
	std::string tid_list;
	for (size_t i = 0; i < s_adpf_tids.size(); i++)
		tid_list += (i ? "," : "") + std::to_string(s_adpf_tids[i]);
	Console.WriteLn("ADPF: session ACTIVE over %zu threads [tids %s], deadline %.2f ms.", s_adpf_tids.size(),
		tid_list.c_str(), static_cast<double>(target) / 1.0e6);
}
#endif // __ANDROID__

static double s_cpu_thread_usage = 0.0f;
static double s_cpu_thread_time = 0.0f;
static float s_gs_thread_usage = 0.0f;
static float s_gs_thread_time = 0.0f;
static float s_gs_back_thread_usage = 0.0f;
static float s_gs_back_thread_time = 0.0f;
static float s_vu_thread_usage = 0.0f;
static float s_vu_thread_time = 0.0f;
static float s_iop_thread_usage = 0.0f;
static float s_iop_thread_time = 0.0f;

// Update() closes a window by writing a dozen statics. TryGetWindowSnapshot() reads them from another
// thread, so the writer brackets its stores with this counter (odd while writing, even otherwise) and
// the reader keeps a copy only if the counter was even and did not move.
static std::atomic<u32> s_window_seq{0};
static float s_window_seconds = 0.0f;
static std::atomic<bool> s_gpu_timer_supported{false};

static PerformanceMetrics::FrameTimeHistory s_frame_time_history;
static u32 s_frame_time_history_pos = 0;

struct GSSWThreadStats
{
	Threading::ThreadHandle handle;
	u64 last_cpu_time = 0;
	double usage = 0.0;
	double time = 0.0;
};
std::vector<GSSWThreadStats> s_gs_sw_threads;

static float s_average_gpu_time = 0.0f;
static float s_last_gpu_time = 0.0f;
static float s_accumulated_gpu_time = 0.0f;
static float s_gpu_usage = 0.0f;
static u32 s_presents_since_last_update = 0;
static double s_average_gpu_vs_invocations = 0.0;
static double s_average_gpu_ps_invocations = 0.0;
static u64 s_accumulated_gpu_vs_invocations = 0;
static u64 s_accumulated_gpu_ps_invocations = 0;

#if defined(__ANDROID__)
extern int g_android_affinity_mode;
extern int g_ee_taken; // Counters.cpp
extern std::atomic<u64> g_bench_gs_present_wait_ns;
extern std::atomic<int> g_bench_vk_present_thread;
extern std::atomic<int> g_bench_vk_images;
extern std::mutex g_vk_driver_text_mutex;
extern std::string g_vk_driver_text;
extern std::atomic<u64> g_strip_fuse_runs[2]; // GSStripFuse.cpp
#if defined(__aarch64__)
u64 vuAotDirtyEntries(); // arm64/vuaot/microVU_VuAot-arm64.inl
extern std::atomic<u32> g_vuSpecRuns, g_vuSpecMade, g_vuSpecMissed; // arm64/vuaot/microVU_Spec-arm64.inl
#endif
extern std::atomic<u64> g_pair_draws[3]; // GSPairDraw.cpp
extern std::atomic<u64> g_twin_draws[3]; // GSTwinTargets.cpp
extern std::atomic<u64> g_alpha_layers[2]; // GSAlphaLayer.cpp
extern std::atomic<u64> g_pair_run_draws[2]; // GSRendererHWPairRuns.cpp
extern std::atomic<int> g_bench_vk_pmode;
extern std::atomic<u64> g_bench_gsb_spin_ns;
extern std::atomic<u64> g_bench_present_thread_ns;
extern std::atomic<u64> g_bench_split_prims[7];
extern std::atomic<u64> g_bench_split_draws[7];
extern std::atomic<u64> g_bench_clear_memo[3];
extern std::atomic<u64> g_bench_tfx_set_cache[2]; // GSDeviceVK.cpp

// Perf log file for devices that cannot reach adb (a handheld played away from the PC): the bench line of every
// update window, plus each core's clock, gathered here for the app to append to a file in Documents
// (NativeApp.takePerfLog). A header describes the device, the game and the settings that bear on speed.
static std::mutex s_perffile_mutex;
static std::string s_perffile_pending;
static std::string s_perffile_serial; // header written for this game
static std::string s_perffile_last_cfg; // settings line last written
static u64 s_perffile_last_frame = 0;

static u32 PerfFileReadSysfsU32(const char* path)
{
	FILE* fp = std::fopen(path, "r");
	if (!fp)
		return 0;
	unsigned long v = 0;
	if (std::fscanf(fp, "%lu", &v) != 1)
		v = 0;
	std::fclose(fp);
	return static_cast<u32>(v);
}

static void PerfFileAppendWindow(const char* line)
{
	// No clock field: scaling_cur_freq is stale under the userspace governor some handheld ROMs run (it read the top
	// clock while thermal limits held the cores at a third of it). Clocks and temperatures come from the bench's
	// host-side sampler instead.
	const u32 cpus = std::min<u32>(static_cast<u32>(sysconf(_SC_NPROCESSORS_CONF)), 16);

	const std::string serial = VMManager::GetDiscSerial();
	std::lock_guard<std::mutex> lock(s_perffile_mutex);
	// A new game, or the same one booted again (the frame count starts over).
	const bool new_boot = s_frame_number < s_perffile_last_frame;
	s_perffile_last_frame = s_frame_number;
	if (serial != s_perffile_serial || new_boot)
	{
		s_perffile_serial = serial;
		s_perffile_last_cfg.clear();
		s_perffile_pending += "# game serial=" + serial + " title=" + VMManager::GetTitle(true) + "\n";
		{
			std::lock_guard<std::mutex> driver_lock(g_vk_driver_text_mutex);
			s_perffile_pending += "# gpu " + g_vk_driver_text + "\n";
		}
		for (u32 i = 0; i < cpus; i++)
		{
			char path[96], row[160];
			std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpu_capacity", i);
			const u32 cap = PerfFileReadSysfsU32(path);
			std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", i);
			std::snprintf(row, sizeof(row), "# cpu%u capacity=%u max_mhz=%u\n", i, cap, PerfFileReadSysfsU32(path) / 1000);
			s_perffile_pending += row;
		}
	}
	{
		char cfg[480];
		std::snprintf(cfg, sizeof(cfg),
			"# settings renderer=%d upscale=%.2f mtvu=%d iop_thread_setting=%d iop_thread_running=%d eecyclerate=%d "
			"eecycleskip=%d affinity_mode=%d adpf=%d blend=%d filter=%d trilinear=%d aniso=%d mipmap=%d aa1=%d dither=%d\n",
			static_cast<int>(EmuConfig.GS.Renderer), EmuConfig.GS.UpscaleMultiplier, EmuConfig.Speedhacks.vuThread ? 1 : 0,
			EmuConfig.Speedhacks.iopThread ? 1 : 0, PerformanceMetrics::HasIOPThread() ? 1 : 0, static_cast<int>(EmuConfig.Speedhacks.EECycleRate),
			static_cast<int>(EmuConfig.Speedhacks.EECycleSkip), g_android_affinity_mode, s_adpf_enabled ? 1 : 0,
			static_cast<int>(EmuConfig.GS.AccurateBlendingUnit), static_cast<int>(EmuConfig.GS.TextureFiltering),
			static_cast<int>(EmuConfig.GS.TriFilter), static_cast<int>(EmuConfig.GS.MaxAnisotropy),
			EmuConfig.GS.HWMipmap ? 1 : 0, EmuConfig.GS.HWAA1 ? 1 : 0, static_cast<int>(EmuConfig.GS.Dithering));
		if (s_perffile_last_cfg != cfg) // a new game, a settings change or a bench override
		{
			s_perffile_last_cfg = cfg;
			s_perffile_pending += cfg;
		}
	}
	char stamp[32];
	std::snprintf(stamp, sizeof(stamp), "t=%.1f ", Common::Timer::ConvertValueToSeconds(Common::Timer::GetCurrentValue()));
	s_perffile_pending += stamp;
	s_perffile_pending += line;
	{
		char narrow[24]; // the narrow-tier placement: -2 not in force, else NarrowPlacement (0 EE, 1 VU1, 2 GS front, ...)
		std::snprintf(narrow, sizeof(narrow), " narrow=%d", VMManager::Internal::GetNarrowTierOwner());
		s_perffile_pending += narrow;
		// Render pass fusion this window: runs drawn fused / runs that fell back to their own order.
		static u64 s_last_fuse[2] = {};
		u64 fuse[2];
		for (int i = 0; i < 2; i++)
		{
			const u64 now = g_strip_fuse_runs[i].load(std::memory_order_relaxed);
			fuse[i] = now - s_last_fuse[i];
			s_last_fuse[i] = now;
		}
		s_perffile_pending += fmt::format(" fuse={}/{}", fuse[0], fuse[1]);
		// Two-texture draws (GSPairDraw.cpp): pairs joined / draws they became / first draws that went out alone.
		static u64 s_last_pair[3] = {};
		u64 pair[3];
		for (int i = 0; i < 3; i++)
		{
			const u64 now = g_pair_draws[i].load(std::memory_order_relaxed);
			pair[i] = now - s_last_pair[i];
			s_last_pair[i] = now;
		}
		s_perffile_pending += fmt::format(" pair={}/{}/{}", pair[0], pair[1], pair[2]);
		// Twin targets (GSTwinTargets.h): pairs held / draws they became / first draws that went out without a second.
		static u64 s_last_twin[3] = {};
		u64 twin[3];
		for (int i = 0; i < 3; i++)
		{
			const u64 now = g_twin_draws[i].load(std::memory_order_relaxed);
			twin[i] = now - s_last_twin[i];
			s_last_twin[i] = now;
		}
		s_perffile_pending += fmt::format(" twin={}/{}/{}", twin[0], twin[1], twin[2]);
		static u64 s_last_alay[2] = {};
		u64 alay[2];
		for (int i = 0; i < 2; i++)
		{
			const u64 now = g_alpha_layers[i].load(std::memory_order_relaxed);
			alay[i] = now - s_last_alay[i];
			s_last_alay[i] = now;
		}
		s_perffile_pending += fmt::format(" alay={}/{}", alay[0], alay[1]);
#if defined(__aarch64__)
		// VU1 runs of a program specialised on its list in the window / runs of such an interpreter as it is / programs made since the start.
		s_perffile_pending += fmt::format(" spec={}/{}/{}", g_vuSpecRuns.exchange(0, std::memory_order_relaxed), g_vuSpecMissed.exchange(0, std::memory_order_relaxed),
			g_vuSpecMade.load(std::memory_order_relaxed));
		// Checks for finite numbers that failed since the start (mVUvuAotCleanWatch gives them up past one in 32 runs).
		s_perffile_pending += fmt::format(" dirty={}", vuAotDirtyEntries());
#endif
		// Draws of such runs taken without Draw(), and those that needed it after all.
		static u64 s_last_skip[2] = {};
		u64 skip[2];
		for (int i = 0; i < 2; i++)
		{
			const u64 now = g_pair_run_draws[i].load(std::memory_order_relaxed);
			skip[i] = now - s_last_skip[i];
			s_last_skip[i] = now;
		}
		s_perffile_pending += fmt::format(" skip={}/{}", skip[0], skip[1]);
	}
	s_perffile_pending += "\n";
	if (s_perffile_pending.size() > (1u << 20)) // nobody is collecting it: keep the newest part
		s_perffile_pending.erase(0, s_perffile_pending.size() - (1u << 19));
}

std::string PerformanceMetrics::TakePerfFileText()
{
	std::lock_guard<std::mutex> lock(s_perffile_mutex);
	std::string out;
	out.swap(s_perffile_pending);
	return out;
}
#endif

void PerformanceMetrics::Clear()
{
	Reset();

	s_fps = 0.0f;
	s_avg_vps.ClearStats();
	s_internal_fps = 0.0f;
	s_minimum_frame_time = 0.0f;
	s_average_frame_time = 0.0f;
	s_maximum_frame_time = 0.0f;
	s_internal_fps_method = PerformanceMetrics::InternalFPSMethod::None;

	s_cpu_thread_usage = 0.0f;
	s_cpu_thread_time = 0.0f;
	s_gs_thread_usage = 0.0f;
	s_gs_thread_time = 0.0f;
	s_gs_back_thread_usage = 0.0f;
	s_gs_back_thread_time = 0.0f;
	s_vu_thread_usage = 0.0f;
	s_vu_thread_time = 0.0f;
	s_iop_thread_usage = 0.0f;
	s_iop_thread_time = 0.0f;

	s_average_gpu_time = 0.0f;
	s_last_gpu_time = 0.0f;
	s_gpu_usage = 0.0f;

	s_frame_number = 0;

	s_session_timer.Reset();
	s_log_accum_time = 0.0f;
	s_log_accum_frames = 0;

	s_frame_time_history.fill(0.0f);
	s_frame_time_history_pos = 0;
}

void PerformanceMetrics::LogSessionSummary()
{
	const double elapsed = s_session_timer.GetTimeSeconds();
	if (s_frame_number == 0 || elapsed < 1.0)
		return;
	Console.WriteLn("PerfLog session: %llu frames in %.1fs wall = %.2f fps average",
		static_cast<unsigned long long>(s_frame_number), elapsed,
		static_cast<double>(s_frame_number) / elapsed);
}

void PerformanceMetrics::Reset()
{
	s_frames_since_last_update = 0;
	s_unskipped_frames_since_last_update = 0;
	s_gs_framebuffer_blits_since_last_update = 0;
	s_gs_privileged_register_writes_since_last_update = 0;
	s_minimum_frame_time_accumulator = 0.0f;
	s_average_frame_time_accumulator = 0.0f;
	s_maximum_frame_time_accumulator = 0.0f;

	s_accumulated_gpu_time = 0.0f;
	s_presents_since_last_update = 0;

	s_last_update_time.Reset();
	s_last_frame_time.Reset();

	s_last_cpu_time = s_cpu_thread_handle.GetCPUTime();
	s_last_gs_time = MTGS::GetThreadHandle().GetCPUTime();
	SampleGSBackThreadCPUTime(); // rebases the running total; the delta is deliberately dropped
	s_last_vu_time = THREAD_VU1 ? vu1Thread.GetThreadHandle().GetCPUTime() : 0;
	SampleIOPThreadCPUTime(); // rebases the running total; the delta is deliberately dropped
	s_last_ticks = GetCPUTicks();

	for (GSSWThreadStats& stat : s_gs_sw_threads)
		stat.last_cpu_time = stat.handle.GetCPUTime();
}

void PerformanceMetrics::Update(bool gs_register_write, bool fb_blit, bool is_skipping_present)
{
	if (!is_skipping_present)
	{
		const float frame_time = s_last_frame_time.GetTimeMillisecondsAndReset();
		s_minimum_frame_time_accumulator = (s_minimum_frame_time_accumulator == 0.0f) ? frame_time : std::min(s_minimum_frame_time_accumulator, frame_time);
		s_average_frame_time_accumulator += frame_time;
		s_maximum_frame_time_accumulator = std::max(s_maximum_frame_time_accumulator, frame_time);
		s_frame_time_history[s_frame_time_history_pos] = frame_time;
		s_frame_time_history_pos = (s_frame_time_history_pos + 1) % NUM_FRAME_TIME_SAMPLES;
		s_unskipped_frames_since_last_update++;
	}

	s_frames_since_last_update++;
	s_gs_privileged_register_writes_since_last_update += static_cast<u32>(gs_register_write);
	s_gs_framebuffer_blits_since_last_update += static_cast<u32>(fb_blit);
	s_frame_number++;

	const Common::Timer::Value now_ticks = Common::Timer::GetCurrentValue();
	const Common::Timer::Value ticks_diff = now_ticks - s_last_update_time.GetStartValue();
	const float time = Common::Timer::ConvertValueToSeconds(ticks_diff);
	if (time < UPDATE_INTERVAL)
		return;

	s_last_update_time.ResetTo(now_ticks);
	s_window_seq.fetch_add(1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	s_window_seconds = time;
	s_minimum_frame_time = std::exchange(s_minimum_frame_time_accumulator, 0.0f);
	s_average_frame_time = std::exchange(s_average_frame_time_accumulator, 0.0f) / static_cast<float>(s_unskipped_frames_since_last_update);
	s_maximum_frame_time = std::exchange(s_maximum_frame_time_accumulator, 0.0f);
	s_fps = static_cast<float>(s_frames_since_last_update) / time;
	s_avg_vps.UpdateAvgFPS(s_fps);
	s_average_gpu_time = s_accumulated_gpu_time / static_cast<float>(s_unskipped_frames_since_last_update);
	s_average_gpu_vs_invocations = static_cast<double>(s_accumulated_gpu_vs_invocations) / static_cast<double>(s_unskipped_frames_since_last_update);
	s_average_gpu_ps_invocations = static_cast<double>(s_accumulated_gpu_ps_invocations) / static_cast<double>(s_unskipped_frames_since_last_update);
	s_gpu_usage = s_accumulated_gpu_time / (time * 10.0f);
	s_accumulated_gpu_time = 0.0f;
	s_accumulated_gpu_vs_invocations = 0;
	s_accumulated_gpu_ps_invocations = 0;

	// prefer privileged register write based framerate detection, it's less likely to have false positives
	if (s_gs_privileged_register_writes_since_last_update > 0 && !EmuConfig.Gamefixes.BlitInternalFPSHack)
	{
		s_internal_fps = static_cast<float>(s_gs_privileged_register_writes_since_last_update) / time;
		s_internal_fps_method = InternalFPSMethod::GSPrivilegedRegister;
	}
	else if (s_gs_framebuffer_blits_since_last_update > 0)
	{
		s_internal_fps = static_cast<float>(s_gs_framebuffer_blits_since_last_update) / time;
		s_internal_fps_method = InternalFPSMethod::DISPFBBlit;
	}
	else
	{
		s_internal_fps = 0;
		s_internal_fps_method = InternalFPSMethod::None;
	}

	s_gs_privileged_register_writes_since_last_update = 0;
	s_gs_framebuffer_blits_since_last_update = 0;

	const u64 ticks = GetCPUTicks();
	const u64 ticks_delta = ticks - s_last_ticks;
	s_last_ticks = ticks;

	const double pct_divider =
		100.0 * (1.0 / ((static_cast<double>(ticks_delta) * static_cast<double>(Threading::GetThreadTicksPerSecond())) /
						   static_cast<double>(GetTickFrequency())));
	const double time_divider = 1000.0 * (1.0 / static_cast<double>(Threading::GetThreadTicksPerSecond())) *
								(1.0 / static_cast<double>(s_frames_since_last_update));

	const u64 cpu_time = s_cpu_thread_handle.GetCPUTime();
	const u64 gs_time = MTGS::GetThreadHandle().GetCPUTime();
	const u64 gs_back_delta = SampleGSBackThreadCPUTime();
	const u64 vu_time = THREAD_VU1 ? vu1Thread.GetThreadHandle().GetCPUTime() : 0;
	const u64 iop_delta = SampleIOPThreadCPUTime();

	const u64 cpu_delta = cpu_time - s_last_cpu_time;
	const u64 gs_delta = gs_time - s_last_gs_time;
	const u64 vu_delta = vu_time - s_last_vu_time;
	s_last_cpu_time = cpu_time;
	s_last_gs_time = gs_time;
	s_last_vu_time = vu_time;

	s_cpu_thread_usage = static_cast<double>(cpu_delta) * pct_divider;
	s_gs_thread_usage = static_cast<double>(gs_delta) * pct_divider;
	s_gs_back_thread_usage = static_cast<double>(gs_back_delta) * pct_divider;
	s_vu_thread_usage = static_cast<double>(vu_delta) * pct_divider;
	s_iop_thread_usage = static_cast<double>(iop_delta) * pct_divider;
	s_cpu_thread_time = static_cast<double>(cpu_delta) * time_divider;
	s_gs_thread_time = static_cast<double>(gs_delta) * time_divider;
	s_gs_back_thread_time = static_cast<double>(gs_back_delta) * time_divider;
	s_vu_thread_time = static_cast<double>(vu_delta) * time_divider;
	s_iop_thread_time = static_cast<double>(iop_delta) * time_divider;

	{
		IopThread::PrimeLoad load;
		load.present[IopThread::kPrimeEE] = true;
		load.busy[IopThread::kPrimeEE] = s_cpu_thread_usage;
		load.present[IopThread::kPrimeVU] = THREAD_VU1;
		load.busy[IopThread::kPrimeVU] = s_vu_thread_usage;
		load.present[IopThread::kPrimeGSFront] = true;
		load.busy[IopThread::kPrimeGSFront] = s_gs_thread_usage;
		load.present[IopThread::kPrimeGSBack] = HasGSBackThread();
		load.busy[IopThread::kPrimeGSBack] = s_gs_back_thread_usage;
		load.vps = s_fps;
		load.target_vps = GetVerticalFrequency();
		load.draws = g_perfmon.Get(GSPerfMon::DrawCalls);
		VMManager::Internal::UpdatePrimeCorePlacement(load);
	}

	for (GSSWThreadStats& thread : s_gs_sw_threads)
	{
		const u64 time = thread.handle.GetCPUTime();
		const u64 delta = time - thread.last_cpu_time;
		thread.last_cpu_time = time;
		thread.usage = static_cast<double>(delta) * pct_divider;
		thread.time = static_cast<double>(delta) * time_divider;
	}

#if defined(__ANDROID__)
	// Bench telemetry: one machine-readable logcat line per update window (tag ARMSX2PERF), read over adb by
	// tools/perfcap. Per-frame costs in ms are device-independent enough to compare builds; the IOP wait is how
	// long the EE thread stalled per frame waiting for the IOP thread to catch up (lag spins + emulation holds).
	AdpfUpdateHeadroom(s_maximum_frame_time);
#if !defined(ARMSX2_RELEASE) // the release build has no telemetry line and no Documents perf log
	{
		static IopThread::Stats s_bench_last_iop = {};
		double iop_wait_us = 0.0, iop_waits = 0.0;
		// EE wall time per frame spent waiting on the GS thread and the VU1 thread (spins and sleeps).
		double ee_gswait_ms = 0.0, ee_vuwait_ms = 0.0;
		{
			static u64 s_last_gs_wait = 0, s_last_vu_wait = 0;
			const u64 gs_w = s_bench_ee_gs_wait_ticks.load(std::memory_order_relaxed);
			const u64 vu_w = s_bench_ee_vu_wait_ticks.load(std::memory_order_relaxed);
			const double ms_per_tick = 1000.0 / static_cast<double>(GetTickFrequency());
			const double f = std::max<double>(s_frames_since_last_update, 1.0);
			ee_gswait_ms = static_cast<double>(gs_w >= s_last_gs_wait ? gs_w - s_last_gs_wait : gs_w) * ms_per_tick / f;
			ee_vuwait_ms = static_cast<double>(vu_w >= s_last_vu_wait ? vu_w - s_last_vu_wait : vu_w) * ms_per_tick / f;
			s_last_gs_wait = gs_w;
			s_last_vu_wait = vu_w;
		}
		double adpf_headroom = 0.0; // 0 = no ADPF session; otherwise the deadline as a fraction of the frame
		{
			std::lock_guard<std::mutex> lock(s_adpf_mutex);
			if (s_adpf_enabled && s_adpf_session)
				adpf_headroom = s_adpf_headroom.load(std::memory_order_relaxed);
		}
		if (HasIOPThread())
		{
			const IopThread::Stats now = IopThread::GetStats();
			const double f = std::max<double>(s_frames_since_last_update, 1.0);
			const auto d = [](u64 a, u64 b) { return static_cast<double>(a >= b ? a - b : a); };
			iop_wait_us = (d(now.lag_stall_ns, s_bench_last_iop.lag_stall_ns) +
							  d(now.emu_hold_stall_ns, s_bench_last_iop.emu_hold_stall_ns)) / 1000.0 / f;
			iop_waits = (d(now.lag_spins, s_bench_last_iop.lag_spins) + d(now.emu_hold_requests, s_bench_last_iop.emu_hold_requests)) / f;
			s_bench_last_iop = now;
		}
		// GS thread wall time per frame spent presenting (inline, or waiting for the Vulkan present thread).
		double gs_present_ms = 0.0;
		{
			static u64 s_last_present = 0;
			const u64 now_ns = g_bench_gs_present_wait_ns.load(std::memory_order_relaxed);
			gs_present_ms = static_cast<double>(now_ns >= s_last_present ? now_ns - s_last_present : now_ns) / 1e6 /
							std::max<double>(s_frames_since_last_update, 1.0);
			s_last_present = now_ns;
		}
		double gpu_tail_ms = 0.0; // the present thread's time in vkQueuePresentKHR, per frame
		{
			static u64 s_last_tail = 0;
			const u64 now_ns = g_bench_present_thread_ns.load(std::memory_order_relaxed);
			gpu_tail_ms = static_cast<double>(now_ns >= s_last_tail ? now_ns - s_last_tail : now_ns) / 1e6 /
						  std::max<double>(s_frames_since_last_update, 1.0);
			s_last_tail = now_ns;
		}
		// Per-primitive barrier splits per frame, by cause (GSDeviceVK::SendHWDraw): "prims/draws" each.
		char split[640];
		{
			static const char* const names[7] = {"date", "blend", "afail", "fbmask", "shuffle", "zfb", "other"};
			static u64 s_last_p[7] = {}, s_last_d[7] = {};
			const double frames = std::max<double>(s_frames_since_last_update, 1.0);
			int pos = 0;
			for (int i = 0; i < 7; i++)
			{
				const u64 p = g_bench_split_prims[i].load(std::memory_order_relaxed);
				const u64 d = g_bench_split_draws[i].load(std::memory_order_relaxed);
				pos += std::snprintf(split + pos, sizeof(split) - pos, " sp_%s=%.0f/%.1f", names[i],
					static_cast<double>(p - s_last_p[i]) / frames, static_cast<double>(d - s_last_d[i]) / frames);
				s_last_p[i] = p;
				s_last_d[i] = d;
			}
			// ClearGSLocalMemory per frame: skipped by the memo / rerun after page writes / no memo match.
			static u64 s_last_c[3] = {};
			pos += std::snprintf(split + pos, sizeof(split) - pos, " clr=");
			for (int i = 0; i < 3; i++)
			{
				const u64 c = g_bench_clear_memo[i].load(std::memory_order_relaxed);
				pos += std::snprintf(split + pos, sizeof(split) - pos, "%s%.2f", i ? "/" : "", static_cast<double>(c - s_last_c[i]) / frames);
				s_last_c[i] = c;
			}
			// TFX texture sets per frame on the non-push path: reused from the command buffer's cache / allocated.
			static u64 s_last_ds[2] = {};
			const u64 ds0 = g_bench_tfx_set_cache[0].load(std::memory_order_relaxed);
			const u64 ds1 = g_bench_tfx_set_cache[1].load(std::memory_order_relaxed);
			pos += std::snprintf(split + pos, sizeof(split) - pos, " ds=%.1f/%.1f", static_cast<double>(ds0 - s_last_ds[0]) / frames,
				static_cast<double>(ds1 - s_last_ds[1]) / frames);
			s_last_ds[0] = ds0;
			s_last_ds[1] = ds1;
		}
		// The GPU work handed over per frame (GSPerfMon, averaged over its last 32 frames): on a tiler the passes
		// and their area are the tile load/store bill, which no GPU timer reports where the driver lacks timestamps.
		char gpu_work[256];
		std::snprintf(gpu_work, sizeof(gpu_work),
			" gpu_tail_ms=%.3f dc=%.0f rp=%.1f rpmpix=%.2f tcopy=%.1f tup=%.1f bar=%.1f rb=%.2f gpuw=%.2f pipesw=%.0f",
			gpu_tail_ms,
			g_perfmon.Get(GSPerfMon::DrawCalls), g_perfmon.Get(GSPerfMon::RenderPasses),
			g_perfmon.Get(GSPerfMon::RenderPassAreaPixels) / 1e6, g_perfmon.Get(GSPerfMon::TextureCopies),
			g_perfmon.Get(GSPerfMon::TextureUploads), g_perfmon.Get(GSPerfMon::Barriers),
			g_perfmon.Get(GSPerfMon::Readbacks), g_perfmon.Get(GSPerfMon::GpuBlockingWaits),
			g_perfmon.Get(GSPerfMon::PipelineSwitches));
		// Frames handed to the present path per second (not skipped as duplicates, by the FPS cap or the throttle),
		// the swap chain's present mode, and the GS back thread's CPU time per frame spent watching its queue
		// (counted in gsb_ms, but not work).
		double gsb_spin_ms = 0.0;
		{
			static u64 s_last_spin = 0;
			const u64 now_ns = g_bench_gsb_spin_ns.load(std::memory_order_relaxed);
			gsb_spin_ms = static_cast<double>(now_ns >= s_last_spin ? now_ns - s_last_spin : now_ns) / 1e6 /
						  std::max<double>(s_frames_since_last_update, 1.0);
			s_last_spin = now_ns;
		}
		char present_info[160];
		std::snprintf(present_info, sizeof(present_info), " pres=%.2f pmode=%d gsb_spin_ms=%.3f taken=%d",
			static_cast<double>(s_unskipped_frames_since_last_update) / std::max<double>(time, 1e-6),
			g_bench_vk_pmode.load(std::memory_order_relaxed), gsb_spin_ms, g_ee_taken);
		char line[1800];
		std::snprintf(line, sizeof(line),
			"fps=%.2f vps=%.2f ft_min=%.2f ft_avg=%.2f ft_max=%.2f ee_ms=%.3f gs_ms=%.3f gsb_ms=%.3f vu_ms=%.3f iop_ms=%.3f "
			"gpu_ms=%.3f ee_pct=%.1f gs_pct=%.1f vu_pct=%.1f iop_pct=%.1f iopwait_us=%.1f iopwaits=%.2f ee_gswait_ms=%.3f ee_vuwait_ms=%.3f "
			"gs_present_ms=%.3f vkpt=%d vkimg=%d affinity=%d adpf=%.2f frame=%llu%s%s%s",
			s_internal_fps, s_fps, s_minimum_frame_time, s_average_frame_time, s_maximum_frame_time, s_cpu_thread_time,
			s_gs_thread_time, s_gs_back_thread_time, s_vu_thread_time, s_iop_thread_time, s_average_gpu_time,
			s_cpu_thread_usage, s_gs_thread_usage, s_vu_thread_usage, s_iop_thread_usage, iop_wait_us, iop_waits,
			ee_gswait_ms, ee_vuwait_ms, gs_present_ms, g_bench_vk_present_thread.load(std::memory_order_relaxed),
			g_bench_vk_images.load(std::memory_order_relaxed), g_android_affinity_mode, adpf_headroom, static_cast<unsigned long long>(s_frame_number), present_info, gpu_work, split);
		__android_log_print(ANDROID_LOG_INFO, "ARMSX2PERF", "%s", line);
		PerfFileAppendWindow(line);
		{
			// Bench (debug.armsx2.iopstat=1): the IOP thread's per-frame counters, as the OSD shows them.
			static const bool s_iopstat = [] {
				char v[PROP_VALUE_MAX] = {};
				return __system_property_get("debug.armsx2.iopstat", v) > 0 && v[0] == '1';
			}();
			if (s_iopstat)
			{
				static IopThread::Stats s_prev = {};
				static u32 s_prev_frame = 0;
				const IopThread::Stats now = IopThread::GetStats();
				const u32 fr = g_FrameCount;
				const double f = fr > s_prev_frame ? static_cast<double>(fr - s_prev_frame) : 1.0;
				__android_log_print(ANDROID_LOG_INFO, "ARMSX2IOP", "ee_event_tests/f %.0f ff_wait %.1f ff_timeout %.1f ff_interp %.1f | %s",
					(now.ee_event_tests - s_prev.ee_event_tests) / f, (now.ee_ff_wait_loop - s_prev.ee_ff_wait_loop) / f,
					(now.ee_ff_timeout_loop - s_prev.ee_ff_timeout_loop) / f, (now.ee_ff_interpreter - s_prev.ee_ff_interpreter) / f,
					IopThread::OsdStatsLine().c_str());
				s_prev = now;
				s_prev_frame = fr;
			}
		}
	}
#endif

#endif

	// Rolling perf log (uses this window's frame count before it resets).
	s_log_accum_time += time;
	s_log_accum_frames += s_frames_since_last_update;
	if (s_log_accum_time >= LOG_INTERVAL)
	{
		// The back thread only exists with GS multi-threading on, so the field is
		// omitted rather than logged as a permanent 0% in the default configuration.
		char gs_back[32] = {};
		if (HasGSBackThread())
			std::snprintf(gs_back, sizeof(gs_back), " GSB %.0f%%", s_gs_back_thread_usage);

		// The IOP thread only exists while the IOP runs concurrently, so likewise omitted otherwise.
		char iop[32] = {};
		if (HasIOPThread())
			std::snprintf(iop, sizeof(iop), " IOP %.0f%%", s_iop_thread_usage);

		Console.WriteLn("PerfLog: %.1f fps | EE %.0f%% GS %.0f%%%s VU %.0f%%%s GPU %.0f%% | frame %llu",
			static_cast<float>(s_log_accum_frames) / s_log_accum_time, s_cpu_thread_usage,
			s_gs_thread_usage, gs_back, s_vu_thread_usage, iop, s_gpu_usage,
			static_cast<unsigned long long>(s_frame_number));
		s_log_accum_time = 0.0f;
		s_log_accum_frames = 0;
	}

	s_frames_since_last_update = 0;
	s_unskipped_frames_since_last_update = 0;
	s_presents_since_last_update = 0;

	s_window_seq.fetch_add(1, std::memory_order_release);

	Host::OnPerformanceMetricsUpdated();
}

void PerformanceMetrics::SetGPUTimerSupported(bool supported)
{
	s_gpu_timer_supported.store(supported, std::memory_order_relaxed);
}

bool PerformanceMetrics::HasGPUTimer()
{
	return s_gpu_timer_supported.load(std::memory_order_relaxed);
}

bool PerformanceMetrics::TryGetWindowSnapshot(WindowSnapshot* out)
{
	const u32 before = s_window_seq.load(std::memory_order_acquire);
	if (before == 0 || (before & 1))
		return false;

	WindowSnapshot snap;
	snap.sequence = before / 2;
	snap.seconds = s_window_seconds;
	snap.speed = GetSpeed();
	snap.ee_usage = s_cpu_thread_usage;
	snap.gs_usage = s_gs_thread_usage;
	snap.gs_back_usage = s_gs_back_thread_usage;
	snap.vu_usage = s_vu_thread_usage;
	snap.iop_usage = s_iop_thread_usage;
	snap.gpu_usage = s_gpu_usage;
	snap.has_gs_back_thread = HasGSBackThread();
	snap.has_iop_thread = HasIOPThread();
	snap.has_gpu_timer = HasGPUTimer();
	snap.ee_ms = static_cast<float>(s_cpu_thread_time);
	snap.gs_ms = static_cast<float>(s_gs_thread_time);
	snap.gs_back_ms = static_cast<float>(s_gs_back_thread_time);
	snap.gpu_ms = s_average_gpu_time;

	std::atomic_thread_fence(std::memory_order_acquire);
	if (s_window_seq.load(std::memory_order_relaxed) != before)
		return false;

	*out = snap;
	return true;
}

void PerformanceMetrics::OnGPUPresent(float gpu_time, u64 vs_invocations, u64 ps_invocations)
{
	s_last_gpu_time = gpu_time;
	s_accumulated_gpu_time += gpu_time;
	s_accumulated_gpu_vs_invocations += vs_invocations;
	s_accumulated_gpu_ps_invocations += ps_invocations;
	s_presents_since_last_update++;
}

void PerformanceMetrics::SetCPUThread(Threading::ThreadHandle thread)
{
	s_last_cpu_time = thread ? thread.GetCPUTime() : 0;
	s_cpu_thread_handle = std::move(thread);
}

void PerformanceMetrics::AdpfRegisterCallingThread()
{
#if defined(__ANDROID__)
	const int32_t tid = static_cast<int32_t>(syscall(SYS_gettid));
	std::lock_guard<std::mutex> lock(s_adpf_mutex);
	if (std::find(s_adpf_tids.begin(), s_adpf_tids.end(), tid) != s_adpf_tids.end())
		return;
	s_adpf_tids.push_back(tid);
	// The session's thread list is fixed at creation, so a newly-registered thread
	// means the current session is missing it — drop it and let the next frame
	// recreate it over the full set.
	if (s_adpf_session)
	{
		s_adpf.closeSession(s_adpf_session);
		s_adpf_session = nullptr;
	}
	s_adpf_create_failed = false;
#endif
}

void PerformanceMetrics::AdpfSetEnabled(bool enabled)
{
#if defined(__ANDROID__)
	std::lock_guard<std::mutex> lock(s_adpf_mutex);
	if (s_adpf_enabled == enabled)
		return;
	s_adpf_enabled = enabled;
	if (!enabled && s_adpf_session)
	{
		s_adpf.closeSession(s_adpf_session);
		s_adpf_session = nullptr;
	}
	if (enabled)
		s_adpf_create_failed = false; // allow the next frame to recreate
#else
	(void)enabled;
#endif
}

void PerformanceMetrics::AdpfShutdown()
{
#if defined(__ANDROID__)
	std::lock_guard<std::mutex> lock(s_adpf_mutex);
	if (s_adpf_session)
	{
		s_adpf.closeSession(s_adpf_session);
		s_adpf_session = nullptr;
	}
	s_adpf_tids.clear();
	s_adpf_create_failed = false;
	s_adpf_work_accum_ns = 0;
	s_adpf_headroom.store(kAdpfHeadroomInit, std::memory_order_relaxed);
	s_adpf_calm_windows = 0;
#endif
	s_frame_work_start = 0;
}

#if defined(__ANDROID__)
// Reports the frame's work to PerformanceHintManager. The limiter waits twice per frame, so a
// frame is two segments: the first is held in s_adpf_work_accum_ns and the pair is reported at
// the frame's last wait. `segment_open` is false when no period was open at this wait (first
// frame, or just resumed from a pause).
static void AdpfEndWorkSegment(bool segment_open, u64 segment_ticks, bool frame_end)
{
	std::lock_guard<std::mutex> lock(s_adpf_mutex);
	if (!s_adpf_enabled)
		return;
	AdpfEnsureSession();
	if (!s_adpf_session || !segment_open)
	{
		// If this is the frame's first wait, its second segment alone would under-report the
		// frame, so skip it.
		s_adpf_work_accum_ns = frame_end ? 0 : -1;
		return;
	}
	const int64_t segment_ns =
		static_cast<int64_t>((static_cast<double>(segment_ticks) * 1.0e9) / static_cast<double>(GetTickFrequency()));
	if (!frame_end)
	{
		if (s_adpf_work_accum_ns >= 0)
			s_adpf_work_accum_ns += segment_ns;
		return;
	}
	if (s_adpf_work_accum_ns < 0)
	{
		s_adpf_work_accum_ns = 0;
		return;
	}
	const int64_t work_ns = s_adpf_work_accum_ns + segment_ns;
	s_adpf_work_accum_ns = 0;
	const int64_t target = AdpfTargetNs();
	if (target > 0 && target != s_adpf_target_ns)
	{
		s_adpf.updateTarget(s_adpf_session, target);
		s_adpf_target_ns = target;
	}
	// Drop absurd outliers (savestate load, renderer recreation, debugger stall): a period several
	// times the deadline is not a real frame and would spam a spurious max-frequency demand.
	// (Measured against the frame period, not the headroom-scaled target.)
	const int64_t period_ns = AdpfFramePeriodNs();
	if (work_ns <= 0 || (period_ns > 0 && work_ns > period_ns * 4))
		return;
	if (s_adpf_paused)
	{
		Console.WriteLn("ADPF: reporting resumed.");
		s_adpf_paused = false;
	}
	const int ret = s_adpf.reportActual(s_adpf_session, work_ns);
	if (ret != 0 && !s_adpf_report_warned)
	{
		s_adpf_report_warned = true;
		Console.Warning("ADPF: reportActualWorkDuration returned %d — driver is ignoring the hint.", ret);
	}
}
#endif

u64 PerformanceMetrics::OnFrameWorkSegmentComplete(u64 now_ticks, bool frame_end)
{
	// Not pure CPU compute: the EE can still block behind a full MTGS queue that is itself
	// stalled on presentation, so some present-wait leaks in. The cycle-rate sampler times the
	// EE thread's GS and VU1 waits separately and subtracts them.
	const bool segment_open = (s_frame_work_start != 0);
	const u64 segment_ticks = (segment_open && now_ticks > s_frame_work_start) ? (now_ticks - s_frame_work_start) : 0;

#if defined(__ANDROID__)
	AdpfEndWorkSegment(segment_open, segment_ticks, frame_end);
	if (frame_end)
	{
		// Idempotent; re-asserted every frame because auto-tune may switch its own request off.
		EECycleRateSampler::RequestTally(true);
		EECycleRateTally tally;
		const bool got = EECycleRateSampler::GetTally(&tally);
		s_bench_tally_ok.store(got ? 1 : 0, std::memory_order_relaxed);
		if (got)
		{
			s_bench_ee_gs_wait_ticks.store(tally.gs_wait_ticks, std::memory_order_relaxed);
			s_bench_ee_vu_wait_ticks.store(tally.vu1_wait_ticks, std::memory_order_relaxed);
			s_bench_tally_frames.store(tally.frames, std::memory_order_relaxed);
		}
	}
#else
	(void)frame_end;
#endif

	return segment_ticks;
}

void PerformanceMetrics::OnFrameWorkBegin()
{
	s_frame_work_start = GetCPUTicks();
}

void PerformanceMetrics::OnFrameWorkPaused()
{
	// Not frame-limiting (unlimited / host-vsync / interrupted) — invalidate the period so no
	// wall-time-with-wait duration is measured.
	s_frame_work_start = 0;

#if defined(__ANDROID__)
	// Edge-log, so a tester never sees "ACTIVE" while nothing is actually being submitted.
	std::lock_guard<std::mutex> lock(s_adpf_mutex);
	if (s_adpf_session && !s_adpf_paused)
	{
		Console.WriteLn("ADPF: reporting paused (unlimited / host-vsync / interrupted) — no durations submitted.");
		s_adpf_paused = true;
	}
	s_adpf_work_accum_ns = 0;
#endif
}

u64 PerformanceMetrics::GetCPUThreadCPUTime()
{
	return s_cpu_thread_handle.GetCPUTime();
}

void PerformanceMetrics::SetGSSWThreadCount(u32 count)
{
	s_gs_sw_threads.clear();
	s_gs_sw_threads.resize(count);
}

void PerformanceMetrics::SetGSSWThread(u32 index, Threading::ThreadHandle thread)
{
	s_gs_sw_threads[index].last_cpu_time = thread ? thread.GetCPUTime() : 0;
	s_gs_sw_threads[index].handle = std::move(thread);
}

void PerformanceMetrics::SetGSBackThread(Threading::ThreadHandle thread)
{
	std::unique_lock lock(s_gs_back_thread_mutex);
	// Rebase off the incoming handle, so the first window after a GSreopen respawn measures
	// this thread's time rather than its difference against the retired thread's total.
	s_last_gs_back_time = thread ? thread.GetCPUTime() : 0;
	s_gs_back_thread_handle = std::move(thread);
}

void PerformanceMetrics::SetIOPThread(Threading::ThreadHandle thread)
{
	std::unique_lock lock(s_iop_thread_mutex);
	// Rebase off the incoming handle, so the first window after a start measures this thread's time
	// and not its difference against the retired thread's total.
	s_last_iop_time = thread ? thread.GetCPUTime() : 0;
	s_iop_thread_handle = std::move(thread);
	if (!s_iop_thread_handle)
	{
		s_iop_thread_usage = 0.0f;
		s_iop_thread_time = 0.0f;
	}
}

u64 PerformanceMetrics::GetFrameNumber()
{
	return s_frame_number;
}

PerformanceMetrics::InternalFPSMethod PerformanceMetrics::GetInternalFPSMethod()
{
	return s_internal_fps_method;
}

bool PerformanceMetrics::IsInternalFPSValid()
{
	return s_internal_fps_method != InternalFPSMethod::None;
}

float PerformanceMetrics::GetFPS()
{
	return s_fps;
}

float PerformanceMetrics::GetAvgVPS()
{
	return s_avg_vps.GetAvgFPS();
}

float PerformanceMetrics::GetInternalFPS()
{
	return s_internal_fps;
}

float PerformanceMetrics::GetSpeed()
{
	return (s_fps / VMManager::GetFrameRate()) * 100.0;
}

float PerformanceMetrics::GetAverageFrameTime()
{
	return s_average_frame_time;
}

float PerformanceMetrics::GetMinimumFrameTime()
{
	return s_minimum_frame_time;
}

float PerformanceMetrics::GetMaximumFrameTime()
{
	return s_maximum_frame_time;
}

double PerformanceMetrics::GetCPUThreadUsage()
{
	return s_cpu_thread_usage;
}

double PerformanceMetrics::GetCPUThreadAverageTime()
{
	return s_cpu_thread_time;
}

float PerformanceMetrics::GetGSThreadUsage()
{
	return s_gs_thread_usage;
}

float PerformanceMetrics::GetGSThreadAverageTime()
{
	return s_gs_thread_time;
}

bool PerformanceMetrics::HasGSBackThread()
{
	std::unique_lock lock(s_gs_back_thread_mutex);
	return static_cast<bool>(s_gs_back_thread_handle);
}

float PerformanceMetrics::GetGSBackThreadUsage()
{
	return s_gs_back_thread_usage;
}

float PerformanceMetrics::GetGSBackThreadAverageTime()
{
	return s_gs_back_thread_time;
}

float PerformanceMetrics::GetVUThreadUsage()
{
	return s_vu_thread_usage;
}

float PerformanceMetrics::GetVUThreadAverageTime()
{
	return s_vu_thread_time;
}

bool PerformanceMetrics::HasIOPThread()
{
	std::unique_lock lock(s_iop_thread_mutex);
	return static_cast<bool>(s_iop_thread_handle);
}

float PerformanceMetrics::GetIOPThreadUsage()
{
	return s_iop_thread_usage;
}

float PerformanceMetrics::GetIOPThreadAverageTime()
{
	return s_iop_thread_time;
}

u32 PerformanceMetrics::GetGSSWThreadCount()
{
	return static_cast<u32>(s_gs_sw_threads.size());
}

double PerformanceMetrics::GetGSSWThreadUsage(u32 index)
{
	return s_gs_sw_threads[index].usage;
}

double PerformanceMetrics::GetGSSWThreadAverageTime(u32 index)
{
	return s_gs_sw_threads[index].time;
}

float PerformanceMetrics::GetGPUUsage()
{
	return s_gpu_usage;
}

float PerformanceMetrics::GetGPUAverageTime()
{
	return s_average_gpu_time;
}

float PerformanceMetrics::GetLastGPUTime()
{
	return s_last_gpu_time;
}

double PerformanceMetrics::GetGPUAverageVSInvocations()
{
	return s_average_gpu_vs_invocations;
}

double PerformanceMetrics::GetGPUAveragePSInvocations()
{
	return s_average_gpu_ps_invocations;
}

const PerformanceMetrics::FrameTimeHistory& PerformanceMetrics::GetFrameTimeHistory()
{
	return s_frame_time_history;
}

u32 PerformanceMetrics::GetFrameTimeHistoryPos()
{
	return s_frame_time_history_pos;
}
