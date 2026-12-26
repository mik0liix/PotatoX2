// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "PotatoMode.h"

#include "Achievements.h"
#include "Config.h"
#include "Host.h"
#include "IopThread/IopThreadVm.h"
#include "MTGS.h"
#include "MTVU.h"
#include "PerformanceMetrics.h"
#include "SIO/Sio.h"
#include "SPU2/spu2.h"
#include "SaveState.h"
#include "VMManager.h"
#include "INISettingsInterface.h"

#include "common/Console.h"
#include "common/Error.h"
#include "common/Path.h"
#include "common/Timer.h"

#include "fmt/format.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#endif

extern std::atomic<int> g_drop_level; // GS.cpp
extern std::atomic<u32> g_drop_frames, g_drop_dropped; // MTGS.cpp
extern bool g_state_keep_code; // SaveState.cpp

namespace PotatoMode
{
	namespace
	{
		struct Level
		{
			float scale; // of the PS2's own resolution, times 64 a whole number: games draw in strips of 64 pixels
			bool drop; // late frames are not drawn
		};

		struct Moment
		{
			std::vector<u8> state;
			double cost = 0.0; // of a frame when it was taken, against the time it has
			std::thread packer;
			std::atomic<bool> packed{false};
			~Moment()
			{
				if (packer.joinable())
					packer.join();
			}
		};

		constexpr float kScales[] = {1.0f, 0.75f, 0.625f, 0.5f}; // whole 64ths, others leave seams; coarser hurts the eyes
		constexpr int kLowest = 3;
		constexpr size_t kMoments = 5;
		constexpr int kWarm = 40, kTimed = 120, kWindow = 15;

		enum class Phase
		{
			Off,
			Start, // set up at the next vsync
			Trial,
			Play,
		};

		bool s_enabled = false;
		std::atomic<bool> s_on{false}; // s_enabled for the other threads
		bool s_wanted = false, s_forced = false;
		std::atomic<bool> s_setting_up{false};
		bool s_boot = true; // no vsync of this game yet: what was chosen for it before is used, there is nothing to measure
		Phase s_phase = Phase::Off;
		Level s_level = {1.0f, false};
		std::vector<std::unique_ptr<Moment>> s_moments;

		// The setup
		std::unique_ptr<Moment> s_here;
		size_t s_moment = 0; // the one being played
		int s_try = 0;
		int s_frame = 0;
		bool s_again = false; // the trial that ran was the second look at settings that nearly held
		bool s_near = false; // the one that ended missed by little
		bool s_first = false; // the first run only fills the caches and is not judged
		double s_gpu_ms = 0.0; // of a frame in the trial that ended, 0 when the device does not tell
		int s_blur_lo = 0, s_blur_hi = 0; // the search among kScales
		enum class Search { LowestAlone, Blur, DropAlone, DropBlur } s_search;
		double s_at[kWarm + kTimed + 1];
		Common::Timer s_timer;
		u32 s_frames0, s_dropped0;

		// The watch over the game
		double s_ring[60];
		u32 s_ring_n = 0;
		Common::Timer s_since_taken;

		double FrameMs()
		{
			const float rate = VMManager::GetFrameRate();
			return rate > 1.0f ? 1000.0 / rate : 1000.0 / 59.94;
		}

		void Put(Level level)
		{
			s_level = level;
			g_drop_level.store(level.drop ? 3 : 0, std::memory_order_relaxed);
			VMManager::ApplySettings(); // OverrideConfig puts the scale over the user's
		}

		std::unique_ptr<Moment> Take(double cost, bool now)
		{
			Error error;
			std::unique_ptr<ArchiveEntryList> list;
			{
				IopThread::VmHold iop_hold;
				list = SaveState_DownloadState(&error);
			}
			if (!list)
				return {};
			std::unique_ptr<Moment> m = std::make_unique<Moment>();
			m->cost = cost;
			const auto pack = [](Moment* to, std::unique_ptr<ArchiveEntryList> from) {
				Error e;
				if (!SaveState_ZipToBuffer(std::move(from), nullptr, &to->state, &e))
					to->state.clear();
				to->packed.store(true, std::memory_order_release);
			};
			if (now)
				pack(m.get(), std::move(list));
			else
				m->packer = std::thread([pack, to = m.get(), from = std::move(list)]() mutable {
#ifdef __linux__
					setpriority(PRIO_PROCESS, gettid(), 10); // the game's threads first
#endif
					pack(to, std::move(from));
				});
			return m;
		}

		void Settle(Moment& m)
		{
			if (m.packer.joinable())
				m.packer.join();
		}

		bool GoTo(Moment& m)
		{
			Error error;
			g_state_keep_code = true;
			const bool ok = !m.state.empty() && SaveState_UnzipFromBuffer(m.state.data(), m.state.size(), &error);
			g_state_keep_code = false;
			return ok;
		}

		void Say(std::string text, float seconds)
		{
			Host::AddKeyedOSDMessage("PotatoMode", std::move(text), seconds);
		}

		// What was chosen for a game, by its serial, in a file of its own: the player's settings stay as they are.
		std::string ChoiceFile()
		{
			return Path::Combine(EmuFolders::GameSettings, "potatomode.ini");
		}

		void SaveChoice(Level level)
		{
			const std::string serial = VMManager::GetDiscSerial();
			if (serial.empty())
				return;
			INISettingsInterface ini(ChoiceFile());
			ini.Load();
			ini.SetFloatValue(serial.c_str(), "Scale", level.scale);
			ini.SetBoolValue(serial.c_str(), "SkipLate", level.drop);
			Error error;
			if (!ini.Save(&error))
				Console.WriteLn(fmt::format("POTATO choice not saved: {}", error.GetDescription()));
		}

		bool LoadChoice(Level& level)
		{
			const std::string serial = VMManager::GetDiscSerial();
			INISettingsInterface ini(ChoiceFile());
			if (serial.empty() || !ini.Load() || !ini.GetFloatValue(serial.c_str(), "Scale", &level.scale))
				return false;
			ini.GetBoolValue(serial.c_str(), "SkipLate", &level.drop);
			// Only a step of ours: the file can be edited by hand.
			return std::find(std::begin(kScales), std::end(kScales), level.scale) != std::end(kScales);
		}

		void PlayWith(Level level)
		{
			Put(level);
			g_drop_level.store(3, std::memory_order_relaxed); // in play a late frame is skipped whatever was chosen
			s_phase = Phase::Play;
			s_ring_n = 0;
			s_since_taken.Reset();
		}

		bool Begin(Level level)
		{
			Put(level);
			// Without dropped frames the time a frame takes is the measure, so the game runs free; with them, whether it keeps up.
			VMManager::SetLimiterMode(level.drop ? LimiterModeType::Nominal : LimiterModeType::Unlimited);
			s_frame = 0;
			s_try++;
			Say(fmt::format(TRANSLATE_FS("PotatoMode", "Setting up for this device... {}"), s_try), 10.0f);
			return GoTo(*s_moments[s_moment]);
		}

		void Finish(Level level, bool holds)
		{
			PlayWith(level);
			SaveChoice(level);
			VMManager::SetLimiterMode(LimiterModeType::Nominal);
			if (s_here)
				GoTo(*s_here);
			s_here.reset();
			SPU2::SetOutputMuted(false);
			s_setting_up.store(false, std::memory_order_relaxed);
			s_ring_n = 0;
			Console.WriteLn(fmt::format("POTATO done: scale {} drop {} holds {} after {} trials on {} moments", level.scale, level.drop, holds, s_try, s_moments.size()));
			Say(holds ? fmt::format(TRANSLATE_FS("PotatoMode", "Ready: picture {}%{}"), static_cast<int>(level.scale * 100.0f), level.drop ? TRANSLATE_STR("PotatoMode", ", late frames skipped") : "") :
						TRANSLATE_STR("PotatoMode", "This device cannot hold the game's full speed. The fastest settings are on."),
				6.0f);
		}

		// The trial that ended, against the time a frame has.
		bool Holds()
		{
			const double ms = FrameMs();
			const double all = (s_at[kWarm + kTimed] - s_at[kWarm]) / kTimed;
			double slow = 0.0;
			for (int i = kWarm + kWindow; i <= kWarm + kTimed; i++)
				slow = std::max(slow, (s_at[i] - s_at[i - kWindow]) / kWindow);
			const u32 frames = g_drop_frames.load() - s_frames0, dropped = g_drop_dropped.load() - s_dropped0;
			s_gpu_ms = PerformanceMetrics::GetGPUAverageTime();
			// Where the game ran free, a twentieth in reserve for a warm device; what is still late then is dropped in play.
			const bool ok = s_level.drop ? (all <= ms * 1.015 && slow <= ms * 1.15) : (all <= ms * 0.95 && slow <= ms * 1.10);
			s_near = !ok && all <= ms * (s_level.drop ? 1.25 : 1.0); // one stumble decides nothing
			Console.WriteLn(fmt::format("POTATO trial {} moment {} scale {} drop {}: {:.2f} ms, slowest quarter second {:.2f}, GPU {:.1f}, dropped {} of {} -> {}", s_try, s_moment,
				s_level.scale, s_level.drop, all, slow, s_gpu_ms, dropped, frames, ok ? "holds" : "no"));
			return ok;
		}

		void Next(bool ok)
		{
			if (std::exchange(s_first, false))
			{
				s_try = 0;
				Begin(s_level);
				return;
			}
			if (s_near && !s_again)
			{
				s_again = true;
				Begin(s_level);
				return;
			}
			s_again = false;
			// Holds on this moment: the next one with the same settings.
			if (ok && ++s_moment < s_moments.size())
			{
				Begin(s_level);
				return;
			}
			s_moment = 0;
			const auto blur = [&](bool drop) {
				const int mid = (s_blur_lo + s_blur_hi) / 2;
				if (s_blur_lo >= s_blur_hi)
					Finish({kScales[s_blur_hi], drop}, true);
				else
					Begin({kScales[mid], drop});
			};
			switch (s_search)
			{
				case Search::LowestAlone: // is a coarser picture enough at all?
					if (ok)
					{
						s_search = Search::Blur;
						s_blur_lo = 0;
						s_blur_hi = kLowest;
						blur(false);
					}
					else
					{
						s_search = Search::DropAlone;
						Begin({1.0f, true});
					}
					break;
				case Search::DropAlone:
					if (ok)
						Finish({1.0f, true}, true);
					else if (s_gpu_ms > 0.0 && s_gpu_ms < FrameMs() * 1.05)
						Finish({1.0f, true}, false); // every other frame gives the GPU nearly two: the CPU is what is slow, a coarser picture would be for nothing
					else
					{
						s_search = Search::DropBlur;
						s_blur_lo = 1;
						s_blur_hi = kLowest;
						Begin({kScales[kLowest], true});
					}
					break;
				case Search::Blur:
				case Search::DropBlur:
				{
					const bool drop = s_search == Search::DropBlur;
					if (drop && !ok && s_level.scale == kScales[kLowest])
					{
						Finish(s_level, false);
						break;
					}
					const int at = static_cast<int>(std::find(std::begin(kScales), std::end(kScales), s_level.scale) - std::begin(kScales));
					if (ok)
						s_blur_hi = at;
					else
						s_blur_lo = at + 1;
					blur(drop);
					break;
				}
			}
		}

		void Start()
		{
			if (std::exchange(s_boot, false))
			{
				Level level = {1.0f, true};
				const bool chosen = LoadChoice(level);
				Console.WriteLn(fmt::format("POTATO game starts, {} scale {} drop {}", chosen ? "chosen before:" : "nothing chosen yet:", level.scale, level.drop));
				if (!chosen)
					Say(TRANSLATE_STR("PotatoMode", "Potato mode: turn it off and on again in a heavy place to set it up for this game."), 8.0f);
				PlayWith(level);
				return;
			}
			if (Achievements::IsHardcoreModeActive()) // no states there, so nothing to measure with
			{
				Say(TRANSLATE_STR("PotatoMode", "Not available in hardcore mode."), 6.0f);
				s_phase = Phase::Off;
				return;
			}
			if (MemcardBusy::IsBusy())
				return; // the game is saving: at a later vsync
			s_here = Take(0.0, true);
			if (!s_here || s_here->state.empty())
			{
				s_here.reset();
				s_phase = Phase::Play;
				return;
			}
			for (const std::unique_ptr<Moment>& m : s_moments)
				Settle(*m);
			std::erase_if(s_moments, [](const std::unique_ptr<Moment>& m) { return m->state.empty(); });
			if (s_moments.empty())
			{
				s_moments.push_back(std::make_unique<Moment>());
				s_moments[0]->state = s_here->state;
				s_moments[0]->packed = true;
			}
			std::sort(s_moments.begin(), s_moments.end(), [](const auto& a, const auto& b) { return a->cost > b->cost; }); // the worst first
			s_moment = 0;
			s_try = 0;
			s_first = true;
			s_search = Search::LowestAlone;
			s_phase = Phase::Trial;
			SPU2::SetOutputMuted(true);
			s_setting_up.store(true, std::memory_order_relaxed);
			Begin({kScales[kLowest], false});
		}

		// A second in a row under the full speed: its state is kept if it is among the worst.
		void Watch()
		{
			if (VMManager::GetLimiterMode() != LimiterModeType::Nominal)
			{
				s_ring_n = 0;
				return;
			}
			const double now = s_timer.GetTimeMilliseconds();
			const double before = s_ring[s_ring_n % 60];
			s_ring[s_ring_n % 60] = now;
			if (++s_ring_n <= 60 || s_since_taken.GetTimeSeconds() < 20.0)
				return;
			const double cost = (now - before) / 60.0 / FrameMs();
			if (MemcardBusy::IsBusy())
				return;
			if (cost < 1.03 || cost > 4.0) // (past that it is a pause of the app, not the game)
				return;
			size_t at = s_moments.size();
			if (at >= kMoments)
			{
				at = std::min_element(s_moments.begin(), s_moments.end(), [](const auto& a, const auto& b) { return a->cost < b->cost; }) - s_moments.begin();
				if (s_moments[at]->cost >= cost || !s_moments[at]->packed.load(std::memory_order_acquire))
					return;
				Settle(*s_moments[at]);
			}
			std::unique_ptr<Moment> m = Take(cost, false);
			s_since_taken.Reset();
			s_ring_n = 0;
			if (!m)
				return;
			Console.WriteLn(fmt::format("POTATO slow place kept: {:.0f}% of the time a frame has", cost * 100.0));
			if (at < s_moments.size())
				s_moments[at] = std::move(m);
			else
				s_moments.push_back(std::move(m));
		}
	} // namespace

	bool IsOn()
	{
		return s_on.load(std::memory_order_relaxed);
	}

	bool IsSettingUp()
	{
		return s_setting_up.load(std::memory_order_relaxed);
	}

	void Force(bool on)
	{
		s_forced = on;
	}

	static void SetEnabled(bool enabled)
	{
		s_enabled = enabled;
		s_on.store(enabled, std::memory_order_relaxed);
		if (enabled)
		{
			s_phase = Phase::Start;
			return;
		}
		const bool trial = s_phase == Phase::Trial;
		s_phase = Phase::Off;
		s_setting_up.store(false, std::memory_order_relaxed);
		if (!VMManager::HasValidVM())
			return;
		Put({1.0f, false});
		if (trial)
		{
			SPU2::SetOutputMuted(false);
			VMManager::SetLimiterMode(LimiterModeType::Nominal);
			if (s_here)
				GoTo(*s_here);
		}
		s_here.reset();
	}

	void OverrideConfig()
	{
		s_wanted = Host::GetBoolSettingValue("EmuCore", "PotatoMode", false);
		if (s_enabled && (s_phase == Phase::Trial || s_phase == Phase::Play))
			EmuConfig.GS.UpscaleMultiplier = std::min(EmuConfig.GS.UpscaleMultiplier, s_level.scale);
	}

	void OnGameChanged()
	{
		for (const std::unique_ptr<Moment>& m : s_moments)
			Settle(*m);
		s_moments.clear();
		s_here.reset();
		if (s_setting_up.exchange(false))
		{
			SPU2::SetOutputMuted(false);
			VMManager::SetLimiterMode(LimiterModeType::Nominal);
		}
		s_boot = true;
		if (s_enabled)
			s_phase = Phase::Start;
	}

	void OnVSync()
	{
		const bool on = s_wanted || s_forced;
		if (on != s_enabled) [[unlikely]]
			SetEnabled(on);
		if (!on) [[likely]]
		{
			s_boot = false;
			return;
		}
		switch (s_phase)
		{
			case Phase::Start:
				Start();
				break;
			case Phase::Trial:
				if (s_frame == 0)
					s_timer.Reset();
				s_at[s_frame] = s_timer.GetTimeMilliseconds();
				if (s_frame == kWarm)
				{
					s_frames0 = g_drop_frames.load();
					s_dropped0 = g_drop_dropped.load();
				}
				if (s_frame++ == kWarm + kTimed)
					Next(Holds());
				break;
			case Phase::Play:
				Watch();
				break;
			case Phase::Off:
				break;
		}
	}
} // namespace PotatoMode
