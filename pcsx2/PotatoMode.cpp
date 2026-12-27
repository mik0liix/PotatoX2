// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "PotatoMode.h"

#include "Achievements.h"
#include "Config.h"
#include "GS/Renderers/HW/GSFiller.h"
#include "Host.h"
#include "IopThread/IopThreadVm.h"
#include "MTGS.h"
#include "MTVU.h"
#include "Memory.h"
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
#include <cmath>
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
extern int g_ee_taken; // Counters.cpp
extern u32 g_vu1_programs; // MTVU.cpp
extern std::atomic<u32> g_every_particle; // MTVU.cpp

namespace PotatoMode
{
	void (*g_on_setup)(int what) = nullptr;

	namespace
	{
		struct Level
		{
			float scale; // of the PS2's own resolution, times 64 a whole number: games draw in strips of 64 pixels
			bool drop; // help when the game is late: fewer frames of its own (s_paces), else late frames are not drawn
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
		// The mildest that holds is taken. Fewer frames come before a coarser picture than 75%: they spare the GPU as much, and
		// what a coarse picture has lost (a thin sword is there or it is not) nothing brings back.
		constexpr Level kSteps[] = {{1.0f, false}, {0.75f, false}, {1.0f, true}, {0.75f, true}, {0.625f, true}, {0.5f, true}};
		constexpr int kStepCount = static_cast<int>(std::size(kSteps));
		constexpr size_t kMoments = 5;
		constexpr int kWarm = 40, kTimed = 120, kWindow = 15;
		constexpr int kSettle = 240; // vsyncs at most that a trial waits for the pace to find what it has to take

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
		bool s_fillers = false; // EmuCore/PotatoFiller
		int s_fillers_forced = -1;
		std::atomic<bool> s_setting_up{false};
		bool s_known = false; // the settings for this game are chosen
		bool s_boot = true; // no vsync of this game yet: what was chosen for it before is used, there is nothing to measure
		Phase s_phase = Phase::Off;
		Level s_level = {1.0f, false};
		std::vector<std::unique_ptr<Moment>> s_moments;

		// The setup
		std::unique_ptr<Moment> s_here;
		size_t s_moment = 0; // the one being played
		int s_try = 0;
		int s_frame = 0;
		int s_settling = 0;
		bool s_again = false; // the trial that ran was the second look at settings that nearly held
		bool s_near = false; // the one that ended missed by little
		bool s_first = false; // the first run only fills the caches and is not judged
		bool s_refill = false; // VU1's programs were just compiled anew (OverrideConfig): that run is not judged either
		double s_gpu_ms = 0.0; // of a frame in the trial that ended, 0 when the device does not tell
		int s_step = 0; // of kSteps, the one tried
		double s_at[kWarm + kTimed + 1];
		Common::Timer s_timer;
		u32 s_frames0, s_dropped0;

		// The game's own frame rate. Many games measure the time a frame took and move that far, as they had to on a PS2 that
		// was too slow for a scene. Such a game is given less of the EE's time while it is late: it computes fewer frames,
		// all of them seen, instead of frames thrown away after the EE has done its share. A game that moves one fixed step a
		// frame would run in slow motion, so the setup asks the game (Clock). GoW2, RG405M held to 1.23 GHz, 6 runs each:
		// skipping 33 of 60 frames seen, the EE 14.2 ms a vsync, slowest quarter second 83% speed; pacing 36, 9.5 ms, 93%.
		constexpr int kTake = 65, kTakeMost = 70, kTakeLeast = 45; // percent; under the least nothing changes
		constexpr int kRest = 120, kRestMost = 1200; // vsyncs without a late one before time is given back
		// Where the drawing is slow and the EE has little to do, what is left to it is enough for nearly every frame, and the
		// game stays late (GoW2 in play: 39 frames at 43 of 60 vsyncs for a minute). There the most that is taken goes up until
		// the frames do get fewer. It comes down when they are too few, and then stays down for a while: no swinging to and fro.
		// With the most held at 46 to bring this about: 42.5 vsyncs without, 54.8 with, settled after two steps.
		constexpr int kTakeEver = 88, kTakeStep = 3;
		constexpr int kLook = 40; // vsyncs: the frame rate is counted anew every half second
		constexpr float kManyFrames = 0.7f, kFewFrames = 0.45f; // of the vsyncs
		constexpr int kNoRise = 600; // vsyncs after a step down
		int s_most = kTakeMost, s_look = 0, s_no_rise = 0;
		bool s_paces = false; // this game knows how
		bool s_pacing = false;
		int s_hold = 0, s_rest = kRest, s_given_back = 0;
		int s_late_run = 0; // vsyncs late one after another

		void Pace(bool on, int taken)
		{
			s_pacing = on;
			g_ee_taken = on ? taken : 0;
			s_hold = 0;
			s_rest = kRest;
			s_given_back = kRest;
			s_late_run = 0;
			s_most = kTakeMost;
			s_look = s_no_rise = 0;
		}

		// How far the game's own time gets: words of its memory with a float that grew evenly over an untouched run.
		struct Clock
		{
			struct Word
			{
				u32 at;
				float from, all;
			};
			std::vector<float> seen[2];
			std::vector<Word> words;
			u32 programs0 = 0, programs = 0;

			static const float* Now() { return reinterpret_cast<const float*>(eeMem->Main); }

			void Look(int n) { seen[n].assign(Now(), Now() + Ps2MemSize::MainRam / 4); }

			void Learn()
			{
				words.clear();
				const float* const now = Now();
				for (u32 i = 0; i < seen[0].size(); i++)
				{
					const float a = seen[0][i], b = seen[1][i], c = now[i], all = c - a;
					if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || std::abs(c) > 1e6f || std::abs(all) < 1e-2f || std::abs(all) > 1e5f)
						continue;
					if (std::abs((b - a) - all * 0.5f) <= std::abs(all) * 0.02f)
						words.push_back({i, a, all});
				}
				for (std::vector<float>& s : seen)
					std::vector<float>().swap(s);
			}

			// 1: as far as in the untouched run
			double Read(size_t* count) const
			{
				std::vector<float> got;
				for (const Word& w : words)
				{
					const float r = (Now()[w.at] - w.from) / w.all;
					if (r > -1.0f && r < 3.0f)
						got.push_back(r);
				}
				*count = got.size();
				if (got.empty())
					return 0.0;
				std::nth_element(got.begin(), got.begin() + got.size() / 2, got.end());
				return got[got.size() / 2];
			}
		} s_clock;
		bool s_ask = false; // the run that is on asks the game whether it knows how
		int s_ask_take = 0; // with so much of the EE's time taken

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
			g_drop_level.store(level.drop && !s_paces ? 3 : 0, std::memory_order_relaxed);
			Pace(level.drop && s_paces, kTake);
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

		void Tell(int what)
		{
			if (g_on_setup)
				g_on_setup(what);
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
			ini.SetBoolValue(serial.c_str(), "FewerFrames", s_paces);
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
			ini.GetBoolValue(serial.c_str(), "FewerFrames", &s_paces);
			// Only a step of ours: the file can be edited by hand.
			return std::find(std::begin(kScales), std::end(kScales), level.scale) != std::end(kScales);
		}

		void PlayWith(Level level)
		{
			Put(level);
			g_drop_level.store(s_paces ? 0 : 3, std::memory_order_relaxed); // in play a late game is helped whatever was chosen
			Pace(s_paces, 0);
			s_phase = Phase::Play;
			s_ring_n = 0;
			s_since_taken.Reset();
		}

		bool Begin(Level level)
		{
			Put(level);
			// Without dropped frames the time a frame takes is the measure, so the game runs free; with them, whether it keeps up.
			VMManager::SetLimiterMode(level.drop ? LimiterModeType::Nominal : LimiterModeType::Unlimited);
			s_frame = s_settling = 0;
			s_try++;
			Say(fmt::format(TRANSLATE_FS("PotatoMode", "Setting up for this device... {}"), s_try), 10.0f);
			Tell(s_try);
			return GoTo(*s_moments[s_moment]);
		}

		void Finish(Level level, bool holds)
		{
			PlayWith(level);
			SaveChoice(level);
			s_known = true;
			VMManager::SetLimiterMode(LimiterModeType::Nominal);
			if (s_here)
				GoTo(*s_here);
			s_here.reset();
			SPU2::SetOutputMuted(false);
			s_setting_up.store(false, std::memory_order_relaxed);
			s_ring_n = 0;
			Console.WriteLn(fmt::format("POTATO done: scale {} drop {} paces {} holds {} after {} trials on {} moments", level.scale, level.drop, s_paces, holds, s_try, s_moments.size()));
			// Whether the device is enough is not said: the mode promises its best, not a number.
			Say(fmt::format(TRANSLATE_FS("PotatoMode", "Ready: picture {}%{}"), static_cast<int>(level.scale * 100.0f), level.drop ? (s_paces ? TRANSLATE_STR("PotatoMode", ", fewer frames when late") : TRANSLATE_STR("PotatoMode", ", late frames skipped")) : ""),
				6.0f);
			Tell(kSetupReady);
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

		void Ask(int take)
		{
			s_try = 0;
			s_ask = true;
			s_ask_take = take;
			if (Begin(s_level))
				Pace(true, take);
			s_pacing = false; // not by the limiter: as much all the way
		}

		void Next(bool ok)
		{
			if (std::exchange(s_first, false))
			{
				// The untouched run is known: the same again with less of the EE's time.
				Ask(kTake);
				return;
			}
			if (std::exchange(s_ask, false))
			{
				size_t count = 0;
				const double got = s_clock.Read(&count);
				const double frames = s_clock.programs ? static_cast<double>(g_vu1_programs - s_clock.programs0) / s_clock.programs : 1.0;
				// As far as untouched, but with nearly all of the frames: what was left was enough for them, and that says nothing.
				if (count >= 20 && got >= 0.9 && frames > 0.85 && s_ask_take < kTakeEver)
				{
					Console.WriteLn(fmt::format("POTATO {}% taken still leaves {:.2f} of the frames: asked again", s_ask_take, frames));
					Ask(std::min(s_ask_take + 12, kTakeEver));
					return;
				}
				s_paces = count >= 20 && got >= 0.9 && frames <= 0.85;
				Console.WriteLn(fmt::format("POTATO the game's clock: {:.3f} of the way ({} words) with {:.2f} of the frames -> {}", got, count, frames,
					s_paces ? "it can make fewer" : "late ones are skipped"));
				s_clock = {};
				s_try = 0;
				s_near = false;
				Begin(s_level);
				return;
			}
			if (std::exchange(s_refill, false))
			{
				s_try--;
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
			if (ok)
			{
				Finish(s_level, true);
				return;
			}
			// The GPU had time to spare: the CPU is what is slow, and a coarser picture would be for nothing.
			const bool gpu_waits = s_gpu_ms > 0.0 && s_gpu_ms < FrameMs() * (s_level.drop ? 1.05 : 0.95);
			do
				s_step++;
			while (gpu_waits && s_step < kStepCount && kSteps[s_step].scale < s_level.scale);
			if (gpu_waits && s_step < kStepCount && s_level.drop) // (only coarser ones are left, or as coarse)
				s_step = kStepCount;
			if (s_step < kStepCount)
			{
				s_refill = kSteps[s_step].drop != s_level.drop;
				Begin(kSteps[s_step]);
			}
			else
				Finish(s_level, false);
		}

		void Start()
		{
			if (std::exchange(s_boot, false))
			{
				Level level = {1.0f, true};
				const bool chosen = s_known = LoadChoice(level);
				Console.WriteLn(fmt::format("POTATO game starts, {} scale {} drop {} paces {}", chosen ? "chosen before:" : "nothing chosen yet:", level.scale, level.drop, s_paces));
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
			s_ask = false;
			s_paces = false;
			s_clock = {};
			s_step = 0;
			s_refill = false;
			s_phase = Phase::Trial;
			SPU2::SetOutputMuted(true);
			s_setting_up.store(true, std::memory_order_relaxed);
			Begin(kSteps[0]);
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

	bool IsPacing()
	{
		return s_pacing;
	}

	void OnLimiter(float late)
	{
		if (!s_pacing)
			return;
		// Late: at once as much as halves the frames. Given back slowly, and after longer each time it proves too early, so
		// that a heavy fight stays even and a light place gets all its frames.
		// A single vsync a little late is nothing, the pictures that wait for the screen cover it.
		const bool giving_back = g_ee_taken > 0 && s_hold == 0;
		s_late_run = late > 0.0f ? s_late_run + 1 : 0;
		s_look = std::min(s_look + 1, kLook);
		s_no_rise = std::max(s_no_rise - 1, 0);
		if (s_look == kLook && g_ee_taken >= kTakeMost)
		{
			const float vsyncs = PerformanceMetrics::GetFPS(), frames = PerformanceMetrics::GetInternalFPS();
			const int most = s_most;
			if (late > 0.5f && s_no_rise == 0 && frames > vsyncs * kManyFrames)
				s_most = std::min(s_most + kTakeStep, kTakeEver);
			else if (s_most > kTakeMost && frames < vsyncs * kFewFrames)
			{
				s_most = std::max(s_most - kTakeStep, kTakeMost);
				s_no_rise = kNoRise;
			}
			if (s_most != most)
			{
				g_ee_taken = s_most;
				s_look = 0;
			}
		}
		if (late > 0.5f || s_late_run >= 6)
		{
			s_late_run = 0;
			if (giving_back || (g_ee_taken == 0 && s_given_back < kRest))
				s_rest = std::min(s_rest * 2, kRestMost);
			else if (g_ee_taken == 0)
				s_rest = kRest;
			g_ee_taken = g_ee_taken < kTake ? kTake : std::min(g_ee_taken + 1, s_most);
			s_hold = s_rest;
		}
		else if (s_hold > 0)
			s_hold--;
		else if (g_ee_taken == 0)
			s_given_back = std::min(s_given_back + 1, kRest);
		else if (late < -0.3f && --g_ee_taken < kTakeLeast)
		{
			g_ee_taken = 0;
			s_given_back = 0;
			s_most = kTakeMost;
		}
	}

	void ForceFillers(int on) { s_fillers_forced = on; }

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
		s_paces = s_ask = false;
		s_clock = {};
		Pace(false, 0);
		if (!VMManager::HasValidVM())
			return;
		Put({1.0f, false});
		if (trial)
		{
			Tell(kSetupStopped);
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
		s_fillers = Host::GetBoolSettingValue("EmuCore", "PotatoFiller", false);
		const bool runs = s_enabled && (s_phase == Phase::Trial || s_phase == Phase::Play);
		if (runs)
			EmuConfig.GS.UpscaleMultiplier = std::min(EmuConfig.GS.UpscaleMultiplier, s_level.scale);

		// Where the game cannot have all its frames, VU1 does less for each. GoW2, RG405M held to 1.23 GHz: every second
		// particle -2.5% of a frame (7 rounds), VU results that overflow left as they are -1.1% (3 of 3 pairs). The EE's
		// arithmetic stays exact: the game's logic runs on it.
		const bool less = runs && s_level.drop;
		g_every_particle.store(less ? 2 : 0, std::memory_order_relaxed);
		if (less)
		{
			EmuConfig.Cpu.Recompiler.vu0Overflow = EmuConfig.Cpu.Recompiler.vu1Overflow = false;
			// The EE may be one frame further ahead of the GS, so a burst of drawing holds it up less: -2.3% (7 rounds).
			// Costs up to a frame of input lag, only while the GS is behind.
			EmuConfig.GS.VsyncQueueSize = std::max(EmuConfig.GS.VsyncQueueSize, 3);
		}
	}

	void OnGameChanged()
	{
		for (const std::unique_ptr<Moment>& m : s_moments)
			Settle(*m);
		s_moments.clear();
		s_here.reset();
		s_paces = s_ask = false;
		s_clock = {};
		Pace(false, 0);
		if (s_setting_up.exchange(false))
		{
			Tell(kSetupStopped);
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
		// In the trials too: what the fillers cost belongs to what the settings must hold.
		// Only where the game makes fewer frames by itself. One that cannot keeps its even step, there is no gap to fill, and a
		// filler breaks the rhythm: Dragon Ball Sparking Meteor, 30 a second, pictures standing 2 vsyncs 44% with, 71% without.
		const bool fillers = s_fillers_forced >= 0 ? s_fillers_forced != 0 : on && s_fillers && s_paces && (s_phase == Phase::Trial || s_phase == Phase::Play);
		if (fillers != (GSFiller::g_at.load(std::memory_order_relaxed) != 0)) [[unlikely]]
			GSFiller::g_at.store(fillers, std::memory_order_relaxed);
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
				if (s_frame == kWarm && s_pacing && s_look < kLook && s_settling++ < kSettle)
					break; // judged as the game will run in play, not on the way there
				s_at[s_frame] = s_timer.GetTimeMilliseconds();
				if (s_frame == kWarm)
				{
					s_frames0 = g_drop_frames.load();
					s_dropped0 = g_drop_dropped.load();
				}
				if (s_first || s_ask)
				{
					if (s_frame == kWarm)
						s_clock.programs0 = g_vu1_programs;
					if (s_first && (s_frame == kWarm || s_frame == kWarm + kTimed / 2))
						s_clock.Look(s_frame == kWarm ? 0 : 1);
					if (s_first && s_frame == kWarm + kTimed)
					{
						s_clock.programs = g_vu1_programs - s_clock.programs0;
						s_clock.Learn();
					}
				}
				if (s_frame++ == kWarm + kTimed)
					Next(Holds());
				break;
			case Phase::Play:
				// Keeping a slow place stops the game for 0.2-0.4 s, in the very fight that is slow. It only serves the choice, so
				// it ends with it; a setup started again judges by the place it is started in.
				if (!s_known)
					Watch();
				break;
			case Phase::Off:
				break;
		}
	}
} // namespace PotatoMode
