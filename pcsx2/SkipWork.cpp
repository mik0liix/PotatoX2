// SPDX-FileCopyrightText: 2026 ARMSX2 contributors
// SPDX-License-Identifier: GPL-3.0+

#include "SkipWork.h"

#include "Memory.h"
#include "R5900.h"
#include "VMManager.h"

#include "common/Console.h"

#include "fmt/format.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <span>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

extern std::atomic<int> g_drop_level; // GS.cpp
extern std::atomic<u32> g_drop_frames, g_drop_dropped; // MTGS.cpp

// Every call of a function that only prepares drawing is led through a stub, which returns 0 at once while the picture is one to
// leave out and goes on to the function otherwise. The game prepares a picture while the one before it is drawn, so which of
// them it is is settled where it begins one (`begin`): a stub there takes the wish over, and what it took says afterwards
// whether that picture exists. Which functions these are was found by hand: the game's own variables and
// the frames shown are the same without them. The stubs stay in a savestate: a call that was in one goes on.
namespace
{
	struct Game
	{
		const char* serial;
		u32 crc;
		u32 begin; // called once a picture, before the others
		std::span<const u32> functions;
	};

	constexpr u32 STUBS = 0x000FE000; // below the game's program, in memory it does not use
	constexpr u32 STUB_BYTES = 0x40;
	constexpr u32 BEGUN = 0x000FC034; // not 0: a picture was begun since it was last asked
	constexpr u32 WISH = 0x000FC038;
	constexpr u32 FLAG = 0x000FC03C; // on another page: a write beside code has it compiled again
	constexpr u32 CODE_FROM = 0x00100000, CODE_TO = 0x00400000;

	// Dragon Ball Z Sparking! Meteor: 47% of the EE's work in a fight. 2473c8 is not among them: it draws what the next frame
	// takes up again, and without it the picture gets darker.
	constexpr u32 DBZ_METEOR[] = {0x115950, 0x12ccc8, 0x115de0, 0x102708, 0x10ff40, 0x258eb8};
	const Game GAMES[] = {{"SLPS-25815", 0xF28D21F1, 0x12b7f0, DBZ_METEOR}};

	struct Site
	{
		u32 at, original, led;
	};
	std::vector<Site> s_sites;
	const Game* s_game = nullptr;
	u32 s_crc = 0;
	bool s_on = false;

	constexpr u32 Jal(u32 to) { return 0x0c000000 | (to >> 2); }
	u32& Word(u32 at) { return *reinterpret_cast<u32*>(eeMem->Main + at); }

	// debug.armsx2.skipwork / DEBUG_ARMSX2_SKIPWORK: 0 off. For measuring, all of them tell the speed: 1, 2 every other
	// frame is dropped, 3 too but the game does its work, 4 none is dropped; 10 more: without the speed limit.
	int Switch()
	{
		static const int value = [] {
			const char* e = std::getenv("DEBUG_ARMSX2_SKIPWORK");
			int v = e && *e ? std::atoi(e) : -1;
#ifdef __ANDROID__
			char p[PROP_VALUE_MAX] = {};
			if (__system_property_get("debug.armsx2.skipwork", p) > 0)
				v = std::atoi(p);
#endif
			return v;
		}();
		return value;
	}

	void Say()
	{
		static u32 n = 0, frames = 0, dropped = 0;
		static auto t0 = std::chrono::steady_clock::now();
		if (++n % 180 != 0)
			return;
		const auto t = std::chrono::steady_clock::now();
		const u32 f = g_drop_frames.load(std::memory_order_relaxed), d = g_drop_dropped.load(std::memory_order_relaxed);
		Console.WriteLn(fmt::format("SKIPWORK speed {:.1f}% frames {} dropped {} level {} on {}", 18000.0 / std::chrono::duration<double>(t - t0).count() / 59.94,
			f - frames, d - dropped, g_drop_level.load(std::memory_order_relaxed), s_on));
		t0 = t;
		frames = f;
		dropped = d;
	}

	void Put(bool led)
	{
		for (const Site& s : s_sites)
		{
			const u32 from = led ? s.original : s.led;
			if (Word(s.at) != from)
				continue; // a state was loaded, or the game put something else there
			Word(s.at) = led ? s.led : s.original;
			Cpu->Clear(s.at, 1);
		}
	}

	void WriteStub(u32 at, std::span<const u32> code)
	{
		if (std::equal(code.begin(), code.end(), &Word(at)))
			return;
		std::copy(code.begin(), code.end(), &Word(at));
		Cpu->Clear(at, static_cast<u32>(code.size()));
	}

	u32 BeginStub() { return STUBS + static_cast<u32>(s_game->functions.size()) * STUB_BYTES; }

	void WriteStubs()
	{
		// lui t8; lw t9, WISH; sw t9, FLAG; sw t8, BEGUN; j begin; nop
		const u32 begin[] = {0x3c180000 | ((FLAG + 0x8000) >> 16), 0x8f190000 | (WISH & 0xffff), 0xaf190000 | (FLAG & 0xffff),
			0xaf180000 | (BEGUN & 0xffff), 0x08000000 | (s_game->begin >> 2), 0};
		WriteStub(BeginStub(), begin);
		u32 at = STUBS;
		for (const u32 function : s_game->functions)
		{
			// lui t8; lw t9, FLAG; bnez t9 to the jr; nop; j function; nop; jr ra; v0 = 0
			const u32 code[] = {0x3c180000 | ((FLAG + 0x8000) >> 16), 0x8f190000 | (FLAG & 0xffff), 0x17200003, 0, 0x08000000 | (function >> 2),
				0, 0x03e00008, 0x00001025};
			WriteStub(at, code);
			at += STUB_BYTES;
		}
	}

	// A part of the game's code each vsync, round and round: code is loaded while the game runs, and by a savestate.
	void FindSites()
	{
		constexpr u32 PART = 0x10000;
		static u32 s_at = CODE_FROM;
		const size_t before = s_sites.size();
		for (u32 a = s_at; a < s_at + PART; a += 4)
		{
			const u32 code = Word(a);
			if ((code >> 26) != 3)
				continue;
			const auto add = [&](u32 function, u32 stub) {
				// (Led already: in a state that was written so.)
				if ((code == Jal(function) || code == Jal(stub)) && std::none_of(s_sites.begin(), s_sites.end(), [a](const Site& s) { return s.at == a; }))
					s_sites.push_back({a, Jal(function), Jal(stub)});
			};
			add(s_game->begin, BeginStub());
			for (size_t i = 0; i < s_game->functions.size(); i++)
				add(s_game->functions[i], STUBS + static_cast<u32>(i) * STUB_BYTES);
		}
		s_at = s_at + PART < CODE_TO ? s_at + PART : CODE_FROM;
		if (s_sites.size() != before)
			Console.WriteLn(fmt::format("POTATO the game leaves out the work of dropped frames: {} calls", s_sites.size()));
	}
} // namespace

void SkipWork::OnVSync()
{
	if (const u32 crc = VMManager::GetCurrentCRC(); crc != s_crc)
	{
		s_crc = crc;
		s_game = nullptr;
		s_sites.clear();
		s_on = false;
		const std::string serial = VMManager::GetDiscSerial();
		for (const Game& g : GAMES)
		{
			if (g.crc == crc && serial == g.serial)
				s_game = &g;
		}
	}
	const int measure = Switch() > 0 ? Switch() % 10 : 0;
	static u32 s_vsyncs = 0;
	if (measure > 1 && ++s_vsyncs > 360) // (the state the app opens with is in by then)
		g_drop_level.store(measure == 4 ? 0 : 2, std::memory_order_relaxed);
	if (Switch() > 10)
		VMManager::SetLimiterMode(LimiterModeType::Unlimited);
	if (measure > 0)
		Say();
	if (!s_game || Switch() == 0 || measure == 3)
		return;

	const bool on = g_drop_level.load(std::memory_order_relaxed) > 1;
	if (on)
	{
		// All of it each vsync, and only what is not as it should be is written: a loaded state brings the game's own code back.
		FindSites();
		if (s_sites.empty())
			return;
		WriteStubs();
		Put(true);
	}
	else if (s_on)
	{
		Word(WISH) = Word(FLAG) = Word(BEGUN) = 0;
		Put(false);
	}
	s_on = on;
}

bool SkipWork::WasLeftOut()
{
	if (!s_on)
		return false;
	// Where the game begins no pictures (it loads, a film, another screen) the last answer must not stand: nothing would be shown.
	static u32 s_idle = 0;
	s_idle = Word(BEGUN) != 0 ? 0 : s_idle + 1;
	Word(BEGUN) = 0;
	if (s_idle >= 3)
		Word(FLAG) = 0;
	return Word(FLAG) != 0;
}

void SkipWork::LeaveOutNext(bool leave_out)
{
	if (s_on)
		Word(WISH) = leave_out;
}

bool SkipWork::IsOn()
{
	return s_on;
}

SkipWork::Original::Original()
{
	if (s_on)
		Put(false);
}

SkipWork::Original::~Original()
{
	if (s_on)
		Put(true);
}
