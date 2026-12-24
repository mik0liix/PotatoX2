// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

// Runs VU1 programs that interpret a list as programs specialised on that list (VuAotSpec.h). Included by
// microVU-arm64.cpp.
//
// recMicroVU1::Execute asks mVUspecFind for a specialised program before each run from a fresh start address. One
// stands for the original when the 256-byte blocks of program memory it was made from hold the same content
// (mVUblkId), TOP and ITOP are the same, and the list's words and the registers that bound its stores are too. It then
// runs as a program of its own: the start address' quick slot holds it for the run, and wherever code may be compiled
// (mVUexecute's slow path) the VU's program memory pointer names its image.
//
// New ones are made on a worker thread of their own from a copy of the VU's state. The program that keeps running
// without one is what asks for it, so the lists met most often come first; a program that is no interpreter is asked
// about three times and left alone.

namespace
{
	struct VuSpecialised
	{
		vuaot::Spec spec;
		std::array<u32, 64> ids{}; // mVUblkId of the blocks in spec.code
		microProgram* prog = nullptr;
		u64 checkedGen = 0; // microMemWriteGen `codeSame` was found at
		bool codeSame = false;
		u32 used = 0; // VuSpecSite::runs when it ran last
	};
	struct VuSpecCount // of one original program
	{
		const microProgram* prog;
		u32 seen = 0, next = 32, declined = 0;
		bool made = false, off = false;
	};
	struct VuSpecSite // a start address while its block holds one content
	{
		std::vector<std::unique_ptr<VuSpecialised>> made; // the ones that hit move forward
		std::vector<VuSpecCount> counts;
		const microProgram* last = nullptr; // what ran here last: the guess at what runs next
		bool busy = false;
		u32 runs = 0;
	};
	struct VuSpecJob final : vuaot::bg::Job
	{
		std::vector<u8> micro, mem;
		std::array<u16, 16> vi;
		std::array<u32, 64> ids;
		u32 pc, top, itop;
		u64 gen, site;
		const microProgram* prog;
		vuaot::Spec out;
		std::string why;
		bool ok = false;
		void Run() override { ok = vuaot::Specialise(micro.data(), mem.data(), vi.data(), pc, top, itop, out, &why); }
	};
	struct VuSpecState
	{
		std::unordered_map<u64, VuSpecSite> sites;
		std::array<std::pair<u32, VuSpecSite*>, 2048> near{}; // per start address: the site found last
		std::unique_ptr<vuaot::bg::Worker> worker;
		VuSpecialised* running = nullptr;
		VuSpecSite* site = nullptr; // of the run under way, when it runs the original
		u64 gen = 1; // a reset frees every program
		u32 epoch = 0;
		bool drop = false;
	};
	VuSpecState s_vuSpec;
} // namespace

std::atomic<u32> g_vuSpecRuns{0}, g_vuSpecMade{0}, g_vuSpecMissed{0};
static constexpr size_t kMaxVuSpecs = 96; // of one start address; then a new one takes the place of one not met for kVuSpecIdle runs
static constexpr u32 kVuSpecIdle = 4096;

// DEBUG_ARMSX2_VUSPEC / debug.armsx2.vuspec 0: off. 2 (tests): made at once, on the spot, and without MTVU too.
static int mVUspecMode()
{
	static const int mode = [] {
		if (const char* e = std::getenv("DEBUG_ARMSX2_VUSPEC"))
			return std::atoi(e);
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.vuspec", v) > 0)
			return std::atoi(v);
#endif
		return 1;
	}();
	return mode;
}

static void mVUspecReset()
{
	s_vuSpec.gen++;
	s_vuSpec.drop = true; // (at the next run: this may be the exit of one)
}

static void mVUspecClose()
{
	s_vuSpec.worker.reset();
	s_vuSpec.sites.clear();
	s_vuSpec.near.fill({});
	s_vuSpec.running = nullptr;
	s_vuSpec.site = nullptr;
	s_vuSpec.gen++;
}

static VuSpecCount& mVUspecCount(VuSpecSite& site, const microProgram* prog)
{
	for (VuSpecCount& c : site.counts)
		if (c.prog == prog)
			return c;
	return site.counts.emplace_back(VuSpecCount{prog});
}

static void mVUspecTake(const VuSpecJob& done, vuaot::Spec&& spec)
{
	if (done.gen != s_vuSpec.gen)
		return;
	const auto it = s_vuSpec.sites.find(done.site);
	if (it == s_vuSpec.sites.end())
		return;
	it->second.busy = false;
	VuSpecCount& c = mVUspecCount(it->second, done.prog);
	if (!done.ok)
	{
		c.next = c.seen + 32;
		c.off = ++c.declined >= (c.made ? 16u : 3u);
		DevCon.WriteLn(Color_StrongBlue, "vu-aot: program at 0x%04x not specialised: %s", done.pc, done.why.c_str());
		return;
	}
	c.made = true;
	c.next = c.seen + 8;
	auto s = std::make_unique<VuSpecialised>();
	s->spec = std::move(spec);
	s->ids = done.ids;
	g_vuSpecMade.fetch_add(1, std::memory_order_relaxed);
	DevCon.WriteLn(Color_StrongBlue, "vu-aot: program at 0x%04x specialised on its list: %u slots, %u of them work, %u jumps gone, %zu words of list",
		done.pc, s->spec.slots, s->spec.work, s->spec.jumps, s->spec.cells.size());
	s->used = it->second.runs;
	auto& made = it->second.made;
	if (made.size() < kMaxVuSpecs)
	{
		made.push_back(std::move(s));
		return;
	}
	// (its microProgram stays until the next reset, and serves again if the same program is made again)
	const auto idle = std::max_element(made.begin(), made.end(),
		[&](const auto& a, const auto& b) { return it->second.runs - a->used < it->second.runs - b->used; });
	*idle = std::move(s);
}

static bool mVUspecFits(microVU& mVU, VuSpecialised& s, u32 top, u32 itop)
{
	const vuaot::Spec& p = s.spec;
	if (p.top != top || p.itop != itop)
		return false;
	const u32* const mem = reinterpret_cast<const u32*>(mVU.regs().Mem);
	for (const vuaot::Spec::Cell& c : p.cells)
		if (mem[c.word] != c.value)
			return false;
	for (const vuaot::Spec::Reg& r : p.regs)
		if (std::find(r.values.begin(), r.values.end(), mVU.regs().VI[r.reg].US[0]) == r.values.end())
			return false;
	if (s.checkedGen != mVU.microMemWriteGen)
	{
		s.checkedGen = mVU.microMemWriteGen;
		s.codeSame = true;
		for (u64 bits = p.code; bits && s.codeSame; bits &= bits - 1)
		{
			const u32 b = std::countr_zero(bits);
			s.codeSame = mVUblkId(mVU, b) == s.ids[b];
		}
	}
	return s.codeSame;
}

// The specialised program that stands for the one about to run, or null.
static VuSpecialised* mVUspecFind(microVU& mVU, u32 cycles)
{
	VuSpecState& st = s_vuSpec;
	st.site = nullptr;
	const int mode = mVUspecMode();
	const bool now = mode == 2;
	if (!mode || !(now || (THREAD_VU1 && mVUvuAotEnabled())) || g_mvuBlkIdOff || doWholeProgCompare ||
		EmuConfig.Gamefixes.IbitHack || EmuConfig.Gamefixes.XgKickHack || cycles < static_cast<u32>(vu1RunCycles) ||
		mVU.regs().VI[REG_TPC].UL != mVU.regs().start_pc)
		return nullptr;

	const u32 slot = (mVU.regs().start_pc & 0x3ff8) / 8;
	const u32 id = mVUblkId(mVU, slot >> 5);
	if (st.drop || st.epoch != mVU.blkIdEpoch) // the programs are gone, or the block ids mean something else now
	{
		if (!st.drop)
			st.gen++;
		st.drop = false;
		st.epoch = mVU.blkIdEpoch;
		st.sites.clear();
		st.near.fill({});
	}
	if (st.worker && st.worker->CompletedCount())
	{
		std::vector<std::shared_ptr<vuaot::bg::Job>> done;
		st.worker->TakeCompleted(done);
		for (auto& j : done)
			mVUspecTake(static_cast<VuSpecJob&>(*j), std::move(static_cast<VuSpecJob&>(*j).out));
	}

	const u64 key = (static_cast<u64>(id) << 16) | slot;
	auto& near = st.near[slot];
	if (!near.second || near.first != id)
		near = {id, &st.sites[key]};
	VuSpecSite& site = *near.second;
	const u32 top = mVU.getVifRegs().top & 0xffff, itop = mVU.getVifRegs().itop & 0x3ff; // (as XTOP and XITOP read them)
	const auto find = [&]() -> VuSpecialised* {
		for (size_t i = 0; i < site.made.size(); i++)
		{
			if (!mVUspecFits(mVU, *site.made[i], top, itop))
				continue;
			VuSpecialised* const s = site.made[i].get();
			s->used = site.runs;
			if (i)
				std::swap(site.made[i], site.made[i - 1]);
			return s;
		}
		return nullptr;
	};
	site.runs++;
	if (VuSpecialised* const s = find())
		return s;

	st.site = &site;
	if (!site.last && !now)
		return nullptr;
	VuSpecCount& c = mVUspecCount(site, site.last);
	if (c.made)
		g_vuSpecMissed.fetch_add(1, std::memory_order_relaxed);
	if (c.off || (++c.seen < c.next && !now) || site.busy)
		return nullptr;
	if (site.made.size() >= kMaxVuSpecs &&
		std::none_of(site.made.begin(), site.made.end(), [&](const auto& s) { return site.runs - s->used >= kVuSpecIdle; }))
	{
		c.next = c.seen + 256;
		return nullptr;
	}
	auto j = std::make_shared<VuSpecJob>();
	j->micro.assign(mVU.regs().Micro, mVU.regs().Micro + 0x4000);
	j->mem.assign(mVU.regs().Mem, mVU.regs().Mem + 0x4000);
	for (u32 r = 0; r < 16; r++)
		j->vi[r] = mVU.regs().VI[r].US[0];
	for (u32 b = 0; b < 64; b++)
		j->ids[b] = mVUblkId(mVU, b);
	if (st.epoch != mVU.blkIdEpoch) // (the ids were renumbered on the way)
		return nullptr;
	j->pc = slot * 8;
	j->top = top;
	j->itop = itop;
	j->gen = st.gen;
	j->site = key;
	j->prog = site.last;
	if (now)
	{
		j->Run();
		mVUspecTake(*j, std::move(j->out));
		return find();
	}
	if (!st.worker)
		st.worker = std::make_unique<vuaot::bg::Worker>();
	st.worker->Start();
	site.busy = st.worker->Submit(std::move(j));
	return nullptr;
}

// Around a compile for the specialised program running: its image is program memory.
class mVUspecImage
{
public:
	explicit mVUspecImage(microVU& mVU)
		: mVU_(mVU)
		, live_(mVU.regs().Micro)
	{
		VuSpecialised* const s = mVU.index ? s_vuSpec.running : nullptr;
		if (!s)
			return;
		mVU.regs().Micro = s->spec.micro.data();
		microProgramQuick& quick = mVU.prog.quick[mVU.regs().start_pc / 8];
		if (!s->prog)
		{
			mVUvuAotOnNewProgram(mVU);
			const XXH128_hash_t hash = mVUcomputeProgramHash(mVU);
			const auto it = mVU.mvuContentMap.find(hash);
			mVU.prog.cleared = 0;
			mVU.prog.isSame = 1;
			s->prog = it != mVU.mvuContentMap.end() ? it->second : mVUcreateProg(mVU, mVU.regs().start_pc / 8, hash);
			mVU.prog.cur = s->prog;
		}
		quick.prog = s->prog;
	}
	~mVUspecImage() { mVU_.regs().Micro = live_; }
	mVUspecImage(const mVUspecImage&) = delete;
	mVUspecImage& operator=(const mVUspecImage&) = delete;

private:
	microVU& mVU_;
	u8* const live_;
};

// After the run of a specialised program (or a part of it, cut short by the cycle budget: `resumeEntry` goes on).
static void mVUspecEnd(microVU& mVU)
{
	VuSpecialised* const s = s_vuSpec.running;
	if (!s || mVU.resumeEntry)
		return;
	s_vuSpec.running = nullptr;
	VURegs& r = mVU.regs();
	for (const vuaot::Spec::End& e : s->spec.endVi)
		r.VI[e.reg].UL = e.value;
	for (const vuaot::Spec::End& e : s->spec.endVf)
		r.VF[e.reg].UL[e.comp] = e.value;
	for (const vuaot::Spec::Exit& e : s->spec.exits)
		if (r.VI[REG_TPC].UL == e.from * 8u)
		{
			r.VI[REG_TPC].UL = e.to * 8u;
			break;
		}
}

// A run from a start address: the specialised program when there is one.
static void mVUspecRun(microVU& mVU, u32 cycles)
{
	VuSpecialised* const s = mVUspecFind(mVU, cycles);
	s_vuSpec.running = s;
	const auto run = [&] { ((mVUrecCall)mVU.startFunct)(mVU.regs().VI[REG_TPC].UL, cycles); };
	microProgramQuick& quick = mVU.prog.quick[(mVU.regs().start_pc & 0x3ff8) / 8];
	if (!s)
	{
		VuSpecSite* const site = s_vuSpec.site;
		const u64 gen = s_vuSpec.gen;
		run();
		if (site && gen == s_vuSpec.gen && quick.prog)
			site->last = quick.prog;
		return;
	}
	g_vuSpecRuns.fetch_add(1, std::memory_order_relaxed);
	const microProgramQuick was = quick;
	const u64 gen = s_vuSpec.gen;
	quick = {s->prog ? s->prog->block[(mVU.regs().start_pc & 0x3ff8) / 8] : nullptr, s->prog};
	run();
	if (gen == s_vuSpec.gen)
		quick = was;
	mVUspecEnd(mVU);
}
