// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// vu-aot loop vectorization across iterations (prototype). Included at the end of
// VuAotLower.cpp: it shares that file's emit helpers.
//
// A region cycle (nodes linked by their taken edges back to the head) is one "trip".
// The kernel runs groups of four trips at once: every VF / ACC / Q lane variable
// becomes a NEON register whose lane j holds trip k+j's value (structure of arrays).
// Each operation is the same per-lane arithmetic microVU emits (same clamps, same
// operand order), so lanes are bit-identical to the scalar code.
//
// A variable a trip reads before writing it is carried: lane j's input is trip
// k+j-1's final value, lane 0's the previous group's lane 3 (kept in a slot). Values
// are emitted in stages (how many carries they lie behind), so every carry is ready
// before it is read. A real recurrence (a variable that depends on its own previous
// value) other than VI induction variables is not vectorized.
//
// VI variables must be affine: start + trip * step (step from invariant VI and
// constants). Flags (MAC / status / clip / divide flags) are not computed: the
// kernel always leaves at least two whole trips to the region's scalar code, which
// rebuilds every flag instance from scratch. Kernel entry and exit are microVU's
// boundary locations (the region stores its homes before and loads them after).
//
// A helper (C++) decides per entry how many groups may run: trips left before the
// loop exits, memory order (loads of a group run before its stores), and the cycle
// budget, which it takes off.

namespace vuaot
{
	namespace vec
	{
		using namespace ir;

		// An affine integer: sum of coef[r] * VI[r] at the trip's start, plus c.
		struct Aff
		{
			s8 coef[16] = {};
			s32 c = 0;
			bool bad = false; // not affine: a per-trip value (a VI written from memory data)
			bool Identity(int r) const
			{
				if (c || bad)
					return false;
				for (int q = 0; q < 16; q++)
					if (coef[q] != (q == r ? 1 : 0))
						return false;
				return true;
			}
		};

		static Aff Combine(const Aff& a, const Aff& b, int sb)
		{
			Aff r = a;
			r.bad = a.bad || b.bad;
			r.c += sb * b.c;
			for (int q = 0; q < 16; q++)
				r.coef[q] = static_cast<s8>(r.coef[q] + sb * b.coef[q]);
			return r;
		}

		struct MemRef
		{
			bool store;
			Aff addr;      // includes the offset immediate
			u8 mask = 0xf; // the fields it touches (accesses with no common field never overlap)
		};
		struct CondRef
		{
			LOp op;
			Aff a, b;
		};

		// What the helper needs (kept for the life of the code), and what it hands the kernel.
		// A sparse linear form in the VI: sum k[i] * VI[q[i]] + c.
		struct Lin
		{
			u8 n = 0;
			u8 q[15];
			s16 k[15];
			s32 c = 0;
		};

		struct HazGroup
		{
			Lin diff, stride;                       // base difference (no constant) and stride, forms in the VI
			std::vector<std::pair<s32, u8>> cs;     // distinct constant parts, each with its first dt
			s32 cmin = 0, cmax = 0;
		};

		struct Desc
		{
			s8 indVar[16];
			Aff indFinal[16]; // an induction variable's value at the trip's end
			int nInd = 0;
			std::vector<CondRef> conds; // one per node, in trip order: the loop goes on while each holds
			std::vector<MemRef> mems;   // in program order within the trip
			s32 tripTake = 0, maxNeed = 0, offCycles = 0;
			s32 undoTake = 0, undoGroups = 0; // what the last run took, for VuAotVecUndo
			u32 undoVI[16] = {};
			u64 undone = 0;
			u64 calls = 0, groups = 0;
			u32 headPc = 0;
			// helper -> kernel: each memory access's address at the first trip, and per trip
			s32 memA[16] = {}, memS[16] = {};
			// the same as sparse forms (filled on the helper's first call): value at trip 0, change per trip
			bool ready = false;
			Lin condA0[8], condAd[8], condB0[8], condBd[8];
			Lin mem0[16], memd[16];
			Lin indStep[16];
			std::vector<std::pair<u8, u8>> hazPairs; // (store, access) with unequal strides: checked one by one
			std::vector<HazGroup> hazGroups;         // equal-stride pairs by base difference
			std::vector<Lin> memForms;               // distinct address forms without constants (at most 32)
			u8 mem0Form[16] = {}, memdForm[16] = {};
			bool hazNever = false;                   // a pair that always overlaps: never enter
			// the VI the overlap verdict depends on, and the last two verdicts by their values
			// (VU1 code fills two buffers in turn: the same few values come back)
			std::vector<Lin> hazKey; // distinct forms (base differences, strides) the verdict depends on
			struct HazMemo
			{
				s32 v[24];
				bool valid = false, hit = false;
			} hazMemo[2];
			u8 hazNext = 0;
		};

		static s32 Eval(const Aff& a, const s32* vi)
		{
			s32 v = a.c;
			for (int q = 1; q < 16; q++)
				v += a.coef[q] * vi[q];
			return v;
		}

		static bool CondHolds(LOp op, s32 a, s32 b)
		{
			const s16 x = static_cast<s16>(a), y = static_cast<s16>(b);
			switch (op)
			{
				case LOp::IBNE: return x != y;
				case LOp::IBEQ: return x == y;
				case LOp::IBLTZ: return x < 0;
				case LOp::IBGTZ: return x > 0;
				case LOp::IBLEZ: return x <= 0;
				case LOp::IBGEZ: return x >= 0;
				default: return false;
			}
		}

		static Lin ToLin(const s32* k, s32 c)
		{
			Lin l;
			l.c = c;
			for (int q = 1; q < 16; q++)
				if (k[q])
				{
					l.q[l.n] = static_cast<u8>(q);
					l.k[l.n] = static_cast<s16>(k[q]);
					l.n++;
				}
			return l;
		}

		// An Aff's value at trip 0 and its change per trip, as forms in the VI at the trip's start.
		static void Forms(const Desc* d, const Aff& a, Lin& l0, Lin& ld)
		{
			s32 k0[16], kd[16] = {}, cd = 0;
			for (int q = 0; q < 16; q++)
				k0[q] = a.coef[q];
			for (int i = 0; i < d->nInd; i++)
			{
				const int r = d->indVar[i];
				if (!a.coef[r])
					continue;
				const Aff& f = d->indFinal[i];
				for (int q = 0; q < 16; q++)
					kd[q] += a.coef[r] * (f.coef[q] - (q == r ? 1 : 0));
				cd += a.coef[r] * f.c;
			}
			l0 = ToLin(k0, a.c);
			ld = ToLin(kd, cd);
		}

		// Does store i at some trip of a group hit access k at the same or a later trip of it
		// (k later in the trip: the same trip counts)? Addresses wrap at VU memory's 1024 qwords.
		static bool Hazard(size_t i, size_t k, s32 m0i, s32 mdi, s32 m0k, s32 mdk)
		{
			for (int dt = (k > i ? 0 : 1); dt < 4; dt++)
			{
				if (mdi == mdk)
				{
					if (((m0i - m0k - dt * mdk) & 0x3ff) == 0)
						return true;
					continue;
				}
				for (int t = 0; t + dt < 4; t++)
					if (((m0i + t * mdi - m0k - (t + dt) * mdk) & 0x3ff) == 0)
						return true;
			}
			return false;
		}

		static bool SameVars(const Lin& a, const Lin& b)
		{
			if (a.n != b.n)
				return false;
			for (int j = 0; j < a.n; j++)
				if (a.q[j] != b.q[j] || a.k[j] != b.k[j])
					return false;
			return true;
		}

		static void Prepare(Desc* d)
		{
			for (size_t i = 0; i < d->conds.size(); i++)
			{
				Forms(d, d->conds[i].a, d->condA0[i], d->condAd[i]);
				Forms(d, d->conds[i].b, d->condB0[i], d->condBd[i]);
			}
			for (size_t i = 0; i < d->mems.size(); i++)
				Forms(d, d->mems[i].addr, d->mem0[i], d->memd[i]);
			d->memForms.clear();
			const auto formOf = [&](Lin l) {
				l.c = 0;
				for (size_t j = 0; j < d->memForms.size(); j++)
					if (SameVars(d->memForms[j], l))
						return static_cast<u8>(j);
				d->memForms.push_back(l);
				return static_cast<u8>(d->memForms.size() - 1);
			};
			for (size_t i = 0; i < d->mems.size(); i++)
			{
				d->mem0Form[i] = formOf(d->mem0[i]);
				d->memdForm[i] = formOf(d->memd[i]);
			}
			// store/access pairs. Equal strides (the same linear form): the pair overlaps when
			// (base difference + c - dt * stride) is a multiple of 1024 for a dt of the group, its
			// base difference a form in the VI and c a constant. Pairs with the same base
			// difference and stride share a group, which takes that form and the stride once per
			// entry and tests only its distinct c; a group whose whole range holds no multiple
			// of 1024 is passed at once. Other pairs are checked one by one.
			d->hazPairs.clear();
			d->hazGroups.clear();
			d->hazNever = false;
			const auto toArr = [](const Lin& l, s32* a) {
				for (int q = 0; q < 16; q++)
					a[q] = 0;
				for (int j = 0; j < l.n; j++)
					a[l.q[j]] = l.k[j];
			};
			for (size_t i = 0; i < d->mems.size(); i++)
			{
				if (!d->mems[i].store)
					continue;
				for (size_t k = 0; k < d->mems.size(); k++)
				{
					if (!(d->mems[i].mask & d->mems[k].mask))
						continue; // no common field
					const Lin &a0 = d->mem0[i], &b0 = d->mem0[k], &ad = d->memd[i], &bd = d->memd[k];
					if (!(SameVars(ad, bd) && ad.c == bd.c))
					{
						d->hazPairs.push_back({static_cast<u8>(i), static_cast<u8>(k)});
						continue;
					}
					s32 x[16], y[16];
					toArr(a0, x);
					toArr(b0, y);
					for (int q = 0; q < 16; q++)
						x[q] -= y[q];
					const Lin diff = ToLin(x, 0);
					const s32 c = a0.c - b0.c;
					const u8 dt0 = k > i ? 0 : 1;
					HazGroup* g = nullptr;
					for (HazGroup& h : d->hazGroups)
						if (SameVars(h.diff, diff) && SameVars(h.stride, ad) && h.stride.c == ad.c)
							g = &h;
					if (!g)
					{
						d->hazGroups.push_back({diff, ad, {}, 0, 0});
						g = &d->hazGroups.back();
					}
					bool found = false;
					for (auto& [cc, dd] : g->cs)
						if (cc == c)
						{
							dd = std::min(dd, dt0);
							found = true;
						}
					if (!found)
						g->cs.push_back({c, dt0});
				}
			}
			for (HazGroup& g : d->hazGroups)
			{
				g.cmin = g.cs[0].first, g.cmax = g.cs[0].first;
				for (auto [c, dt] : g.cs)
					g.cmin = std::min(g.cmin, c), g.cmax = std::max(g.cmax, c);
				// both forms constants: settled now
				if (!g.diff.n && !g.stride.n)
					for (auto [c, dt] : g.cs)
						for (int t = dt; t < 4; t++)
							if (((c - t * g.stride.c) & 0x3ff) == 0)
								d->hazNever = true;
			}
			{
				// the verdict is a function of these forms' values: base differences and strides
				// (not the bases themselves, which move with the buffer in use)
				d->hazKey.clear();
				const auto take = [&](const Lin& l) {
					if (!l.n)
						return;
					for (const Lin& o : d->hazKey)
						if (SameVars(o, l) && o.c == l.c)
							return;
					d->hazKey.push_back(l);
				};
				for (const HazGroup& g : d->hazGroups)
				{
					Lin dv = g.diff;
					dv.c = 0;
					take(dv), take(g.stride);
				}
				for (auto [i, k] : d->hazPairs)
					take(d->mem0[i]), take(d->memd[i]), take(d->mem0[k]), take(d->memd[k]);
				// only linearly independent forms: the others are combinations of them, their
				// values fixed by these (Gaussian elimination over the VI coefficients)
				{
					std::vector<Lin> basis;
					std::vector<std::array<double, 16>> rows;
					for (const Lin& l : d->hazKey)
					{
						std::array<double, 16> v{};
						for (int j = 0; j < l.n; j++)
							v[l.q[j]] = l.k[j];
						for (const auto& r : rows)
						{
							int piv = 0;
							while (piv < 16 && std::fabs(r[piv]) < 1e-9)
								piv++;
							const double f = v[piv] / r[piv];
							for (int q = 0; q < 16; q++)
								v[q] -= f * r[q];
						}
						bool indep = false;
						for (int q = 0; q < 16; q++)
							indep |= std::fabs(v[q]) > 1e-9;
						if (indep)
						{
							rows.push_back(v);
							Lin b = l;
							b.c = 0;
							basis.push_back(b);
						}
					}
					d->hazKey = basis;
				}
				d->hazMemo[0].valid = d->hazMemo[1].valid = false;
			}
			d->hazGroups.erase(std::remove_if(d->hazGroups.begin(), d->hazGroups.end(), [](const HazGroup& g) { return !g.diff.n && !g.stride.n; }),
				d->hazGroups.end());
			if (std::getenv("PCSX2_VU_VECDUMP"))
				std::fprintf(stderr, "[vec] hazard pc=%04x groups %zu pairs %zu never %d\n", d->headPc, d->hazGroups.size(), d->hazPairs.size(), d->hazNever);
			for (int i = 0; i < d->nInd; i++)
			{
				Aff self;
				self.coef[d->indVar[i]] = 1;
				Lin dummy;
				Forms(d, self, dummy, d->indStep[i]);
			}
			d->ready = true;
		}

		// The overlap verdict from scratch (the helper keeps it by the VI values it depends on).
		static bool HazardScan(const Desc* d, const VURegs* regs, const s32* m0, const s32* md)
		{
			const auto ev = [&](const Lin& l) {
				s32 v = l.c;
				for (int i = 0; i < l.n; i++)
					v += l.k[i] * static_cast<s32>(static_cast<u16>(regs->VI[l.q[i]].UL));
				return v;
			};
			if (d->hazNever)
				return true;
			for (const HazGroup& g : d->hazGroups)
			{
				const s32 D = ev(g.diff), s = ev(g.stride);
				// every value D + c - dt * s (dt 0..3) lies in [lo, hi]: no multiple of 1024, no overlap
				const s32 lo = D + g.cmin - std::max(0, 3 * s), hi = D + g.cmax - std::min(0, 3 * s);
				if ((hi >> 10) == ((lo - 1) >> 10))
					continue;
				for (auto [c, dt] : g.cs)
					for (int t = dt; t < 4; t++)
						if (((D + c - t * s) & 0x3ff) == 0)
							return true;
			}
			for (const auto& [i, k] : d->hazPairs)
				if (Hazard(i, k, m0[i], md[i], m0[k], md[k]))
					return true;
			return false;
		}

		// Whole trips always left to the scalar code after the kernel (PCSX2_VU_VECLEAVE; 1 measured
		// only -0.2% on the GoW2 captures, not worth the flag pipeline's margin).
		static int LeaveTrips()
		{
			static const int l = std::getenv("PCSX2_VU_VECLEAVE") ? std::atoi(std::getenv("PCSX2_VU_VECLEAVE")) : 2;
			return l;
		}

		// The fewest groups worth the kernel's entry and exit.
		static int MinGroups()
		{
			static const int g = std::getenv("PCSX2_VU_VECMING") ? std::atoi(std::getenv("PCSX2_VU_VECMING")) : 5; // measured on the GoW2 captures (cheap entry, 2026-12-22): 4/6/7/8 cost more than 5
			return g;
		}

		// Trips (from 0, at most cap) for which a branch test holds, its operands linear in the trip.
		static int HoldTrips(LOp op, s32 a0, s32 da, s32 b0, s32 db, int cap)
		{
			if (op == LOp::IBNE)
			{
				const s32 d0 = a0 - b0, dd = da - db;
				const u32 w = static_cast<u32>(d0) & 0xffff;
				if (!w)
					return 0;
				if (!dd)
					return cap;
				// the difference walks toward one multiple of 0x10000 within cap trips: hits it or never
				const u32 ad = static_cast<u32>(dd > 0 ? dd : -dd), dist = dd > 0 ? 0x10000 - w : w;
				if (static_cast<u64>(ad) * static_cast<u64>(cap) < 0x10000)
					return (dist % ad) == 0 ? std::min<s64>(cap, dist / ad) : cap;
			}
			int t = 0;
			for (; t < cap; t++)
				if (!CondHolds(op, a0 + t * da, b0 + t * db))
					break;
			return t;
		}

		// Groups of four trips the kernel may run now; takes their cycles off the budget and
		// moves the induction variables on past them.
		extern "C" u32 VuAotVecHelper(Desc* d, VURegs* regs, u8* flagBase)
		{
			static const bool dump = std::getenv("PCSX2_VU_VECDUMP") != nullptr;
			static const int maxG = std::getenv("PCSX2_VU_VECMAXG") ? std::atoi(std::getenv("PCSX2_VU_VECMAXG")) : 256; // 1024 trips: VU memory's size
			d->calls++;
			if (dump)
				std::fprintf(stderr, "[vec] call pc=%04x\n", d->headPc);
			// the budget first: it bounds everything else
			s32& cycles = *reinterpret_cast<s32*>(flagBase + d->offCycles);
			const s32 room = cycles - d->maxNeed;
			if (room < 4 * d->tripTake * MinGroups())
			{
				if (dump)
					std::fprintf(stderr, "[vec] reject pc=%04x budget\n", d->headPc);
				return 0;
			}
			int G = std::min(maxG, static_cast<int>(room / (4 * d->tripTake)));
			if (!d->ready)
				Prepare(d);
			const auto ev = [&](const Lin& l) {
				s32 v = l.c;
				for (int i = 0; i < l.n; i++)
					v += l.k[i] * static_cast<s32>(static_cast<u16>(regs->VI[l.q[i]].UL));
				return v;
			};
			// whole trips before the loop leaves (only as many as G could use)
			int R = 4 * G + LeaveTrips();
			for (size_t i = 0; i < d->conds.size(); i++)
			{
				R = HoldTrips(d->conds[i].op, ev(d->condA0[i]), ev(d->condAd[i]), ev(d->condB0[i]), ev(d->condBd[i]), R);
			}
			G = std::min(G, (R - LeaveTrips()) / 4);
			if (G < MinGroups())
			{
				if (dump)
					std::fprintf(stderr, "[vec] reject pc=%04x trips R=%d\n", d->headPc, R);
				return 0;
			}
			const size_t nm = d->mems.size();
			s32 m0[16], md[16];
			{
				// each distinct form (no constant) once, then its accesses' constants
				s32 fv[32];
				for (size_t j = 0; j < d->memForms.size(); j++)
					fv[j] = ev(d->memForms[j]);
				for (size_t i = 0; i < nm; i++)
				{
					m0[i] = fv[d->mem0Form[i]] + d->mem0[i].c;
					md[i] = fv[d->memdForm[i]] + d->memd[i].c;
				}
			}
			// memory order: within a group every load runs before every store (the pairs Prepare
			// could not settle from the code alone)
			if (d->hazNever)
				return 0;
			static const bool noMemo = std::getenv("PCSX2_VU_VECNOHAZMEMO") != nullptr;
			const int nKey = static_cast<int>(d->hazKey.size());
			s32 key[24];
			bool useMemo = !noMemo && nKey <= 24;
			for (int j = 0; j < nKey && useMemo; j++)
				key[j] = ev(d->hazKey[j]);
			const auto same = [&](const Desc::HazMemo& m) {
				if (!m.valid)
					return false;
				for (int j = 0; j < nKey; j++)
					if (m.v[j] != key[j])
						return false;
				return true;
			};
			if (dump)
			{
				std::fprintf(stderr, "[vec] key pc=%04x", d->headPc);
				for (int j = 0; j < nKey && useMemo; j++)
					std::fprintf(stderr, " %d", key[j]);
				std::fprintf(stderr, "\n");
			}
			int memo = -1;
			if (useMemo)
				memo = same(d->hazMemo[0]) ? 0 : same(d->hazMemo[1]) ? 1 : -1;
			bool hit = false;
			if (memo >= 0)
				hit = d->hazMemo[memo].hit;
			else
			{
				hit = HazardScan(d, regs, m0, md);
				if (useMemo)
				{
					Desc::HazMemo& m = d->hazMemo[d->hazNext];
					d->hazNext ^= 1;
					for (int j = 0; j < nKey; j++)
						m.v[j] = key[j];
					m.hit = hit;
					m.valid = true;
				}
			}
			if (hit)
			{
				if (dump)
					std::fprintf(stderr, "[vec] reject pc=%04x hazard\n", d->headPc);
				return 0;
			}
			// the kernel walks each address with a pointer: no access may wrap VU memory in the run
			for (size_t i = 0; i < nm; i++)
			{
				const s32 w = m0[i] & 0x3ff;
				if (md[i] > 0)
					G = std::min(G, ((1023 - w) / md[i] + 1) / 4);
				else if (md[i] < 0)
					G = std::min(G, (w / -md[i] + 1) / 4);
			}
			if (G < MinGroups())
				return 0;
			d->undoTake = G * 4 * d->tripTake;
			d->undoGroups = G;
			for (int i = 0; i < d->nInd; i++)
				d->undoVI[i] = regs->VI[d->indVar[i]].UL;
			cycles -= d->undoTake;
			for (size_t i = 0; i < nm; i++)
			{
				d->memA[i] = m0[i] & 0x3ff;
				d->memS[i] = md[i];
			}
			{
				s32 nv[16];
				for (int i = 0; i < d->nInd; i++)
					nv[i] = static_cast<s32>(static_cast<u16>(regs->VI[d->indVar[i]].UL)) + G * 4 * ev(d->indStep[i]);
				for (int i = 0; i < d->nInd; i++)
					regs->VI[d->indVar[i]].UL = static_cast<u16>(nv[i]);
			}
			d->groups += static_cast<u32>(G);
			if (dump)
				std::fprintf(stderr, "[vec] run pc=%04x R=%d G=%d\n", d->headPc, R, G);
			return static_cast<u32>(G);
		}

		// The kernel found a settled variable (Plan::settled) not settled yet: the run is taken back before its first
		// group, and the scalar trips go on from the state it was entered with.
		extern "C" void VuAotVecUndo(Desc* d, VURegs* regs, u8* flagBase)
		{
			*reinterpret_cast<s32*>(flagBase + d->offCycles) += d->undoTake;
			for (int i = 0; i < d->nInd; i++)
				regs->VI[d->indVar[i]].UL = d->undoVI[i];
			d->groups -= static_cast<u32>(d->undoGroups);
			d->undone++;
			static const bool dump = std::getenv("PCSX2_VU_VECDUMP") != nullptr;
			if (dump)
				std::fprintf(stderr, "[vec] undo pc=%04x\n", d->headPc);
		}

		// ---- planning

		enum class RK : u8
		{
			None,
			Inv,   // the trip-start value of an invariant lane variable
			In,    // the trip-start value of a carried lane variable
			Op,    // component `comp` of an operation's result
			Const, // a float constant (bits)
			Vf0,   // VF0 component comp
		};
		struct Ref
		{
			RK k = RK::None;
			u16 var = 0;
			u8 node = 0, comp = 0;
			ValueId id = 0;
			u32 bits = 0;
			bool operator==(const Ref& o) const
			{
				return k == o.k && var == o.var && node == o.node && comp == o.comp && id == o.id && bits == o.bits;
			}
		};

		// One emitted step of the group body.
		enum class SK : u8
		{
			Carry, // In(var): EXT of the slot and the final value
			Fmac,
			Fmac2,
			Div,
			Load,
			Store,
			LoadI, // ILW: one integer lane of four trips
			IAluV, // integer op on per-trip values
			Mfir,  // MFIR of a per-trip value
			MacF,  // the MAC word of an FMAC result, per trip (only where a flag read needs it)
			FlagRd, // FMAND / FMEQ / FMOR of a MAC word and a VI
			Mtir,  // MTIR: a VF lane's bits as a per-trip VI
			StoreI, // ISW: a VI into fields of four trips' quadwords
		};
		struct Step
		{
			SK k;
			u8 node = 0;
			ValueId id = 0;
			u16 var = 0;
			int stage = 0;
			u32 order = 0;
		};

		struct Plan
		{
			std::vector<const Function*> fns;
			Desc* desc = nullptr;
			std::vector<Step> steps;
			// lane variables: invariant (read, never changed) and carried (written)
			std::vector<u16> invVars, carVars;
			std::map<u16, Ref> finalOf; // carried variable -> its value at the trip's end
			std::map<u16, int> slotOf;  // carried variable -> slot index
			std::map<std::pair<int, ValueId>, Aff> aff; // integer values
			std::map<std::pair<int, ValueId>, int> memIdx; // memory step -> Desc::mems index
			std::vector<std::map<u16, Ref>> envIn;      // per node: lane variable -> value at node entry
			std::vector<std::map<u16, Aff>> viIn;       // per node: VI -> affine value at node entry
			std::set<std::pair<int, ValueId>> vint;      // per-trip integer values (in vector lanes)
			std::map<std::pair<int, ValueId>, std::pair<Aff, Aff>> ivOps; // IAluV: affine operands (bad = a per-trip one)
			mutable std::set<int> readStart;            // VI whose trip-start value something reads
			std::set<int> carVI;                        // VI carried from trip to trip as a per-trip value (lane variables)
			std::map<std::pair<int, ValueId>, Aff> viOp;  // FlagRd / StoreI: its VI operand (bad = a per-trip one)
			std::set<int> needVI;                       // (planning) per-trip VI found read at trip start
			// Variables every trip writes with a value made of invariants only: the same from the first trip's end on. The
			// kernel compares it with the value they are entered with; equal, they are invariants themselves.
			std::vector<std::pair<u16, Ref>> settled;
			u8* slots = nullptr;                        // carry slots, 16 bytes each
			int nSlots = 0;
			// Clean values (CleanValues, VecSetClean): no operand clamp has anything to do on them.
			LiveSet cleanIn;
			std::vector<std::vector<u8>> cleanVal; // per node of the trip; empty: nothing is known
			std::vector<std::vector<u8>> floatOrd; // FloatOrdered, likewise
			bool Clean(const Ref& r) const
			{
				if (cleanVal.empty())
					return false;
				switch (r.k)
				{
					case RK::In: return r.var < var::Count && cleanIn.test(r.var);
					case RK::Op: return cleanVal[r.node][r.id] != 0;
					case RK::Vf0: return true;
					case RK::Const: return ((r.bits >> 23) & 0xff) != 0xff;
					default: return false;
				}
			}
		};

		static bool IsLaneVar(u32 v) { return v < 132 || (v >= var::QL0 && v <= var::PL1) || v == var::I || v == var::R; }
		static bool IsMacVar(u32 v) { return v >= var::M(0) && v <= var::M(3); }
		static bool IsViVar(u32 v) { return v >= var::VI(1) && v <= var::VI(15); }
		static bool IsFlagVar(u32 v) { return (v >= var::S(0) && v <= var::C(3)) || v == var::DIVFLAG; }

		static bool IsFlagOp(Op op)
		{
			return op == Op::MacFlags || op == Op::StatusUpd || op == Op::StatusDiv || op == Op::DivFlags || op == Op::StatusSet ||
				   op == Op::ClipUpd;
		}

		// The value a use reads: component k of `v` in node n.
		static Ref RefOf(const Plan& p, int n, ValueId v, int k)
		{
			const Function& f = *p.fns[n];
			const Inst& in = f.insts[v];
			Ref r;
			if (in.op == Op::LiveIn)
			{
				auto it = p.envIn[n].find(static_cast<u16>(in.var));
				if (it != p.envIn[n].end())
					return it->second;
				r.k = RK::None;
				return r;
			}
			if (in.op == Op::Move)
			{
				if (k >= static_cast<int>(in.args.size()) || !in.args[k])
				{
					r.k = RK::None;
					return r;
				}
				return RefOf(p, n, in.args[k], k);
			}
			if (in.op == Op::Const && in.type == Type::Vec)
			{
				r.k = RK::Vf0;
				r.comp = static_cast<u8>(k);
				return r;
			}
			if (in.op == Op::Const && in.type == Type::Float)
			{
				r.k = RK::Const;
				r.bits = static_cast<u32>(in.imm);
				return r;
			}
			r.k = RK::Op;
			r.node = static_cast<u8>(n);
			r.id = v;
			r.comp = static_cast<u8>(in.type == Type::Vec ? k : 0);
			return r;
		}

		static bool AffOf(const Plan& p, int n, ValueId v, Aff& out)
		{
			const Function& f = *p.fns[n];
			const Inst& in = f.insts[v];
			if (in.op == Op::LiveIn)
			{
				if (in.var < var::VI(1) || in.var > var::VI(15))
					return false;
				out = p.viIn[n].at(static_cast<u16>(in.var));
				if (out.bad)
					return false;
				if (out.Identity(in.var - var::VI(0)))
					p.readStart.insert(in.var - var::VI(0));
				return true;
			}
			if (in.op == Op::Const || in.op == Op::IConst)
			{
				out = Aff();
				out.c = in.imm;
				return true;
			}
			auto it = p.aff.find({n, v});
			if (it == p.aff.end())
				return false;
			out = it->second;
			return true;
		}

		template <class F>
		static void ForEachUse(const Plan& p, const Step& s, F&& fn);

		static Plan* Build(const std::vector<const Function*>& fns, const LowerEnv& env, std::string& why, const std::set<int>& carVI, std::set<int>& needVI)
		{
			if (env.clampExtra || env.clampSign || env.softwareFlush || env.stickyAcc)
			{
				why = "clamp mode / flush / sticky acc";
				return nullptr;
			}
			auto p = std::make_unique<Plan>();
			p->fns = fns;
			p->carVI = carVI;
			const int N = static_cast<int>(fns.size());
			p->envIn.resize(N);
			p->viIn.resize(N);
			// trip-start values
			std::map<u16, Ref> env0;
			std::map<u16, Aff> vi0;
			for (u32 v = 0; v < var::Count; v++)
			{
				if (IsLaneVar(v) || IsMacVar(v) || (IsViVar(v) && carVI.count(v - var::VI(0))))
				{
					Ref r;
					r.k = RK::In;
					r.var = static_cast<u16>(v);
					env0[static_cast<u16>(v)] = r;
				}
				if (v >= var::VI(1) && v <= var::VI(15))
				{
					Aff a;
					a.coef[v - var::VI(0)] = 1;
					vi0[static_cast<u16>(v)] = a;
				}
			}
			std::map<u16, Ref> envCur = env0;
			std::map<u16, Aff> viCur = vi0;
			std::set<u16> written;
			// a per-trip integer value: one computed in the trip (an ILW, an op on such values, a flag
			// read, an MTIR) or a carried VI's value at node entry
			const auto perTrip = [&](int n, ValueId x) {
				if (!x)
					return false;
				if (p->vint.count({n, x}))
					return true;
				const Inst& in = p->fns[n]->insts[x];
				return in.op == Op::LiveIn && IsViVar(in.var) && p->envIn[n].count(static_cast<u16>(in.var));
			};
			for (int n = 0; n < N; n++)
			{
				p->envIn[n] = envCur;
				p->viIn[n] = viCur;
				const Function& f = *fns[n];
				const Block* body = nullptr;
				for (const Block& b : f.blocks)
					if (b.node >= 0)
						body = &b;
				if (!body)
				{
					why = "no body";
					return nullptr;
				}
				for (ValueId v : body->insts)
				{
					const Inst& in = f.insts[v];
					if (in.dead)
						continue;
					switch (in.op)
					{
						case Op::Const:
						case Op::IConst:
							break;
						case Op::Fmac:
						{
							const UpperInst u = DecodeUpper(in.word);
							if (u.kind != FmacKind::Add && u.kind != FmacKind::Sub && u.kind != FmacKind::Mul && u.kind != FmacKind::Madd &&
								u.kind != FmacKind::Msub && u.kind != FmacKind::Max && u.kind != FmacKind::Mini)
							{
								why = "fmac kind " + std::to_string(static_cast<int>(u.kind)) + " op " + std::to_string(in.sub);
								return nullptr;
							}
							if (u.form != FtForm::Reg && u.form != FtForm::Bc && u.form != FtForm::I && u.form != FtForm::Q)
							{
								why = "fmac form";
								return nullptr;
							}
							p->steps.push_back({SK::Fmac, static_cast<u8>(n), v});
							break;
						}
						case Op::Fmac2:
							p->steps.push_back({SK::Fmac2, static_cast<u8>(n), v});
							break;
						case Op::Div:
							if (static_cast<LOp>(in.sub) != LOp::DIV)
							{
								why = "sqrt/rsqrt";
								return nullptr;
							}
							p->steps.push_back({SK::Div, static_cast<u8>(n), v});
							break;
						case Op::LoadQ:
						case Op::StoreQ:
						{
							Aff a;
							if (!AffOf(*p, n, in.args[1], a))
							{
								why = "address not affine";
								return nullptr;
							}
							a.c += in.imm;
							if (!p->desc)
								p->desc = new Desc();
							if (p->desc->mems.size() >= 16)
							{
								why = "too many memory accesses";
								return nullptr;
							}
							p->memIdx[{n, v}] = static_cast<int>(p->desc->mems.size());
							p->desc->mems.push_back({in.op == Op::StoreQ, a, in.mask});
							p->aff[{n, v}] = a; // the address (for the emitter)
							p->steps.push_back({in.op == Op::StoreQ ? SK::Store : SK::Load, static_cast<u8>(n), v});
							break;
						}
						case Op::IAlu:
						{
							const LOp op = static_cast<LOp>(in.sub);
							Aff a, b, r;
							const bool anyPerTrip = perTrip(n, in.args[0]) || (in.args.size() > 1 && perTrip(n, in.args[1]));
							if (!anyPerTrip && !AffOf(*p, n, in.args[0], a))
							{
								why = "ialu operand";
								return nullptr;
							}
							bool ok = false;
							if (!anyPerTrip && (op == LOp::IADD || op == LOp::ISUB))
							{
								if (AffOf(*p, n, in.args[1], b))
								{
									r = Combine(a, b, op == LOp::IADD ? 1 : -1);
									ok = true;
								}
							}
							else if (!anyPerTrip && (op == LOp::IADDIU || op == LOp::IADDI || op == LOp::ISUBIU))
							{
								r = a;
								r.c += (op == LOp::ISUBIU) ? -in.imm : in.imm;
								ok = true;
							}
							if (!ok)
							{
								// per-trip operands (from ILW): the op on vector lanes; any affine operand
								// must not change from trip to trip
								const auto vOrInv = [&](ValueId x, Aff& af) {
									if (perTrip(n, x))
									{
										af = Aff();
										af.bad = true;
										return true;
									}
									return AffOf(*p, n, x, af);
								};
								Aff va, vb;
								const bool two = op == LOp::IADD || op == LOp::ISUB || op == LOp::IAND || op == LOp::IOR;
								const bool one = op == LOp::IADDI || op == LOp::IADDIU || op == LOp::ISUBIU;
								if ((two || one) && vOrInv(in.args[0], va) && (one || vOrInv(in.args[1], vb)) && (va.bad || (two && vb.bad)))
								{
									p->vint.insert({n, v});
									p->ivOps[{n, v}] = {va, vb};
									p->steps.push_back({SK::IAluV, static_cast<u8>(n), v});
									break;
								}
								for (int k = 0; k < 2 && k < static_cast<int>(in.args.size()); k++)
								{
									const ValueId x = in.args[k];
									if (x && f.insts[x].op == Op::LiveIn && IsViVar(f.insts[x].var) && !carVI.count(f.insts[x].var - var::VI(0)) &&
										p->viIn[n].at(static_cast<u16>(f.insts[x].var)).Identity(f.insts[x].var - var::VI(0)))
										needVI.insert(f.insts[x].var - var::VI(0));
								}
								why = "ialu kind";
								return nullptr;
							}
							p->aff[{n, v}] = r;
							break;
						}
						case Op::LoadI:
						{
							Aff a;
							int lanes = 0;
							for (int k = 0; k < 4; k++)
								lanes += MaskLane(in.mask, k);
							if (lanes != 1 || !AffOf(*p, n, in.args[1], a))
							{
								why = "ilw form";
								return nullptr;
							}
							a.c += in.imm;
							if (!p->desc)
								p->desc = new Desc();
							if (p->desc->mems.size() >= 16)
							{
								why = "too many memory accesses";
								return nullptr;
							}
							p->memIdx[{n, v}] = static_cast<int>(p->desc->mems.size());
							p->desc->mems.push_back({false, a, in.mask});
							p->vint.insert({n, v}); // (its value is data: never an affine one)
							p->steps.push_back({SK::LoadI, static_cast<u8>(n), v});
							break;
						}
						case Op::Mfir:
						{
							if (!perTrip(n, in.args[0]))
							{
								why = "mfir source";
								return nullptr;
							}
							p->steps.push_back({SK::Mfir, static_cast<u8>(n), v});
							break;
						}
						case Op::Cond:
						{
							const LOp op = static_cast<LOp>(in.sub);
							CondRef c;
							c.op = op;
							if (!AffOf(*p, n, in.args[0], c.a) || (in.args.size() > 1 && in.args[1] && !AffOf(*p, n, in.args[1], c.b)))
							{
								why = "cond operand";
								return nullptr;
							}
							if (!p->desc)
								p->desc = new Desc();
							if (p->desc->conds.size() >= 8)
							{
								why = "too many tests";
								return nullptr;
							}
							p->desc->conds.push_back(c);
							break;
						}
						case Op::Leave:
						{
							for (u32 x = 0; x < var::Count && x < in.args.size(); x++)
							{
								const ValueId a = in.args[x];
								if (!a)
									continue;
								if (IsLaneVar(x))
								{
									Ref r = RefOf(*p, n, a, static_cast<int>(x < 132 ? (x & 3) : 0));
									if (r.k == RK::None)
									{
										why = "leave lane value";
										return nullptr;
									}
									if (!(r.k == RK::In && r.var == x))
									{
										envCur[static_cast<u16>(x)] = r;
										written.insert(static_cast<u16>(x));
									}
									else
										envCur[static_cast<u16>(x)] = r;
								}
								else if (IsViVar(x) && carVI.count(x - var::VI(0)))
								{
									// a carried per-trip VI: its value as a lane variable
									const Inst& ai = f.insts[a];
									Ref r;
									if (ai.op == Op::LiveIn && ai.var == x)
										r = p->envIn[n].at(static_cast<u16>(x));
									else if (perTrip(n, a))
										r = RefOf(*p, n, a, 0);
									else
									{
										// made from other VI: carry those too (a retry)
									Aff af;
									if (AffOf(*p, n, a, af))
										for (int q = 1; q < 16; q++)
											if (af.coef[q] && !carVI.count(q))
												needVI.insert(q);
									why = "carried vi not per-trip: " + ir::var::Name(x) + " op " + OpName(ai.op);
										return nullptr;
									}
									if (r.k == RK::None)
									{
										why = "carried vi value";
										return nullptr;
									}
									if (!(r.k == RK::In && r.var == x))
										written.insert(static_cast<u16>(x));
									envCur[static_cast<u16>(x)] = r;
									Aff bad;
									bad.bad = true;
									viCur[static_cast<u16>(x)] = bad;
								}
								else if (IsMacVar(x))
								{
									const Ref r = RefOf(*p, n, a, 0);
									const bool ok = (r.k == RK::In && IsMacVar(r.var)) || (r.k == RK::Op && p->fns[r.node]->insts[r.id].op == Op::MacFlags);
									Ref none;
									envCur[static_cast<u16>(x)] = ok ? r : none; // none: a value the kernel cannot make (a read of it is refused)
									if (ok && !(r.k == RK::In && r.var == x))
										written.insert(static_cast<u16>(x));
									else
										written.erase(static_cast<u16>(x));
								}
								else if (x >= var::VI(1) && x <= var::VI(15))
								{
									Aff a2;
									if (p->vint.count({n, a}))
									{
										a2 = Aff();
										a2.bad = true; // the scalar trips after the kernel write it again (checked below)
									}
									else if (!AffOf(*p, n, a, a2))
									{
										why = "leave vi not affine";
										return nullptr;
									}
									viCur[static_cast<u16>(x)] = a2;
								}
								else if (IsFlagVar(x) || x == var::MEM || x == var::VIBACKUP)
								{
									if (x == var::VIBACKUP && f.insts[a].op != Op::LiveIn)
									{
										why = "vi backup written";
										return nullptr;
									}
								}
								else if (x == var::XGKADDR)
								{
									if (f.insts[a].op != Op::LiveIn)
									{
										why = "xgkick";
										return nullptr;
									}
								}
							}
							break;
						}
						case Op::FlagRead:
						{
							const LOp op = static_cast<LOp>(in.sub);
							if (op != LOp::FMAND && op != LOp::FMEQ && op != LOp::FMOR)
							{
								why = "flagread kind";
								return nullptr;
							}
							const Ref fr = RefOf(*p, n, in.args[0], 0);
							const bool macOp = fr.k == RK::Op && p->fns[fr.node]->insts[fr.id].op == Op::MacFlags;
							if (!macOp && !(fr.k == RK::In && IsMacVar(fr.var)))
							{
								why = "flagread source";
								return nullptr;
							}
							Aff b;
							if (perTrip(n, in.args[1]))
								b.bad = true;
							else if (!AffOf(*p, n, in.args[1], b))
							{
								why = "flagread vi";
								return nullptr;
							}
							p->viOp[{n, v}] = b;
							p->vint.insert({n, v});
							p->steps.push_back({SK::FlagRd, static_cast<u8>(n), v});
							break;
						}
						case Op::Mtir:
						{
							const Ref r = RefOf(*p, n, in.args[0], DecodeLower(in.word).fsf);
							if (r.k == RK::None)
							{
								why = "mtir source";
								return nullptr;
							}
							p->vint.insert({n, v});
							p->steps.push_back({SK::Mtir, static_cast<u8>(n), v});
							break;
						}
						case Op::StoreI:
						{
							Aff a, b;
							if (!AffOf(*p, n, in.args[1], a))
							{
								why = "isw address not affine";
								return nullptr;
							}
							a.c += in.imm;
							if (perTrip(n, in.args[2]))
								b.bad = true;
							else if (!AffOf(*p, n, in.args[2], b))
							{
								why = "isw value";
								return nullptr;
							}
							if (!p->desc)
								p->desc = new Desc();
							if (p->desc->mems.size() >= 16)
							{
								why = "too many memory accesses";
								return nullptr;
							}
							p->memIdx[{n, v}] = static_cast<int>(p->desc->mems.size());
							p->desc->mems.push_back({true, a, in.mask});
							p->viOp[{n, v}] = b;
							p->steps.push_back({SK::StoreI, static_cast<u8>(n), v});
							break;
						}
						case Op::Move: // its lanes are its source's (RefOf)
							break;
						default:
							if (IsFlagOp(in.op))
							{
								if (in.op == Op::ClipUpd && std::getenv("PCSX2_VU_VECDUMP"))
									std::fprintf(stderr, "[vec] clip in loop\n");
								break;
							}
							why = std::string("op ") + OpName(in.op);
							return nullptr;
					}
				}
			}
			if (!p->desc || p->desc->conds.size() != static_cast<size_t>(N))
			{
				why = "conds";
				return nullptr;
			}
			// VI: invariant, or stepping each trip by an amount made of invariant VI
			Desc& d = *p->desc;
			bool invVI[16] = {};
			for (int r = 1; r < 16; r++)
				invVI[r] = viCur[static_cast<u16>(var::VI(r))].Identity(r);
			for (int r = 1; r < 16; r++)
			{
				if (invVI[r])
					continue;
				const Aff& a = viCur[static_cast<u16>(var::VI(r))];
				if (a.bad || (a.coef[r] == 0 && !p->readStart.count(r)))
				{
					// a VI each trip writes before any read (a per-trip value, or one made from other
					// VI): the scalar trips after the kernel write it again
					if (p->readStart.count(r))
					{
						if (!carVI.count(r))
							needVI.insert(r); // a retry may carry it as a lane variable
						why = "per-trip vi carried";
						return nullptr;
					}
					continue;
				}
				if (a.coef[r] != 1)
				{
					why = "vi not an induction";
					return nullptr;
				}
				for (int q = 1; q < 16; q++)
					if (q != r && a.coef[q] && !invVI[q])
					{
						why = "vi step not invariant";
						return nullptr;
					}
				d.indVar[d.nInd] = static_cast<s8>(r);
				d.indFinal[d.nInd] = a;
				d.nInd++;
			}
			// the affine operands of per-trip integer ops must not change from trip to trip
			for (auto& [key, ops] : p->ivOps)
				for (const Aff* a : {&ops.first, &ops.second})
					if (!a->bad)
						for (int q = 1; q < 16; q++)
							if (a->coef[q] && !invVI[q])
							{
								why = "per-trip op on a stepping vi";
								return nullptr;
							}
			// lane variables: Q / P lanes and I / R are carried like the rest; I / R written: no
			for (u16 x : written)
			{
				if (x == var::R || (x == var::I && std::getenv("PCSX2_VU_VECNOI")))
				{
					why = "I/R written";
					return nullptr;
				}
				p->carVars.push_back(x);
				p->finalOf[x] = envCur[x];
				p->slotOf[x] = p->nSlots++;
			}
			// x = MAX / MINI (x, invariant) and x read by nothing else: the same value from the first
			// trip on (max(max(a, b), b) == max(a, b)), so x's start value is as good as invariant
			if (!std::getenv("PCSX2_VU_VECNOIDEM"))
			{
				std::set<u16> carSet(p->carVars.begin(), p->carVars.end());
				const auto invariantRef = [&](const Ref& r) {
					return r.k == RK::Const || r.k == RK::Vf0 || (r.k == RK::In && !carSet.count(r.var));
				};
				std::vector<u16> idem;
				for (u16 x : p->carVars)
				{
					const Ref fr = p->finalOf[x];
					if (fr.k != RK::Op || x >= 128)
						continue;
					const Inst& in = p->fns[fr.node]->insts[fr.id];
					if (in.op != Op::Fmac || (in.imm & 1))
						continue;
					const UpperInst u = DecodeUpper(in.word);
					const int k = fr.comp;
					if ((u.kind != FmacKind::Max && u.kind != FmacKind::Mini) || !MaskLane(in.mask, k) || k != static_cast<int>(x & 3))
						continue;
					Ref inX;
					inX.k = RK::In;
					inX.var = x;
					const Ref fs = RefOf(*p, fr.node, in.args[k], k);
					const Ref ft = u.form == FtForm::Reg ? RefOf(*p, fr.node, in.args[4 + k], k)
								 : u.form == FtForm::Bc  ? RefOf(*p, fr.node, in.args[4], in.lane)
														 : RefOf(*p, fr.node, in.args[4], 0);
					if (!((fs == inX && invariantRef(ft)) || (ft == inX && invariantRef(fs))))
						continue;
					// In(x): read once only, by this lane
					int uses = 0;
					for (const Step& st : p->steps)
						ForEachUse(*p, st, [&](const Ref& r) { uses += r == inX; });
					for (u16 y : p->carVars)
						uses += p->finalOf[y] == inX;
					if (uses == 1)
						idem.push_back(x);
				}
				for (u16 x : idem)
				{
					p->carVars.erase(std::find(p->carVars.begin(), p->carVars.end(), x));
					p->finalOf.erase(x);
				}
				p->slotOf.clear();
				p->nSlots = 0;
				for (u16 x : p->carVars)
					p->slotOf[x] = p->nSlots++;
			}
			// x written from invariants only, and read by a trip before it is written: settled after one trip
			if (!(vuOffBits() & 16777216))
			{
				std::set<u16> carSet(p->carVars.begin(), p->carVars.end());
				Ref inX;
				inX.k = RK::In;
				const auto isRead = [&](u16 x) {
					inX.var = x;
					bool r1 = false;
					for (const Step& st : p->steps)
						ForEachUse(*p, st, [&](const Ref& r) { r1 = r1 || r == inX; });
					for (const auto& [y, f] : p->finalOf)
						r1 = r1 || (y != x && f == inX);
					return r1;
				};
				// (as the emission hoists: FMACs and conversions of invariants)
				std::function<bool(const Ref&, int)> fixed = [&](const Ref& r, int depth) -> bool {
					if (r.k == RK::Const || r.k == RK::Vf0)
						return true;
					if (r.k == RK::In)
						return IsLaneVar(r.var) && !carSet.count(r.var);
					if (r.k != RK::Op || depth > 8)
						return false;
					const Op op = p->fns[r.node]->insts[r.id].op;
					if (op != Op::Fmac && op != Op::Fmac2)
						return false;
					bool ok = false, all = true;
					for (const Step& st : p->steps)
						if ((st.k == SK::Fmac || st.k == SK::Fmac2) && st.node == r.node && st.id == r.id)
						{
							ok = true;
							ForEachUse(*p, st, [&](const Ref& a) { all = all && fixed(a, depth + 1); });
						}
					return ok && all;
				};
				for (bool more = true; more;)
				{
					more = false;
					for (u16 x : p->carVars)
					{
						if (!carSet.count(x) || !IsLaneVar(x) || x == var::I || x == var::R)
							continue;
						const Ref f = p->finalOf[x];
						if (f.k == RK::None || !fixed(f, 0) || !isRead(x))
							continue;
						p->settled.push_back({x, f});
						carSet.erase(x);
						more = true;
					}
				}
				if (std::getenv("PCSX2_VU_VECDUMP"))
				{
					std::fprintf(stderr, "[vec]  settled:");
					for (const auto& st : p->settled)
						std::fprintf(stderr, " %s", var::Name(st.first).c_str());
					std::fprintf(stderr, " | carried and read:");
					for (u16 x : p->carVars)
						if (carSet.count(x) && isRead(x))
							std::fprintf(stderr, " %s<%d:%d>", var::Name(x).c_str(), static_cast<int>(p->finalOf[x].k), fixed(p->finalOf[x], 0));
					std::fprintf(stderr, "\n");
				}
				for (const auto& st : p->settled)
				{
					p->carVars.erase(std::find(p->carVars.begin(), p->carVars.end(), st.first));
					p->finalOf.erase(st.first);
				}
				p->slotOf.clear();
				p->nSlots = 0;
				for (u16 x : p->carVars)
					p->slotOf[x] = p->nSlots++;
			}
			// flag values must feed nothing but flags
			for (int n = 0; n < N; n++)
			{
				const Function& f = *fns[n];
				for (const Block& b : f.blocks)
					for (ValueId v : b.insts)
					{
						const Inst& in = f.insts[v];
						if (in.dead || IsFlagOp(in.op) || in.op == Op::Leave || in.op == Op::FlagRead) // (a flag read: checked above)
							continue;
						for (ValueId a : in.args)
							if (a && IsFlagOp(f.insts[a].op))
							{
								why = "flag value read";
								return nullptr;
							}
						for (ValueId a : in.args)
							if (a && f.insts[a].op == Op::LiveIn && IsFlagVar(f.insts[a].var) && in.op != Op::LiveIn)
							{
								why = "flag var read";
								return nullptr;
							}
					}
			}
			// MAC words: only those a flag read needs (itself, or through a carried MAC instance)
			{
				std::set<std::pair<int, ValueId>> need;
				std::set<u16> seenVar;
				std::vector<Ref> work;
				for (const Step& s : p->steps)
					if (s.k == SK::FlagRd)
						work.push_back(RefOf(*p, s.node, p->fns[s.node]->insts[s.id].args[0], 0));
				while (!work.empty())
				{
					const Ref r = work.back();
					work.pop_back();
					if (r.k == RK::Op)
						need.insert({r.node, r.id});
					else if (r.k == RK::In && IsMacVar(r.var))
					{
						if (std::find(p->carVars.begin(), p->carVars.end(), r.var) == p->carVars.end())
						{
							why = "mac start value not carried";
							return nullptr;
						}
						if (seenVar.insert(r.var).second)
							work.push_back(p->finalOf[r.var]);
					}
					else
					{
						why = "mac value";
						return nullptr;
					}
				}
				for (const auto& [n, id] : need)
				{
					const Inst& mi = p->fns[n]->insts[id];
					const ValueId src = mi.args[0];
					size_t at = p->steps.size();
					for (size_t i = 0; i < p->steps.size(); i++)
						if (p->steps[i].k == SK::Fmac && p->steps[i].node == n && p->steps[i].id == src)
							at = i;
					if (at == p->steps.size())
					{
						why = "mac source";
						return nullptr;
					}
					p->steps.insert(p->steps.begin() + at + 1, Step{SK::MacF, static_cast<u8>(n), id});
				}
			}
			// stages
			std::map<std::pair<int, ValueId>, int> stOf;
			std::map<u16, int> inStage; // carried input
			const auto refStage = [&](const Ref& r) -> int {
				if (r.k == RK::In)
				{
					auto it = inStage.find(r.var);
					return it == inStage.end() ? 0 : it->second;
				}
				if (r.k == RK::Op)
				{
					auto it = stOf.find({r.node, r.id});
					return it == stOf.end() ? 0 : it->second;
				}
				return 0;
			};
			for (int iter = 0; iter < 64; iter++)
			{
				bool changed = false;
				for (Step& s : p->steps)
				{
					int st = 0;
					ForEachUse(*p, s, [&](const Ref& r) { st = std::max(st, refStage(r)); });
					if (stOf[{s.node, s.id}] != st)
					{
						stOf[{s.node, s.id}] = st;
						changed = true;
					}
				}
				for (u16 x : p->carVars)
				{
					const int st = refStage(p->finalOf[x]) + 1;
					if (inStage[x] != st)
					{
						inStage[x] = st;
						changed = true;
					}
				}
				if (!changed)
					break;
				if (iter == 63)
				{
					why = "recurrence";
					for (auto& [x, st] : inStage)
						if (st > 32)
							why += " " + ir::var::Name(x);
					return nullptr;
				}
			}
			for (auto& [x, st] : inStage)
				if (st > 32)
				{
					why = "recurrence " + ir::var::Name(x);
					return nullptr;
				}
			// carries: only those read at trip start (an In ref used by an op or a final)
			std::set<u16> readIn;
			for (Step& s : p->steps)
				ForEachUse(*p, s, [&](const Ref& r) {
					if (r.k == RK::In)
						readIn.insert(r.var);
				});
			for (u16 x : p->carVars)
				if (p->finalOf[x].k == RK::In)
					readIn.insert(p->finalOf[x].var);
			for (const auto& st : p->settled)
				if (st.second.k == RK::In)
					readIn.insert(st.second.var);
			for (u16 x : readIn)
			{
				if (std::find(p->carVars.begin(), p->carVars.end(), x) == p->carVars.end())
				{
					if (IsViVar(x) || IsMacVar(x))
					{
						if (IsViVar(x))
							needVI.insert(-static_cast<int>(x - var::VI(0))); // never written: not a carried one (a retry)
						why = "integer lane read, never written";
						return nullptr;
					}
					p->invVars.push_back(x);
				}
			}
			u32 order = 0;
			for (Step& s : p->steps)
			{
				s.stage = stOf[{s.node, s.id}];
				s.order = order++;
			}
			for (u16 x : p->carVars)
				if (readIn.count(x))
				{
					Step c;
					c.k = SK::Carry;
					c.var = x;
					c.stage = inStage[x];
					c.order = 0; // before the stage's operations
					p->steps.push_back(c);
				}
			std::stable_sort(p->steps.begin(), p->steps.end(), [](const Step& a, const Step& b) {
				if (a.stage != b.stage)
					return a.stage < b.stage;
				if ((a.k == SK::Carry) != (b.k == SK::Carry))
					return a.k == SK::Carry;
				return a.order < b.order;
			});
			// loads and stores keep their relative order inside a stage only; across stages a store
			// may move before a load of a later stage: the helper's check covers the group as a whole
			// (every load before every store) only if no store comes before a load here.
			bool seenStore = false;
			for (const Step& s : p->steps)
			{
				if (s.k == SK::Store || s.k == SK::StoreI)
					seenStore = true;
				if ((s.k == SK::Load || s.k == SK::LoadI) && seenStore)
				{
					why = "store before load";
					return nullptr;
				}
			}
			p->slots = static_cast<u8*>(std::aligned_alloc(16, std::max(16, p->nSlots * 16)));
			return p.release();
		}

		// ---- emission

		int ClampTypeOf(const UpperInst& u)
		{
			constexpr int cFt = 1, cFs = 2;
			const bool ps = u.mask == 0xf;
			switch (u.op)
			{
				case UOp::SUB: case UOp::SUBi: case UOp::SUBq: case UOp::SUBbc:
					return ps ? (cFs | cFt) : 0;
				case UOp::MUL: case UOp::MULi: case UOp::MULq: case UOp::MULbc:
					return ps ? (cFs | cFt) : cFs;
				case UOp::MULAbc:
					return (u.bc == 3) ? (ps ? (cFs | cFt) : cFs) : cFs;
				case UOp::MADDbc:
				case UOp::MADDAbc:
					return cFs;
				default:
					return 0;
			}
		}

		// The values a step reads, exactly as the emitter fetches them.
		template <typename F>
		static void ForEachUse(const Plan& p, const Step& s, F&& fn)
		{
			if (s.k == SK::Carry)
				return;
			const Function& f = *p.fns[s.node];
			const Inst& in = f.insts[s.id];
			switch (s.k)
			{
				case SK::Fmac:
				{
					const UpperInst u = DecodeUpper(in.word);
					for (int k = 0; k < 4; k++)
					{
						if (!MaskLane(in.mask, k) || (in.imm & 1))
							continue;
						fn(RefOf(p, s.node, in.args[k], k));
						if (u.form == FtForm::Reg)
							fn(RefOf(p, s.node, in.args[4 + k], k));
						else if (u.form == FtForm::Bc)
							fn(RefOf(p, s.node, in.args[4], in.lane));
						else
							fn(RefOf(p, s.node, in.args[4], 0));
						if (u.kind == FmacKind::Madd || u.kind == FmacKind::Msub)
							fn(RefOf(p, s.node, in.args[8 + k], k));
					}
					break;
				}
				case SK::Fmac2:
					for (int k = 0; k < 4; k++)
						if (MaskLane(in.mask, k))
							fn(RefOf(p, s.node, in.args[k], k));
					break;
				case SK::Div:
				{
					const LowerInst l = DecodeLower(in.word);
					fn(RefOf(p, s.node, in.args[0], l.fsf));
					fn(RefOf(p, s.node, in.args[1], l.ftf));
					break;
				}
				case SK::Store:
					for (int k = 0; k < 4; k++)
						if (MaskLane(in.mask, k))
							fn(RefOf(p, s.node, in.args[2 + k], k));
					break;
				case SK::IAluV:
				{
					const auto& ops = p.ivOps.at({s.node, s.id});
					if (ops.first.bad)
						fn(RefOf(p, s.node, in.args[0], 0));
					if (ops.second.bad)
						fn(RefOf(p, s.node, in.args[1], 0));
					break;
				}
				case SK::Mfir:
					fn(RefOf(p, s.node, in.args[0], 0));
					break;
				case SK::MacF:
				{
					const Inst& src = f.insts[in.args[0]];
					for (int k = 0; k < 4; k++)
						if (MaskLane(in.mask, k) && MaskLane(src.mask, k))
							fn(RefOf(p, s.node, in.args[0], k));
					break;
				}
				case SK::FlagRd:
					fn(RefOf(p, s.node, in.args[0], 0));
					if (p.viOp.at({s.node, s.id}).bad)
						fn(RefOf(p, s.node, in.args[1], 0));
					break;
				case SK::Mtir:
					fn(RefOf(p, s.node, in.args[0], DecodeLower(in.word).fsf));
					break;
				case SK::StoreI:
					if (p.viOp.at({s.node, s.id}).bad)
						fn(RefOf(p, s.node, in.args[2], 0));
					break;
				default:
					break;
			}
		}

		constexpr u32 kPool = 0xFFFFFFFFu & ~((1u << kCMax) | (1u << kCMin) | (1u << kPQ));

		class Emitter
		{
		public:
			Emitter(Plan& p, const LowerEnv& env, int invBudget)
				: p_(p)
				, env_(env)
				, invBudget_(invBudget)
			{
			}
			bool Emit(std::string& why);

		private:
			Plan& p_;
			const LowerEnv& env_;
			int invBudget_;
		public:
			int maxBody_ = 1 << 30; // a group's code must cost less (four scalar trips)
		private:
			u32 free_ = kPool;
			std::map<std::pair<int, std::pair<ValueId, int>>, int> regOf_; // (node,(id,comp)) -> reg
			std::map<u16, int> inReg_;                                     // carried input -> reg
			std::set<u16> inv_;          // invariant lane variables
			int absReg_ = -1;            // FTOI's saturation constant, once loaded
			std::map<std::pair<int, ValueId>, int> pack_; // a hoisted step's components, one per element
			std::map<int, int> aos_;     // invariant register group (VF / ACC 1..32, 40 PQ, 41 I, 42 R, 0 VF0) -> reg
			std::map<int, int> aosCl_;   // its clamped copy
			std::set<int> clampOnUse_;   // groups kept raw only: clamped into a temporary where used
			std::set<int> streamed_;     // groups not kept: loaded (and clamped) where used
			std::map<int, int> clSlot_;  // a streamed group's clamped copy: its slot in the NEON backup area
			std::vector<int> stepTemps_; // temporaries freed at the end of the step
			std::map<std::pair<int, bool>, int> stepCache_; // (group, clamped) -> its temporary this step
			static int GroupOf(u16 x, int& elem)
			{
				if (x < 132)
				{
					elem = x & 3;
					return static_cast<int>(VecHomeOf(x));
				}
				if (x >= var::QL0 && x <= var::PL1)
				{
					elem = x - var::QL0;
					return 40;
				}
				elem = 0;
				return x == var::I ? 41 : 42;
			}
			// An invariant operand as (register, element), clamped if asked.
			bool InvElem(const Ref& r, bool clamp, int& reg, int& elem)
			{
				clamp = clamp && !p_.Clean(r);
				int g;
				if (r.k == RK::Op)
				{
					auto pk = pack_.find({r.node, r.id});
					if (pk == pack_.end() || clamp)
						return false;
					reg = pk->second;
					elem = r.comp;
					return true;
				}
				if (r.k == RK::Vf0)
				{
					g = 0;
					elem = r.comp;
				}
				else if (r.k == RK::In && inv_.count(r.var))
					g = GroupOf(r.var, elem);
				else
					return false;
				if (streamed_.count(g) || (clamp && clampOnUse_.count(g)))
				{
					auto c = stepCache_.find({g, clamp});
					if (c != stepCache_.end())
					{
						reg = c->second;
						return true;
					}
				}
				if (streamed_.count(g) && clamp && clSlot_.count(g))
				{
					const int t = Alloc();
					stepCache_[{g, clamp}] = t;
					armAsm->Ldr(Q(t), a64::MemOperand(xFlag, env_.offNeonBackup + clSlot_[g] * 16));
					stepTemps_.push_back(t);
					reg = t;
					return true;
				}
				if (streamed_.count(g))
				{
					const int t = Alloc();
					stepCache_[{g, clamp}] = t;
					if (g == 0)
						armAsm->Ldr(Q(t), a64::MemOperand(xState, kOffVF));
					else if (g <= 32)
						armAsm->Ldr(Q(t), a64::MemOperand(xState, BoundaryLoc(VecVar(g), env_).off));
					else
						armAsm->Ldr(S(t), a64::MemOperand(xState, BoundaryLoc(g == 41 ? var::I : var::R, env_).off));
					if (clamp)
					{
						armAsm->Fminnm(V(t).V4S(), V(t).V4S(), V(kCMax).V4S());
						armAsm->Fmaxnm(V(t).V4S(), V(t).V4S(), V(kCMin).V4S());
					}
					stepTemps_.push_back(t);
					reg = t;
					return true;
				}
				if (clamp && clampOnUse_.count(g))
				{
					const int t = Alloc();
					stepCache_[{g, clamp}] = t;
					armAsm->Fminnm(V(t).V4S(), V(aos_[g]).V4S(), V(kCMax).V4S());
					armAsm->Fmaxnm(V(t).V4S(), V(t).V4S(), V(kCMin).V4S());
					stepTemps_.push_back(t);
					reg = t;
					return true;
				}
				auto& m = clamp ? aosCl_ : aos_;
				auto it = m.find(g);
				if (it == m.end())
				{
					fail_ = true;
					why_ = "invariant group missing: g" + std::to_string(g) + (clamp ? " clamped" : "") + " at step " + std::to_string(cur_);
					return false;
				}
				reg = it->second;
				return true;
			}
			std::map<std::pair<int, std::pair<ValueId, int>>, int> lastUse_;
			std::map<u16, int> inLast_;
			int cur_ = 0;
			bool fail_ = false;
			std::string why_;

			int Alloc()
			{
				if (!free_)
				{
					fail_ = true;
					why_ = "out of NEON registers at step " + std::to_string(cur_) + " aos " + std::to_string(aos_.size()) + " cl " +
						   std::to_string(aosCl_.size()) + " clu " + std::to_string(clampOnUse_.size()) + " pack " + std::to_string(pack_.size()) +
						   " vals " + std::to_string(regOf_.size()) + " ins " + std::to_string(inReg_.size()) + " tmps " + std::to_string(stepTemps_.size());
					return 0;
				}
				const int r = Ctz(free_);
				free_ &= ~(1u << r);
				return r;
			}
			int AllocRun(int n)
			{
				// (a register list may wrap from v31 to v0)
				for (int r = 0; r < 32; r++)
				{
					bool ok = true;
					for (int i = 0; i < n; i++)
						ok &= ((free_ >> ((r + i) & 31)) & 1) != 0;
					if (ok)
					{
						for (int i = 0; i < n; i++)
							free_ &= ~(1u << ((r + i) & 31));
						return r;
					}
				}
				// defragment: move values out of a window of n pool registers
				for (int r = 0; r < 32; r++)
				{
					std::vector<int> occ;
					bool ok = true;
					for (int i = 0; i < n && ok; i++)
					{
						const int q = (r + i) & 31;
						if ((free_ >> q) & 1)
							continue;
						if (!((kPool >> q) & 1))
						{
							ok = false;
							break;
						}
						bool movable = false;
						for (auto& e : regOf_)
							movable |= e.second == q;
						for (auto& e : inReg_)
							movable |= e.second == q;
						ok = movable;
						occ.push_back(q);
					}
					if (!ok)
						continue;
					u32 win = 0;
					for (int i = 0; i < n; i++)
						win |= 1u << ((r + i) & 31);
					if (__builtin_popcount(free_ & ~win) < static_cast<int>(occ.size()))
						continue;
					for (int q : occ)
					{
						const int t = __builtin_ctz(free_ & ~win);
						free_ &= ~(1u << t);
						armAsm->Mov(V(t).V16B(), V(q).V16B());
						for (auto& e : regOf_)
							if (e.second == q)
								e.second = t;
						for (auto& e : inReg_)
							if (e.second == q)
								e.second = t;
						free_ |= 1u << q;
					}
					for (int i = 0; i < n; i++)
						free_ &= ~(1u << ((r + i) & 31));
					return r;
				}
				fail_ = true;
				why_ = "no register run of " + std::to_string(n) + " at step " + std::to_string(cur_) + " free " + std::to_string(__builtin_popcount(free_)) +
				   " aos " + std::to_string(aos_.size()) + " cl " + std::to_string(aosCl_.size()) + " pack " + std::to_string(pack_.size()) +
				   " vals " + std::to_string(regOf_.size()) + " ins " + std::to_string(inReg_.size());
				return 0;
			}
			void Free(int r) { free_ |= 1u << r; }

			// A NEON register holding Ref r for all four trips (temp: must be freed by the caller
			// when *tmp is set).
			int Get(const Ref& r, bool& tmp, bool clamp = false);
			void Release(const Ref& r);
			void Def(int node, ValueId id, int comp, int reg) { regOf_[{node, {id, comp}}] = reg; }
			// An invariant VI form, broadcast into a new register (the caller frees it).
			int InvInt(const Aff& af)
			{
				armAsm->Mov(a64::w16, af.c);
				for (int q = 1; q < 16; q++)
					for (int m = 0; m < std::abs(static_cast<int>(af.coef[q])); m++)
					{
						armAsm->Ldrh(a64::w17, a64::MemOperand(xState, kOffVI + q * kViStride));
						if (af.coef[q] > 0)
							armAsm->Add(a64::w16, a64::w16, a64::w17);
						else
							armAsm->Sub(a64::w16, a64::w16, a64::w17);
					}
				const int t = Alloc();
				armAsm->Dup(V(t).V4S(), a64::w16);
				return t;
			}
			void CountUses();
		};

		int Emitter::Get(const Ref& r, bool& tmp, bool clamp)
		{
			clamp = clamp && !p_.Clean(r);
			tmp = false;
			int src = -1;
			switch (r.k)
			{
				case RK::In:
				{
					int ir, ie;
					if (inv_.count(r.var))
					{
						if (!InvElem(r, clamp, ir, ie))
							return 0;
						const int t = Alloc();
						tmp = true;
						armAsm->Dup(V(t).V4S(), V(ir).V4S(), ie);
						return t;
					}
					auto it = inReg_.find(r.var);
					if (it == inReg_.end())
					{
						fail_ = true;
						why_ = "input not available: " + var::Name(r.var) + " at step " + std::to_string(cur_);
						return 0;
					}
					src = it->second;
					break;
				}
				case RK::Op:
				{
					auto pk = pack_.find({r.node, r.id});
					if (pk != pack_.end())
					{
						const int t = Alloc();
						tmp = true;
						armAsm->Dup(V(t).V4S(), V(pk->second).V4S(), r.comp);
						if (clamp)
						{
							armAsm->Fminnm(V(t).V4S(), V(t).V4S(), V(kCMax).V4S());
							armAsm->Fmaxnm(V(t).V4S(), V(t).V4S(), V(kCMin).V4S());
						}
						return t;
					}
					auto it = regOf_.find({r.node, {r.id, r.comp}});
					if (it == regOf_.end())
					{
						fail_ = true;
						why_ = "value not available: n" + std::to_string(r.node) + " %" + std::to_string(r.id) + "." + std::to_string(r.comp) +
							   " at step " + std::to_string(cur_);
						return 0;
					}
					src = it->second;
					break;
				}
				case RK::Vf0:
				{
					int ir, ie;
					if (!InvElem(r, clamp, ir, ie))
						return 0;
					const int t = Alloc();
					tmp = true;
					armAsm->Dup(V(t).V4S(), V(ir).V4S(), ie);
					return t;
				}
				case RK::Const:
				{
					const int t = Alloc();
					tmp = true;
					armAsm->Mov(a64::w16, r.bits);
					armAsm->Dup(V(t).V4S(), a64::w16);
					if (clamp)
					{
						armAsm->Fminnm(V(t).V4S(), V(t).V4S(), V(kCMax).V4S());
						armAsm->Fmaxnm(V(t).V4S(), V(t).V4S(), V(kCMin).V4S());
					}
					return t;
				}
				default:
					fail_ = true;
					why_ = "bad ref";
					return 0;
			}
			if (!clamp)
				return src;
			const int t = Alloc();
			tmp = true;
			armAsm->Fminnm(V(t).V4S(), V(src).V4S(), V(kCMax).V4S());
			armAsm->Fmaxnm(V(t).V4S(), V(t).V4S(), V(kCMin).V4S());
			return t;
		}

		bool Emitter::Emit(std::string& why)
		{
			Plan& p = p_;
			Desc& d = *p.desc;
			// loads sink to just before their first reader (never past a store): shorter live ranges
			static const bool noSink = std::getenv("PCSX2_VU_VECNOSINK") != nullptr;
			std::vector<char> sunk(p.steps.size(), 0); // each step moves at most once
			for (size_t i = 0; i < p.steps.size() && !noSink; i++)
			{
				if ((p.steps[i].k != SK::Load && p.steps[i].k != SK::Carry) || sunk[i])
					continue;
				const Step ld = p.steps[i];
				const bool isCarry = ld.k == SK::Carry;
				const auto readsIt = [&](const Ref& r) {
					return isCarry ? (r.k == RK::In && r.var == ld.var) : (r.k == RK::Op && r.node == ld.node && r.id == ld.id);
				};
				size_t to = i;
				for (size_t j = i + 1; j < p.steps.size(); j++)
				{
					const Step& s = p.steps[j];
					bool reads = s.k == SK::Store && !isCarry;
					if (s.k == SK::Carry)
						reads |= readsIt(p.finalOf.at(s.var));
					else
						ForEachUse(p, s, [&](const Ref& r) { reads |= readsIt(r); });
					if (reads)
						break;
					to = j;
				}
				if (to > i)
				{
					p.steps.erase(p.steps.begin() + i);
					p.steps.insert(p.steps.begin() + to, ld);
					sunk.erase(sunk.begin() + i);
					sunk.insert(sunk.begin() + to, 1);
					i--; // the step now at i is unvisited
				}
			}
			const a64::Register xMem = a64::x15, xSlots = a64::x14, wCount = a64::w13;
			int nextG = 0;
			const auto gReg = [&]() -> int {
				static const int pool[] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12};
				if (nextG >= 12)
				{
					fail_ = true;
					why_ = "out of general registers";
					return 0;
				}
				return pool[nextG++];
			};
			armAsm->Mov(wCount, a64::w0); // the helper's group count, before w0 is reused
			armAsm->Add(xMem, xState, kVU1MemFromState);
			armMoveAddressToReg(xSlots, p.slots);
			// per memory step: its address at the group's first trip and per trip (from the helper)
			// per memory step: a pointer walked by post-index (base at the group's first trip), and
			// the per-trip stride in bytes, shared by accesses that step alike
			std::map<std::pair<int, ValueId>, std::pair<int, int>> addrReg; // (pointer reg, stride reg)
			std::map<s32, int> strideRegOf;
			armMoveAddressToReg(a64::x17, &d);
			for (const Step& s : p.steps)
				if (s.k == SK::Load || s.k == SK::Store || s.k == SK::LoadI || s.k == SK::StoreI)
				{
					const int i = p.memIdx[{s.node, s.id}];
					const Aff& a = d.mems[i].addr;
					// the stride's key: its VI coefficients (the same coefficients give the same stride)
					s32 key = 0;
					for (int q = 0; q < d.nInd; q++)
						key = key * 31 + a.coef[d.indVar[q]] + 7;
					const int rb = gReg();
					armAsm->Ldr(a64::w16, a64::MemOperand(a64::x17, static_cast<s32>(offsetof(Desc, memA) + 4 * i)));
					armAsm->Add(X(rb), xMem, a64::Operand(a64::w16, a64::UXTW, 4));
					if (!strideRegOf.count(key))
					{
						const int rs = gReg();
						strideRegOf[key] = rs;
						armAsm->Ldrsw(X(rs), a64::MemOperand(a64::x17, static_cast<s32>(offsetof(Desc, memS) + 4 * i)));
						armAsm->Lsl(X(rs), X(rs), 4);
					}
					addrReg[{s.node, s.id}] = {rb, strideRegOf[key]};
				}
			if (fail_)
			{
				why = why_;
				return false;
			}
			// invariant registers whole (and clamped copies where an operation clamps them), VF0 among them
			{
				for (u16 x : p.invVars)
					inv_.insert(x);
				std::map<int, int> need; // group -> bit 1 raw, bit 2 clamped
				std::map<int, int> uses;
				for (u16 x : p.carVars) // finals stored as they are (a carried lane copied from an invariant one)
				{
					const Ref& f = p.finalOf[x];
					int e;
					if (f.k == RK::Vf0)
						need[0] |= 1;
					else if (f.k == RK::In && inv_.count(f.var))
						need[GroupOf(f.var, e)] |= 1;
				}
				for (const auto& st : p.settled) // compared as they are
				{
					int e;
					if (st.second.k == RK::Vf0)
						need[0] |= 1;
					else if (st.second.k == RK::In && inv_.count(st.second.var))
						need[GroupOf(st.second.var, e)] |= 1;
				}
				for (const Step& s : p.steps)
				{
					if (s.k == SK::Carry)
						continue;
					const Function& f = *p.fns[s.node];
					const Inst& in = f.insts[s.id];
					int ct = 0;
					if (s.k == SK::Fmac)
						ct = env_.clampOverflow ? ClampTypeOf(DecodeUpper(in.word)) : 0;
					const UpperInst u = DecodeUpper(in.word);
					int idx = 0;
					ForEachUse(p, s, [&](const Ref& r) {
						// Fmac order per lane: fs, ft[, acc]
						bool cl = false;
						if (s.k == SK::Fmac)
						{
							const int per = (u.kind == FmacKind::Madd || u.kind == FmacKind::Msub) ? 3 : 2;
							const int pos = idx % per;
							cl = (pos == 0 && (ct & 2)) || (pos == 1 && (ct & 1));
						}
						idx++;
						cl = cl && !p.Clean(r);
						int e, g = -1;
						if (r.k == RK::Vf0)
							g = 0;
						else if (r.k == RK::In && inv_.count(r.var))
							g = GroupOf(r.var, e);
						if (g >= 0)
						{
							need[g] |= cl ? 2 : 1;
							uses[g]++;
						}
					});
				}
				// the most used groups stay in registers; the rest are loaded where used
				{
					const int budget = invBudget_;
					std::vector<std::pair<int, int>> order; // (uses, group)
					for (auto [g, bits] : need)
						if (g != 40)
							order.push_back({uses[g], g});
					std::sort(order.rbegin(), order.rend());
					int held = 0;
					for (auto [n, g] : order)
					{
						const int cost = (need[g] & 3) == 3 ? 1 : 1;
						if (held + cost <= budget)
							held += cost;
						else
							streamed_.insert(g);
					}
				}
				// streamed groups read clamped: clamped once here, into the NEON backup area (free
				// between the helper call and the loads of the homes)
				if (!std::getenv("PCSX2_VU_VECNOCLSLOT"))
					for (int g : streamed_)
						if ((need[g] & 2) && g != 40 && static_cast<int>(clSlot_.size()) < 28)
						{
							const int k = static_cast<int>(clSlot_.size());
							const int t = Alloc();
							if (g == 0)
								armAsm->Ldr(Q(t), a64::MemOperand(xState, kOffVF));
							else if (g <= 32)
								armAsm->Ldr(Q(t), a64::MemOperand(xState, BoundaryLoc(VecVar(g), env_).off));
							else
								armAsm->Ldr(S(t), a64::MemOperand(xState, BoundaryLoc(g == 41 ? var::I : var::R, env_).off));
							armAsm->Fminnm(V(t).V4S(), V(t).V4S(), V(kCMax).V4S());
							armAsm->Fmaxnm(V(t).V4S(), V(t).V4S(), V(kCMin).V4S());
							armAsm->Str(Q(t), a64::MemOperand(xFlag, env_.offNeonBackup + k * 16));
							Free(t);
							clSlot_[g] = k;
						}
				for (auto [g, bits] : need)
				{
					if (streamed_.count(g))
						continue;
					int r;
					if (g == 40)
						r = kPQ;
					else
					{
						r = Alloc();
						if (g == 0)
							armAsm->Ldr(Q(r), a64::MemOperand(xState, kOffVF));
						else if (g <= 32)
							armAsm->Ldr(Q(r), a64::MemOperand(xState, BoundaryLoc(VecVar(g), env_).off));
						else
							armAsm->Ldr(S(r), a64::MemOperand(xState, BoundaryLoc(g == 41 ? var::I : var::R, env_).off));
					}
					static const bool keepBoth = std::getenv("PCSX2_VU_VECKEEPCL") != nullptr;
					if ((bits & 3) == 3 && !keepBoth)
						clampOnUse_.insert(g);
					else if (bits & 2)
					{
						const int c = (bits & 1) || g == 40 ? Alloc() : r;
						armAsm->Fminnm(V(c).V4S(), V(r).V4S(), V(kCMax).V4S());
						armAsm->Fmaxnm(V(c).V4S(), V(c).V4S(), V(kCMin).V4S());
						aosCl_[g] = c;
					}
					if ((bits & 1) || clampOnUse_.count(g))
						aos_[g] = r;
				}
			}
			// carry slots: lane 3 = the value before the first trip (only where a carry reads it)
			std::set<u16> carried;
			for (const Step& s : p.steps)
				if (s.k == SK::Carry)
					carried.insert(s.var);
			for (u16 x : p.carVars)
			{
				if (!carried.count(x))
					continue;
				const int sl = p.slotOf[x];
				if (x >= var::QL0 && x <= var::PL1)
					armAsm->Mov(a64::w16, V(kPQ).V4S(), static_cast<int>(x - var::QL0));
				else
				{
					const MemLoc m = BoundaryLoc(x, env_);
					const a64::MemOperand mo(*m.base, (x < 132) ? m.off + static_cast<s32>(x & 3) * 4 : m.off);
					if (m.size == 2)
						armAsm->Ldrh(a64::w16, mo); // a VI
					else
						armAsm->Ldr(a64::w16, mo);
				}
				armAsm->Str(a64::w16, a64::MemOperand(xSlots, sl * 16 + 12));
			}
			if (fail_)
			{
				why = why_;
				return false;
			}
			// last uses (in step order) of every value, for freeing
			std::map<std::pair<int, std::pair<ValueId, int>>, int> last;
			std::map<u16, int> lastIn;
			const auto noteUse = [&](const Ref& r, int at) {
				if (r.k == RK::Op)
				{
					int& l = last[{r.node, {r.id, r.comp}}];
					l = std::max(l, at);
				}
				else if (r.k == RK::In && p.slotOf.count(r.var))
				{
					int& l = lastIn[r.var];
					l = std::max(l, at);
				}
			};
			for (size_t si = 0; si < p.steps.size(); si++)
			{
				const Step& s = p.steps[si];
				if (s.k == SK::Carry)
				{
					noteUse(p.finalOf[s.var], static_cast<int>(si));
					continue;
				}
				ForEachUse(p, s, [&](const Ref& r) { noteUse(r, static_cast<int>(si)); });
			}
			// each final goes to its slot as soon as it exists and its carry (which reads the
			// slot's previous value) is done
			const int endAt = static_cast<int>(p.steps.size());
			std::map<std::pair<int, ValueId>, int> defAt;
			std::map<u16, int> carryAt;
			for (size_t si = 0; si < p.steps.size(); si++)
			{
				const Step& s = p.steps[si];
				if (s.k == SK::Carry)
					carryAt[s.var] = static_cast<int>(si);
				else
					defAt[{s.node, s.id}] = static_cast<int>(si);
			}
			std::map<int, std::vector<u16>> storeAt;
			// a lane variable no trip reads before writing it is written again by the scalar trips that
			// follow the kernel (at least one whole trip): its kernel value is never needed
			static const bool keepAll = std::getenv("PCSX2_VU_VECKEEPFINALS") != nullptr;
			for (u16 x : p.carVars)
			{
				if (!carried.count(x) && !keepAll)
					continue;
				const Ref& f = p.finalOf[x];
				int at = -1;
				if (f.k == RK::Op)
					at = defAt.at({f.node, f.id});
				else if (f.k == RK::In && carryAt.count(f.var))
					at = carryAt[f.var];
				if (carryAt.count(x))
					at = std::max(at, carryAt[x]);
				storeAt[at].push_back(x);
				noteUse(f, std::max(at, 0));
			}
			const auto storeFinals = [&](int at) {
				auto it = storeAt.find(at);
				if (it == storeAt.end())
					return;
				for (u16 x : it->second)
				{
					bool t;
					const int r = Get(p.finalOf[x], t);
					armAsm->Str(V(r), a64::MemOperand(xSlots, p.slotOf[x] * 16));
					if (t)
						Free(r);
				}
			};

			// steps reading only invariants (or such steps): computed once, before the loop
			static const bool noHoist = std::getenv("PCSX2_VU_VECNOHOIST") != nullptr;
			std::vector<char> hoist(p.steps.size(), 0);
			std::set<std::pair<int, ValueId>> hoisted;
			for (size_t si = 0; si < p.steps.size() && !noHoist; si++)
			{
				const Step& s = p.steps[si];
				if (s.k != SK::Fmac && s.k != SK::Fmac2)
					continue;
				bool ok = true;
				ForEachUse(p, s, [&](const Ref& r) {
					if (r.k == RK::Vf0 || r.k == RK::Const)
						return;
					if (r.k == RK::In && inv_.count(r.var))
						return;
					if (r.k == RK::Op && hoisted.count({r.node, r.id}))
						return;
					ok = false;
				});
				if (ok)
				{
					hoist[si] = 1;
					hoisted.insert({s.node, s.id});
				}
			}
			a64::Label loop;
			const auto freeDead = [&](int at) {
				for (auto it = regOf_.begin(); it != regOf_.end();)
				{
					auto l = last.find(it->first);
					if (hoisted.count({it->first.first, it->first.second.first}))
						++it;
					else if (l == last.end() || l->second <= at)
					{
						Free(it->second);
						it = regOf_.erase(it);
					}
					else
						++it;
				}
				for (auto it = inReg_.begin(); it != inReg_.end();)
				{
					auto l = lastIn.find(it->first);
					if (l == lastIn.end() || l->second <= at)
					{
						Free(it->second);
						it = inReg_.erase(it);
					}
					else
						++it;
				}
			};
			// lane address: x16 = mem + ((base + j * step + off) & 0x3ff) * 16
			// A lane access of the four trips: the pointer for lane j (lane offset `off` bytes into the
			// quadword); `last` = this access's final pass, which moves the step's pointer on by four trips.
			const auto lanePtr = [&](const Step& s, int off, bool last, int j) -> a64::MemOperand {
				const auto [rb, rs] = addrReg[{s.node, s.id}];
				if (off == 0 && last)
					return a64::MemOperand(X(rb), X(rs), a64::PostIndex);
				if (j == 0)
					armAsm->Add(a64::x16, X(rb), off);
				if (j == 3 && last)
					armAsm->Add(X(rb), X(rb), a64::Operand(X(rs), a64::LSL, 2));
				return a64::MemOperand(a64::x16, X(rs), a64::PostIndex);
			};
			a64::Label unsettled, settledDone;
			for (int pass = 0; pass < 2 && !fail_; pass++)
			for (size_t si = 0; si < p.steps.size() && !fail_; si++)
			{
				if (pass == 1 && si == 0)
				{
					// pack the hoisted values (each a broadcast) four to a register
					for (const auto& key : hoisted)
					{
						const int pr = Alloc();
						for (int c = 0; c < 4; c++)
						{
							auto it = regOf_.find({key.first, {key.second, c}});
							if (it == regOf_.end())
								continue;
							armAsm->Mov(V(pr).V4S(), c, V(it->second).V4S(), 0);
							Free(it->second);
							regOf_.erase(it);
						}
						pack_[key] = pr;
					}
					// the settled variables: is each entered with the value the trips give it?
					if (!p.settled.empty())
					{
						const int diff = Alloc();
						armAsm->Movi(V(diff).V4S(), 0);
						for (const auto& [x, f] : p.settled)
						{
							const int e = Alloc();
							if (x >= var::QL0 && x <= var::PL1)
								armAsm->Dup(V(e).V4S(), V(kPQ).V4S(), static_cast<int>(x - var::QL0));
							else
							{
								armAsm->Ldr(a64::w16, a64::MemOperand(xState, BoundaryLoc(x, env_).off + static_cast<s32>(x & 3) * 4));
								armAsm->Dup(V(e).V4S(), a64::w16);
							}
							bool t;
							const int r = Get(f, t);
							if (fail_)
								break;
							armAsm->Eor(V(e).V16B(), V(e).V16B(), V(r).V16B());
							armAsm->Orr(V(diff).V16B(), V(diff).V16B(), V(e).V16B());
							Free(e);
							if (t)
								Free(r);
						}
						armAsm->Mov(a64::w16, V(diff).V4S(), 0);
						Free(diff);
						if (std::getenv("PCSX2_VU_VECFORCEUNDO")) // (testing: the undo path, which captures never take by themselves)
							armAsm->Mov(a64::w16, 1);
						armAsm->Cbnz(a64::w16, &unsettled);
						// a hoisted value only this test read leaves its register
						std::set<std::pair<int, ValueId>> inLoop;
						const auto uses = [&](const Ref& r) {
							if (r.k == RK::Op)
								inLoop.insert({r.node, r.id});
						};
						for (size_t q = 0; q < p.steps.size(); q++)
							if (!hoist[q] && p.steps[q].k != SK::Carry)
								ForEachUse(p, p.steps[q], uses);
						for (u16 x : p.carVars)
							uses(p.finalOf[x]);
						for (auto it = pack_.begin(); it != pack_.end();)
							if (inLoop.count(it->first))
								++it;
							else
							{
								Free(it->second);
								it = pack_.erase(it);
							}
					}
					armAsm->Bind(&loop);
					storeFinals(-1);
				}
				if ((hoist[si] != 0) != (pass == 0))
				{
					if (pass == 1)
					{
						storeFinals(static_cast<int>(si));
						freeDead(static_cast<int>(si));
					}
					continue;
				}
				cur_ = static_cast<int>(si);
				const Step& s = p.steps[si];
				switch (s.k)
				{
					case SK::Carry:
					{
						bool t;
						const int fin = Get(p.finalOf[s.var], t);
						const int r = Alloc();
						armAsm->Ldr(V(r), a64::MemOperand(xSlots, p.slotOf[s.var] * 16));
						armAsm->Ext(V(r).V16B(), V(r).V16B(), V(fin).V16B(), 12);
						if (t)
							Free(fin);
						inReg_[s.var] = r;
						break;
					}
					case SK::Fmac:
					{
						const Function& f = *p.fns[s.node];
						const Inst& in = f.insts[s.id];
						const UpperInst u = DecodeUpper(in.word);
						const int ct = env_.clampOverflow ? ClampTypeOf(u) : 0;
						for (int k = 0; k < 4; k++)
						{
							if (!MaskLane(in.mask, k))
								continue;
							const int dst = Alloc();
							if (in.imm & 1)
							{
								armAsm->Movi(V(dst).V4S(), 0);
								Def(s.node, s.id, k, dst);
								continue;
							}
							bool t1 = false, t2 = false, t3 = false;
							const Ref fsR = RefOf(p, s.node, in.args[k], k);
							Ref ftR;
							if (u.form == FtForm::Reg)
								ftR = RefOf(p, s.node, in.args[4 + k], k);
							else if (u.form == FtForm::Bc)
								ftR = RefOf(p, s.node, in.args[4], in.lane);
							else
								ftR = RefOf(p, s.node, in.args[4], 0);
							const bool mulKind = u.kind == FmacKind::Mul || u.kind == FmacKind::Madd || u.kind == FmacKind::Msub;
							int fs = -1, ft = -1, er = -1, ee = 0;
							bool byElem = false;
							if (mulKind && InvElem(ftR, (ct & 1) != 0, er, ee) && !(fsR.k == RK::In && inv_.count(fsR.var)) && fsR.k != RK::Vf0)
							{
								fs = Get(fsR, t1, (ct & 2) != 0);
								byElem = true; // fs * ft[e]
							}
							else if (mulKind && (ct & 2) && InvElem(fsR, true, er, ee) && !(ftR.k == RK::In && inv_.count(ftR.var)) && ftR.k != RK::Vf0)
							{
								// fs clamped, so never a NaN: the product's operand order does not show
								fs = Get(ftR, t1, (ct & 1) != 0);
								byElem = true;
							}
							else
							{
								fs = Get(fsR, t1, (ct & 2) != 0);
								ft = Get(ftR, t2, (ct & 1) != 0);
							}
							fail_ = fail_; // (InvElem may have failed: checked after the step)
							int acc = -1;
							if (u.kind == FmacKind::Madd || u.kind == FmacKind::Msub)
								acc = Get(RefOf(p, s.node, in.args[8 + k], k), t3);
							const auto mul = [&](int d) {
								if (byElem)
									armAsm->Fmul(V(d).V4S(), V(fs).V4S(), S(er), ee);
								else
									armAsm->Fmul(V(d).V4S(), V(fs).V4S(), V(ft).V4S());
							};
							switch (u.kind)
							{
								case FmacKind::Add: armAsm->Fadd(V(dst).V4S(), V(fs).V4S(), V(ft).V4S()); break;
								case FmacKind::Sub: armAsm->Fsub(V(dst).V4S(), V(fs).V4S(), V(ft).V4S()); break;
								case FmacKind::Mul: mul(dst); break;
								case FmacKind::Max:
								case FmacKind::Mini:
								{
									if (!p.floatOrd.empty() && p.floatOrd[s.node][s.id] && p.Clean(fsR) && p.Clean(ftR))
									{
										if (u.kind == FmacKind::Max)
											armAsm->Fmaxnm(V(dst).V4S(), V(fs).V4S(), V(ft).V4S());
										else
											armAsm->Fminnm(V(dst).V4S(), V(fs).V4S(), V(ft).V4S());
										break;
									}
									// sign-magnitude order as signed integers (Lowerer::MaxMin); dst = fs > ft ? fs : ft
									const int b = Alloc();
									armAsm->Sshr(V(dst).V4S(), V(fs).V4S(), 31);
									armAsm->Ushr(V(dst).V4S(), V(dst).V4S(), 1);
									armAsm->Eor(V(dst).V16B(), V(dst).V16B(), V(fs).V16B());
									armAsm->Sshr(V(b).V4S(), V(ft).V4S(), 31);
									armAsm->Ushr(V(b).V4S(), V(b).V4S(), 1);
									armAsm->Eor(V(b).V16B(), V(b).V16B(), V(ft).V16B());
									if (u.kind == FmacKind::Max)
										armAsm->Cmgt(V(dst).V4S(), V(dst).V4S(), V(b).V4S());
									else
										armAsm->Cmgt(V(dst).V4S(), V(b).V4S(), V(dst).V4S());
									armAsm->Bsl(V(dst).V16B(), V(fs).V16B(), V(ft).V16B());
									Free(b);
									break;
								}
								default:
								{
									mul(dst);
									if (u.kind == FmacKind::Msub)
										armAsm->Fsub(V(dst).V4S(), V(acc).V4S(), V(dst).V4S());
									else if (u.cls == UClass::FmacB)
										armAsm->Fadd(V(dst).V4S(), V(acc).V4S(), V(dst).V4S());
									else
										armAsm->Fadd(V(dst).V4S(), V(dst).V4S(), V(acc).V4S());
									break;
								}
							}
							if (t1)
								Free(fs);
							if (t2 && ft >= 0)
								Free(ft);
							if (t3)
								Free(acc);
							Def(s.node, s.id, k, dst);
						}
						break;
					}
					case SK::Fmac2:
					{
						const Function& f = *p.fns[s.node];
						const Inst& in = f.insts[s.id];
						const UOp op = static_cast<UOp>(in.sub);
						const float* ftoi[4] = {nullptr, mVUglob.FTOI_4, mVUglob.FTOI_12, mVUglob.FTOI_15};
						const float* itof[4] = {nullptr, mVUglob.ITOF_4, mVUglob.ITOF_12, mVUglob.ITOF_15};
						for (int k = 0; k < 4; k++)
						{
							if (!MaskLane(in.mask, k))
								continue;
							bool t1;
							const int fs = Get(RefOf(p, s.node, in.args[k], k), t1);
							const int dst = Alloc();
							if (op == UOp::ABS)
								armAsm->Fabs(V(dst).V4S(), V(fs).V4S());
							else if (op >= UOp::FTOI0 && op <= UOp::FTOI15)
							{
								const int kk = static_cast<int>(op) - static_cast<int>(UOp::FTOI0);
								const int fb = vuFixedPointBits(kk);
								const bool scaled = !fb && ftoi[kk];
								const int x = scaled ? Alloc() : fs, nn = Alloc(), sat = Alloc();
								if (scaled)
								{
									armAsm->Ldr(V(x), a64::MemOperand(xGlob, G(ftoi[kk])));
									armAsm->Fmul(V(x).V4S(), V(fs).V4S(), V(x).V4S());
								}
								if (p.Clean(RefOf(p, s.node, in.args[k], k)) && !p.floatOrd.empty()) // (never a NaN: saturation is all there is)
								{
									if (fb)
										armAsm->Fcvtzs(V(dst).V4S(), V(x).V4S(), fb);
									else
										armAsm->Fcvtzs(V(dst).V4S(), V(x).V4S());
									if (scaled)
										Free(x);
									Free(nn);
									Free(sat);
									if (t1)
										Free(fs);
									Def(s.node, s.id, k, dst);
									continue;
								}
								if (absReg_ < 0)
								{
									absReg_ = Alloc();
									armAsm->Ldr(V(absReg_), a64::MemOperand(xGlob, G(&mVUglob.absclip[0])));
								}
								armAsm->Fcmeq(V(nn).V4S(), V(x).V4S(), V(x).V4S());
								armAsm->Sshr(V(sat).V4S(), V(x).V4S(), 31);
								armAsm->Eor(V(sat).V16B(), V(sat).V16B(), V(absReg_).V16B());
								if (fb)
									armAsm->Fcvtzs(V(dst).V4S(), V(x).V4S(), fb);
								else
									armAsm->Fcvtzs(V(dst).V4S(), V(x).V4S());
								armAsm->Bif(V(dst).V16B(), V(sat).V16B(), V(nn).V16B());
								if (scaled)
									Free(x);
								Free(nn);
								Free(sat);
							}
							else
							{
								const int kk = static_cast<int>(op) - static_cast<int>(UOp::ITOF0);
								if (const int fb = vuFixedPointBits(kk))
									armAsm->Scvtf(V(dst).V4S(), V(fs).V4S(), fb);
								else if (itof[kk])
								{
									const int c = Alloc();
									armAsm->Scvtf(V(dst).V4S(), V(fs).V4S());
									armAsm->Ldr(V(c), a64::MemOperand(xGlob, G(itof[kk])));
									armAsm->Fmul(V(dst).V4S(), V(dst).V4S(), V(c).V4S());
									Free(c);
								}
								else
									armAsm->Scvtf(V(dst).V4S(), V(fs).V4S());
							}
							if (t1)
								Free(fs);
							Def(s.node, s.id, k, dst);
						}
						break;
					}
					case SK::Div:
					{
						const Function& f = *p.fns[s.node];
						const Inst& in = f.insts[s.id];
						const LowerInst l = DecodeLower(in.word);
						bool t1, t2;
						const int fs = Get(RefOf(p, s.node, in.args[0], l.fsf), t1);
						const int ft = Get(RefOf(p, s.node, in.args[1], l.ftf), t2);
						const int q = Alloc(), m = Alloc(), z = Alloc();
						armAsm->Fdiv(V(q).V4S(), V(fs).V4S(), V(ft).V4S());
						if (!(in.imm & 1) && env_.clampOverflow && !(p.Clean(RefOf(p, s.node, in.args[0], l.fsf)) && p.Clean(RefOf(p, s.node, in.args[1], l.ftf))))
						{
							armAsm->Fminnm(V(q).V4S(), V(q).V4S(), V(kCMax).V4S());
							armAsm->Fmaxnm(V(q).V4S(), V(q).V4S(), V(kCMin).V4S());
						}
						armAsm->Fcmeq(V(m).V4S(), V(ft).V4S(), 0.0);
						armAsm->Eor(V(z).V16B(), V(fs).V16B(), V(ft).V16B());
						armAsm->Ushr(V(z).V4S(), V(z).V4S(), 31);
						armAsm->Shl(V(z).V4S(), V(z).V4S(), 31);
						armAsm->Orr(V(z).V16B(), V(z).V16B(), V(kCMax).V16B());
						armAsm->Bit(V(q).V16B(), V(z).V16B(), V(m).V16B());
						Free(m);
						Free(z);
						if (t1)
							Free(fs);
						if (t2)
							Free(ft);
						Def(s.node, s.id, 0, q);
						break;
					}
					case SK::Load:
					{
						const Function& f = *p.fns[s.node];
						const Inst& in = f.insts[s.id];
						int lo = 4, hi = -1;
						for (int k = 0; k < 4; k++)
							if (MaskLane(in.mask, k))
							{
								lo = std::min(lo, k);
								hi = std::max(hi, k);
							}
						const int n = hi - lo + 1;
						const int r0 = AllocRun(n);
						if (fail_)
							break;
						for (int j = 0; j < 4; j++)
						{
							const a64::MemOperand mo = lanePtr(s, lo * 4, true, j);
							switch (n)
							{
								case 1: armAsm->Ld1(V(r0).V4S(), j, mo); break;
								case 2: armAsm->Ld2(V(r0).V4S(), V((r0 + 1) & 31).V4S(), j, mo); break;
								case 3: armAsm->Ld3(V(r0).V4S(), V((r0 + 1) & 31).V4S(), V((r0 + 2) & 31).V4S(), j, mo); break;
								default: armAsm->Ld4(V(r0).V4S(), V((r0 + 1) & 31).V4S(), V((r0 + 2) & 31).V4S(), V((r0 + 3) & 31).V4S(), j, mo); break;
							}
						}
						for (int k = lo; k <= hi; k++)
						{
							if (MaskLane(in.mask, k))
								Def(s.node, s.id, k, (r0 + k - lo) & 31);
							else
								Free((r0 + k - lo) & 31);
						}
						break;
					}
					case SK::LoadI:
					{
						const Inst& in = p.fns[s.node]->insts[s.id];
						int lane = 0;
						for (int k = 0; k < 4; k++)
							if (MaskLane(in.mask, k))
								lane = k;
						const int r = Alloc();
						for (int j = 0; j < 4; j++)
							armAsm->Ld1(V(r).V4S(), j, lanePtr(s, lane * 4, true, j));
						Def(s.node, s.id, 0, r); // the low 16 bits are the value (every user reads only those)
						break;
					}
					case SK::IAluV:
					{
						const Inst& in = p.fns[s.node]->insts[s.id];
						const LOp op = static_cast<LOp>(in.sub);
						const auto& ops = p.ivOps.at({s.node, s.id});
						// an operand: the per-trip value, or an invariant one broadcast
						const auto operand = [&](int k, const Aff& af, bool& tmp) -> int {
							if (af.bad)
								return Get(RefOf(p, s.node, in.args[k], 0), tmp);
							armAsm->Mov(a64::w16, af.c);
							for (int q = 1; q < 16; q++)
								for (int m = 0; m < std::abs(static_cast<int>(af.coef[q])); m++)
								{
									armAsm->Ldrh(a64::w17, a64::MemOperand(xState, kOffVI + q * kViStride));
									if (af.coef[q] > 0)
										armAsm->Add(a64::w16, a64::w16, a64::w17);
									else
										armAsm->Sub(a64::w16, a64::w16, a64::w17);
								}
							const int t = Alloc();
							tmp = true;
							armAsm->Dup(V(t).V4S(), a64::w16);
							return t;
						};
						bool ta = false, tb = false;
						const int a = operand(0, ops.first, ta);
						int b = -1;
						if (op == LOp::IADDI || op == LOp::IADDIU || op == LOp::ISUBIU)
						{
							Aff imm;
							imm.c = in.imm; // ISUBIU subtracts it below
							b = operand(1, imm, tb);
						}
						else
							b = operand(1, ops.second, tb);
						const int dst = Alloc();
						switch (op)
						{
							case LOp::ISUB:
							case LOp::ISUBIU: armAsm->Sub(V(dst).V4S(), V(a).V4S(), V(b).V4S()); break;
							case LOp::IAND: armAsm->And(V(dst).V16B(), V(a).V16B(), V(b).V16B()); break;
							case LOp::IOR: armAsm->Orr(V(dst).V16B(), V(a).V16B(), V(b).V16B()); break;
							default: armAsm->Add(V(dst).V4S(), V(a).V4S(), V(b).V4S()); break;
						}
						if (ta)
							Free(a);
						if (tb)
							Free(b);
						Def(s.node, s.id, 0, dst);
						break;
					}
					case SK::Mfir:
					{
						const Inst& in = p.fns[s.node]->insts[s.id];
						bool t;
						const int src = Get(RefOf(p, s.node, in.args[0], 0), t);
						bool first = true;
						int r0 = -1;
						for (int k = 0; k < 4; k++)
						{
							if (!MaskLane(in.mask, k))
								continue;
							const int dst = Alloc();
							if (first)
							{
								// VF = (s32)(s16)VI
								armAsm->Shl(V(dst).V4S(), V(src).V4S(), 16);
								armAsm->Sshr(V(dst).V4S(), V(dst).V4S(), 16);
								r0 = dst;
								first = false;
							}
							else
								armAsm->Mov(V(dst).V16B(), V(r0).V16B());
							Def(s.node, s.id, k, dst);
						}
						if (t)
							Free(src);
						break;
					}
					case SK::MacF:
					{
						// mVUupdateFlags' MAC word (Lowerer::PackFlags): per field of the mask, the
						// zero bit (x 8, y 4, z 2, w 1) and the sign bit four above
						const Inst& in = p.fns[s.node]->insts[s.id];
						const Inst& src = p.fns[s.node]->insts[in.args[0]];
						const int acc = Alloc(), t = Alloc(), w = Alloc();
						bool first = true;
						for (int k = 0; k < 4; k++)
						{
							if (!MaskLane(in.mask, k) || !MaskLane(src.mask, k))
								continue;
							bool tmp;
							const int v = Get(RefOf(p, s.node, in.args[0], k), tmp);
							const int zb = 8 >> k;
							// zero: FCMEQ against 0 (the unit's FPCR flushes a denormal the same way)
							armAsm->Fcmeq(V(t).V4S(), V(v).V4S(), 0.0);
							armAsm->Movi(V(w).V4S(), zb);
							armAsm->And(V(t).V16B(), V(t).V16B(), V(w).V16B());
							if (first)
								armAsm->Mov(V(acc).V16B(), V(t).V16B());
							else
								armAsm->Orr(V(acc).V16B(), V(acc).V16B(), V(t).V16B());
							first = false;
							// sign: the sign bit, as CMLT #0 on the bits
							armAsm->Cmlt(V(t).V4S(), V(v).V4S(), 0);
							armAsm->Movi(V(w).V4S(), zb << 4);
							armAsm->And(V(t).V16B(), V(t).V16B(), V(w).V16B());
							armAsm->Orr(V(acc).V16B(), V(acc).V16B(), V(t).V16B());
							if (tmp)
								Free(v);
						}
						if (first)
							armAsm->Movi(V(acc).V4S(), 0);
						Free(t);
						Free(w);
						Def(s.node, s.id, 0, acc);
						break;
					}
					case SK::FlagRd:
					{
						const Inst& in = p.fns[s.node]->insts[s.id];
						const LOp op = static_cast<LOp>(in.sub);
						bool tm, tv;
						const int mac = Get(RefOf(p, s.node, in.args[0], 0), tm);
						const Aff& af = p.viOp.at({s.node, s.id});
						int vi;
						if (af.bad)
							vi = Get(RefOf(p, s.node, in.args[1], 0), tv);
						else
						{
							vi = InvInt(af);
							tv = true;
						}
						const int dst = Alloc();
						if (op == LOp::FMAND)
							armAsm->And(V(dst).V16B(), V(mac).V16B(), V(vi).V16B());
						else if (op == LOp::FMOR)
							armAsm->Orr(V(dst).V16B(), V(mac).V16B(), V(vi).V16B());
						else
						{
							// FMEQ: 1 when the low 16 bits match
							armAsm->Eor(V(dst).V16B(), V(mac).V16B(), V(vi).V16B());
							armAsm->Shl(V(dst).V4S(), V(dst).V4S(), 16);
							armAsm->Cmeq(V(dst).V4S(), V(dst).V4S(), 0);
							armAsm->Ushr(V(dst).V4S(), V(dst).V4S(), 31);
						}
						if (tm)
							Free(mac);
						if (tv)
							Free(vi);
						Def(s.node, s.id, 0, dst);
						break;
					}
					case SK::Mtir:
					{
						const Inst& in = p.fns[s.node]->insts[s.id];
						bool t;
						const int src = Get(RefOf(p, s.node, in.args[0], DecodeLower(in.word).fsf), t);
						const int dst = Alloc();
						armAsm->Mov(V(dst).V16B(), V(src).V16B()); // the lane's bits (users read the low 16)
						if (t)
							Free(src);
						Def(s.node, s.id, 0, dst);
						break;
					}
					case SK::StoreI:
					{
						const Inst& in = p.fns[s.node]->insts[s.id];
						const Aff& af = p.viOp.at({s.node, s.id});
						bool t = false;
						int src;
						if (af.bad)
							src = Get(RefOf(p, s.node, in.args[2], 0), t);
						else
						{
							src = InvInt(af);
							t = true;
						}
						// ISW stores the VI zero-extended
						const int v = Alloc();
						armAsm->Shl(V(v).V4S(), V(src).V4S(), 16);
						armAsm->Ushr(V(v).V4S(), V(v).V4S(), 16);
						if (t)
							Free(src);
						int last = -1;
						for (int k = 0; k < 4; k++)
							if (MaskLane(in.mask, k))
								last = k;
						for (int k = 0; k < 4; k++)
						{
							if (!MaskLane(in.mask, k))
								continue;
							for (int j = 0; j < 4; j++)
								armAsm->St1(V(v).V4S(), j, lanePtr(s, k * 4, k == last, j));
						}
						Free(v);
						break;
					}
					case SK::Store:
					{
						const Function& f = *p.fns[s.node];
						const Inst& in = f.insts[s.id];
						// contiguous runs of the mask
						for (int k = 0; k < 4;)
						{
							if (!MaskLane(in.mask, k))
							{
								k++;
								continue;
							}
							int e = k;
							while (e + 1 < 4 && MaskLane(in.mask, e + 1))
								e++;
							const int n = e - k + 1;
							const int r0 = AllocRun(n);
							if (fail_)
								break;
							for (int c = k; c <= e; c++)
							{
								bool t;
								const int src = Get(RefOf(p, s.node, in.args[2 + c], c), t);
								armAsm->Mov(V((r0 + c - k) & 31).V16B(), V(src).V16B());
								if (t)
									Free(src);
							}
							bool lastRun = true;
							for (int q = e + 1; q < 4; q++)
								if (MaskLane(in.mask, q))
									lastRun = false;
							for (int j = 0; j < 4; j++)
							{
								const a64::MemOperand mo = lanePtr(s, k * 4, lastRun, j);
								switch (n)
								{
									case 1: armAsm->St1(V(r0).V4S(), j, mo); break;
									case 2: armAsm->St2(V(r0).V4S(), V((r0 + 1) & 31).V4S(), j, mo); break;
									case 3: armAsm->St3(V(r0).V4S(), V((r0 + 1) & 31).V4S(), V((r0 + 2) & 31).V4S(), j, mo); break;
									default: armAsm->St4(V(r0).V4S(), V((r0 + 1) & 31).V4S(), V((r0 + 2) & 31).V4S(), V((r0 + 3) & 31).V4S(), j, mo); break;
								}
							}
							for (int i = 0; i < n; i++)
								Free((r0 + i) & 31);
							k = e + 1;
						}
						break;
					}
				}
				for (int t : stepTemps_)
					Free(t);
				stepTemps_.clear();
				stepCache_.clear();
				if (pass == 1)
				{
					storeFinals(static_cast<int>(si));
					freeDead(static_cast<int>(si));
				}
			}
			if (fail_)
			{
				why = why_;
				return false;
			}
			freeDead(endAt + 1);
			armAsm->Subs(wCount, wCount, 1);
			armAsm->B(&loop, a64::ne);
			const int body = static_cast<int>((armAsm->GetBuffer()->GetCursorOffset() - loop.GetLocation()) / 4);
			if (std::getenv("PCSX2_VU_VECDUMP"))
				std::fprintf(stderr, "[vec]  loop body %d insns, four scalar trips %d (invariants in registers %d)\n", body, maxBody_, invBudget_);
			if (body >= maxBody_)
			{
				why = "group costs more than four trips";
				return false;
			}
			// write back: lane 3 of each carried slot
			for (u16 x : p.carVars)
			{
				if (!carried.count(x) && !keepAll)
					continue;
				const int sl = p.slotOf[x];
				armAsm->Ldr(a64::w16, a64::MemOperand(xSlots, sl * 16 + 12));
				if (x >= var::QL0 && x <= var::PL1)
					armAsm->Mov(V(kPQ).V4S(), static_cast<int>(x - var::QL0), a64::w16);
				else
				{
					const MemLoc m = BoundaryLoc(x, env_);
					const a64::MemOperand mo(*m.base, (x < 132) ? m.off + static_cast<s32>(x & 3) * 4 : m.off);
					if (m.size == 2)
						armAsm->Strh(a64::w16, mo); // a VI: its low 16 bits
					else
						armAsm->Str(a64::w16, mo);
				}
			}
			if (unsettled.IsLinked())
			{
				armAsm->B(&settledDone);
				armAsm->Bind(&unsettled);
				// (q28 is as it came in; entered through EmitGate, its backup does not hold it yet)
				armAsm->Str(a64::q28, a64::MemOperand(xFlag, env_.offNeonBackup + 28 * 16));
				armMoveAddressToReg(a64::x0, &d);
				armAsm->Mov(a64::x1, xState);
				armAsm->Mov(a64::x2, xFlag);
				armEmitCall(reinterpret_cast<const void*>(&VuAotVecUndo));
				armAsm->Ldr(a64::q28, a64::MemOperand(xFlag, env_.offNeonBackup + 28 * 16));
				armAsm->Ldp(Q(kCMin), Q(kCMax), a64::MemOperand(xGlob, G(&mVUglob.minvals[0])));
				armAsm->Bind(&settledDone);
			}
			if (fail_)
			{
				why = why_;
				return false;
			}
			return true;
		}
	} // namespace vec

	VecKernel* VecPlanLoop(const std::vector<const ir::Function*>& trip, const LowerEnv& env, std::string& why)
	{
		// VI a trip reads at its start and writes as a per-trip value: carried as lane variables,
		// found by planning again (each round adds the ones it met)
		// (a negative entry: a VI found never written, so not carried after all)
		std::set<int> carVI, banned;
		static const bool noCarVI = std::getenv("PCSX2_VU_VECNOCARVI") != nullptr;
		for (int round = 0; round < 12; round++)
		{
			std::set<int> needVI;
			vec::Plan* p = vec::Build(trip, env, why, carVI, needVI);
			if (p || noCarVI || needVI.empty())
				return reinterpret_cast<VecKernel*>(p);
			const std::set<int> before = carVI;
			for (int r : needVI)
			{
				if (r < 0)
				{
					carVI.erase(-r);
					banned.insert(-r);
				}
				else if (!banned.count(r))
					carVI.insert(r);
			}
			if (carVI == before)
				break;
		}
		return nullptr;
	}

	void VecSetClean(VecKernel* k, const LiveSet& cleanIn, std::vector<std::vector<u8>> values)
	{
		vec::Plan* p = reinterpret_cast<vec::Plan*>(k);
		p->cleanIn = cleanIn;
		p->cleanVal = std::move(values);
		p->floatOrd.clear();
		if (!(vuOffBits() & 536870912))
			for (const ir::Function* f : p->fns)
				FloatOrdered(*f, p->floatOrd.emplace_back());
	}

	void VecSetBudget(VecKernel* k, s32 tripTake, s32 maxNeed, s32 offCycles, u32 headPc)
	{
		vec::Plan* p = reinterpret_cast<vec::Plan*>(k);
		p->desc->tripTake = tripTake;
		p->desc->maxNeed = maxNeed;
		p->desc->offCycles = offCycles;
		p->desc->headPc = headPc;
	}

	namespace vec
	{
		// The entry's questions compiled for one loop. The helper reads the loop's description and works its linear forms
		// out at every entry, about 600 cycles on a Cortex-A75, two groups' worth. Everything but the VI values is known
		// when the kernel is built: the usual case is a few dozen instructions here. Whatever this code does not settle
		// (another test than IBNE by a constant power of two, an overlap verdict not known yet, an address that would
		// wrap, a short budget) goes to `slow`, the helper, with nothing changed but the description's scratch fields.
		// Leaves with the count in w0 at `go`, or at `none` when too few trips are left. Clobbers x0-x9, x16, x17.
		static bool EmitGate(Plan* p, const LowerEnv& env, a64::Label* slow, a64::Label* go, a64::Label* none)
		{
			if ((vuOffBits() & 33554432) || std::getenv("PCSX2_VU_VECDUMP") || std::getenv("PCSX2_VU_VECMAXG") || std::getenv("PCSX2_VU_VECNOHAZMEMO"))
				return false;
			Desc& d = *p->desc;
			if (!d.ready)
				Prepare(&d);
			if (d.hazNever || d.hazKey.size() > 8 || d.conds.empty() || d.conds.size() > 4 || d.tripTake <= 0 || d.nInd > 6)
				return false;
			// the tests: a difference that steps by a constant +-2^k
			struct Test
			{
				Lin v;
				int shift;
				bool up;
			};
			std::vector<Test> tests;
			for (size_t i = 0; i < d.conds.size(); i++)
			{
				if (d.conds[i].op != LOp::IBNE)
					return false;
				const auto diff = [](const Lin& a, const Lin& b) {
					s32 k[16] = {};
					for (int j = 0; j < a.n; j++)
						k[a.q[j]] += a.k[j];
					for (int j = 0; j < b.n; j++)
						k[b.q[j]] -= b.k[j];
					return ToLin(k, a.c - b.c);
				};
				const Lin v = diff(d.condA0[i], d.condB0[i]), dv = diff(d.condAd[i], d.condBd[i]);
				const u32 ad = static_cast<u32>(dv.c < 0 ? -dv.c : dv.c);
				if (dv.n || !ad || (ad & (ad - 1)) || ad > 32)
					return false;
				tests.push_back({v, static_cast<int>(std::countr_zero(ad)), dv.c > 0});
			}
			const auto w = [](int r) { return W(r); };
			const a64::Register xd = a64::x9;
			// a form in the VI at the entry, into register r (w16 scratch)
			const auto lin = [&](int r, const Lin& l) {
				armAsm->Mov(w(r), l.c);
				for (int j = 0; j < l.n; j++)
				{
					armAsm->Ldrh(a64::w16, a64::MemOperand(xState, kOffVI + l.q[j] * kViStride));
					const s32 k = l.k[j];
					const u32 m = static_cast<u32>(k < 0 ? -k : k);
					if (!(m & (m - 1)))
					{
						const a64::Operand o(a64::w16, a64::LSL, std::countr_zero(m));
						if (k > 0)
							armAsm->Add(w(r), w(r), o);
						else
							armAsm->Sub(w(r), w(r), o);
					}
					else
					{
						armAsm->Mov(a64::w17, k);
						armAsm->Madd(w(r), a64::w16, a64::w17, w(r));
					}
				}
			};
			armMoveAddressToReg(xd, &d);
			// w0: trips every test holds for
			armAsm->Mov(a64::w0, 4 * 256 + LeaveTrips());
			for (const Test& t : tests)
			{
				lin(1, t.v);
				armAsm->Ands(a64::w1, a64::w1, 0xffff);
				armAsm->B(slow, a64::eq);
				if (t.up)
				{
					armAsm->Mov(a64::w16, 0x10000);
					armAsm->Sub(a64::w1, a64::w16, a64::w1);
				}
				if (t.shift)
				{
					// a difference that is no multiple of the step passes 0 by
					armAsm->Tst(a64::w1, (1u << t.shift) - 1);
					armAsm->Lsr(a64::w1, a64::w1, t.shift);
					armAsm->Csel(a64::w1, a64::w1, a64::w0, a64::eq);
				}
				armAsm->Cmp(a64::w1, a64::w0);
				armAsm->Csel(a64::w0, a64::w1, a64::w0, a64::lo);
			}
			armAsm->Subs(a64::w0, a64::w0, LeaveTrips());
			armAsm->B(none, a64::lt);
			armAsm->Lsr(a64::w0, a64::w0, 2);
			armAsm->Cmp(a64::w0, MinGroups());
			armAsm->B(none, a64::lt);
			// w2: the cycles they take
			armAsm->Mov(a64::w16, 4 * d.tripTake);
			armAsm->Mul(a64::w2, a64::w0, a64::w16);
			armAsm->Ldr(a64::w3, a64::MemOperand(xFlag, d.offCycles));
			armAsm->Mov(a64::w16, d.maxNeed);
			armAsm->Sub(a64::w16, a64::w3, a64::w16);
			armAsm->Cmp(a64::w16, a64::w2);
			armAsm->B(slow, a64::lt);
			// the overlap verdict kept for these values
			a64::Label known, second;
			const s32 memo = static_cast<s32>(offsetof(Desc, hazMemo));
			for (int m = 0; m < 2; m++)
			{
				a64::Label* const no = m ? slow : &second;
				const s32 at = memo + m * static_cast<s32>(sizeof(Desc::HazMemo));
				static_assert(offsetof(Desc::HazMemo, hit) == offsetof(Desc::HazMemo, valid) + 1 && sizeof(bool) == 1);
				armAsm->Ldrh(a64::w16, a64::MemOperand(xd, at + static_cast<s32>(offsetof(Desc::HazMemo, valid))));
				armAsm->Cmp(a64::w16, 1); // valid, no overlap
				armAsm->B(no, a64::ne);
				for (size_t j = 0; j < d.hazKey.size(); j++)
				{
					lin(1, d.hazKey[j]);
					armAsm->Ldr(a64::w16, a64::MemOperand(xd, at + static_cast<s32>(offsetof(Desc::HazMemo, v) + 4 * j)));
					armAsm->Cmp(a64::w1, a64::w16);
					armAsm->B(no, a64::ne);
				}
				if (!m)
				{
					armAsm->B(&known);
					armAsm->Bind(&second);
				}
			}
			armAsm->Bind(&known);
			// the addresses: no access may wrap VU memory in the run (w4: the last trip)
			armAsm->Lsl(a64::w4, a64::w0, 2);
			armAsm->Sub(a64::w4, a64::w4, 1);
			int stepOf = -1;
			s32 stepC = 0;
			for (size_t i = 0; i < d.mems.size(); i++)
			{
				if (stepOf != d.memdForm[i] || stepC != d.memd[i].c)
				{
					lin(5, d.memd[i]);
					stepOf = d.memdForm[i];
					stepC = d.memd[i].c;
					armAsm->Mul(a64::w6, a64::w5, a64::w4);
				}
				lin(1, d.mem0[i]);
				armAsm->And(a64::w1, a64::w1, 0x3ff);
				armAsm->Add(a64::w7, a64::w1, a64::w6);
				armAsm->Cmp(a64::w7, 1023);
				armAsm->B(slow, a64::hi);
				armAsm->Str(a64::w1, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, memA) + 4 * i)));
				armAsm->Str(a64::w5, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, memS) + 4 * i)));
			}
			// settled: the budget and the induction variables move on
			armAsm->Sub(a64::w3, a64::w3, a64::w2);
			armAsm->Str(a64::w3, a64::MemOperand(xFlag, d.offCycles));
			if (!p->settled.empty())
			{
				armAsm->Str(a64::w2, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, undoTake))));
				armAsm->Str(a64::w0, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, undoGroups))));
			}
			armAsm->Lsl(a64::w8, a64::w0, 2);
			for (int i = 0; i < d.nInd; i++) // (the steps read the VI: all before any is written)
			{
				lin(1 + i, d.indStep[i]);
				armAsm->Ldr(a64::w16, a64::MemOperand(xState, kOffVI + d.indVar[i] * kViStride));
				if (!p->settled.empty())
					armAsm->Str(a64::w16, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, undoVI) + 4 * i)));
				armAsm->Madd(w(1 + i), w(1 + i), a64::w8, a64::w16);
			}
			for (int i = 0; i < d.nInd; i++)
			{
				armAsm->Uxth(w(1 + i), w(1 + i));
				armAsm->Str(w(1 + i), a64::MemOperand(xState, kOffVI + d.indVar[i] * kViStride));
			}
			armAsm->Ldr(a64::x16, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, groups))));
			armAsm->Add(a64::x16, a64::x16, a64::x0);
			armAsm->Str(a64::x16, a64::MemOperand(xd, static_cast<s32>(offsetof(Desc, groups))));
			armAsm->B(go);
			return true;
		}
	} // namespace vec

	// The kernel, state in microVU's boundary locations (q28 live). Falls through at its end.
	bool VecEmitKernel(VecKernel* k, const LowerEnv& env, int maxBody, std::string& why)
	{
		vec::Plan* p = reinterpret_cast<vec::Plan*>(k);
		a64::Label skip, slow, go;
		if (vec::EmitGate(p, env, &slow, &go, &skip))
			armAsm->Bind(&slow);
		armAsm->Str(a64::q28, a64::MemOperand(xFlag, env.offNeonBackup + 28 * 16));
		armMoveAddressToReg(a64::x0, p->desc);
		armAsm->Mov(a64::x1, xState);
		armAsm->Mov(a64::x2, xFlag);
		armEmitCall(reinterpret_cast<const void*>(&vec::VuAotVecHelper));
		armAsm->Ldr(a64::q28, a64::MemOperand(xFlag, env.offNeonBackup + 28 * 16));
		armAsm->Ldp(Q(kCMin), Q(kCMax), a64::MemOperand(xGlob, G(&mVUglob.minvals[0])));
		armAsm->Cbz(a64::w0, &skip);
		armAsm->Bind(&go);
		if (std::getenv("PCSX2_VU_VECDUMP"))
			for (size_t i = 0; i < p->steps.size(); i++)
			{
				const vec::Step& st = p->steps[i];
				std::fprintf(stderr, "[vec]  step %zu kind=%d n%d %%%u var=%s stage=%d\n", i, static_cast<int>(st.k), st.node, st.id,
					st.k == vec::SK::Carry ? ir::var::Name(st.var).c_str() : "-", st.stage);
			}
		// the invariants kept in registers: as many as fit (on a failure, the code is taken back)
		const ptrdiff_t at = armAsm->GetBuffer()->GetCursorOffset();
		static const int first = std::getenv("PCSX2_VU_VECINVREGS") ? std::atoi(std::getenv("PCSX2_VU_VECINVREGS")) : 12;
		bool ok = false;
		for (int budget = first; budget >= 0 && !ok; budget -= 2)
		{
			vec::Emitter e(*p, env, budget);
			static const int pct = std::getenv("PCSX2_VU_VECCOST") ? std::atoi(std::getenv("PCSX2_VU_VECCOST")) : 100;
			e.maxBody_ = std::getenv("PCSX2_VU_VECNOCOST") ? 1 << 30 : maxBody * pct / 100;
			ok = e.Emit(why);
			if (!ok)
				armAsm->GetBuffer()->Rewind(at);
		}
		armAsm->Bind(&skip);
		if (!ok)
			return false;
		return true;
	}

	void VecEmitPrecheck(VecKernel* k, const HomeMap& homes, int cyclesReg, a64::Label* reject)
	{
		vec::Plan* p = reinterpret_cast<vec::Plan*>(k);
		const vec::Desc& d = *p->desc;
		// budget: room for one group
		const int gmin = std::max(1, vec::MinGroups());
		const int T = 4 * gmin + vec::LeaveTrips() - 1; // the last trip that must still pass every test
		armAsm->Mov(a64::w16, d.maxNeed + 4 * d.tripTake * gmin);
		armAsm->Cmp(W(cyclesReg), a64::w16);
		armAsm->B(reject, a64::lt);
		// a linear form in the VI (coefficients per VI, constant) into w16
		const auto emitLin = [&](const s32* k, s32 c) {
			armAsm->Mov(a64::w16, c);
			for (int q = 1; q < 16; q++)
			{
				if (!k[q])
					continue;
				const Home& h = homes.home[ir::var::VI(q)];
				if (h.kind == HomeKind::GReg)
					armAsm->Mov(a64::w17, W(h.reg));
				else
					armAsm->Ldrh(a64::w17, a64::MemOperand(xState, kOffVI + q * kViStride));
				// k * VI as shifted adds (w8 stays free)
				const u32 m = static_cast<u32>(k[q] < 0 ? -k[q] : k[q]);
				for (int b = 0; b < 31; b++)
					if ((m >> b) & 1)
					{
						if (k[q] > 0)
							armAsm->Add(a64::w16, a64::w16, a64::Operand(a64::w17, a64::LSL, b));
						else
							armAsm->Sub(a64::w16, a64::w16, a64::Operand(a64::w17, a64::LSL, b));
					}
			}
		};
		// an Aff's value at trip 0, and its change per trip, as linear forms in the VI
		const auto forms = [&](const vec::Aff& a, s32* k0, s32& c0, s32* kd, s32& cd) {
			for (int q = 0; q < 16; q++)
				k0[q] = a.coef[q], kd[q] = 0;
			c0 = a.c;
			cd = 0;
			for (int i = 0; i < d.nInd; i++)
			{
				const int r = d.indVar[i];
				if (!a.coef[r])
					continue;
				const vec::Aff& f = d.indFinal[i];
				for (int q = 0; q < 16; q++)
					kd[q] += a.coef[r] * (f.coef[q] - (q == r ? 1 : 0));
				cd += a.coef[r] * f.c;
			}
		};
		for (const vec::CondRef& c : d.conds)
		{
			s32 ka[16], kad[16], kb[16], kbd[16], ca, cad, cb, cbd;
			forms(c.a, ka, ca, kad, cad);
			forms(c.b, kb, cb, kbd, cbd);
			const bool two = c.op == LOp::IBNE || c.op == LOp::IBEQ;
			s32 k0[16], kd[16];
			for (int q = 0; q < 16; q++)
			{
				k0[q] = ka[q] - (two ? kb[q] : 0);
				kd[q] = kad[q] - (two ? kbd[q] : 0);
			}
			emitLin(kd, cad - (two ? cbd : 0));
			armAsm->Mov(a64::w8, a64::w16); // w8: the change per trip
			emitLin(k0, ca - (two ? cb : 0)); // w16: the value at trip 0
			// the ends, trip 0 and trip T (a linear walk without wrap holds between them when both hold)
			armAsm->Mov(a64::w17, T);
			armAsm->Madd(a64::w17, a64::w8, a64::w17, a64::w16);
			switch (c.op)
			{
				case LOp::IBNE:
					armAsm->Tst(a64::w16, 0xffff);
					armAsm->B(reject, a64::eq);
					armAsm->Tst(a64::w17, 0xffff);
					armAsm->B(reject, a64::eq);
					armAsm->Sxth(a64::w16, a64::w16);
					armAsm->Sxth(a64::w17, a64::w17);
					armAsm->Eor(a64::w16, a64::w16, a64::w17);
					armAsm->Tbnz(a64::w16, 31, reject);
					break;
				case LOp::IBEQ:
					armAsm->Tst(a64::w16, 0xffff);
					armAsm->B(reject, a64::ne);
					armAsm->Tst(a64::w17, 0xffff);
					armAsm->B(reject, a64::ne);
					break;
				default:
				{
					const a64::Condition fail = c.op == LOp::IBLTZ ? a64::ge : c.op == LOp::IBGTZ ? a64::le : c.op == LOp::IBLEZ ? a64::gt : a64::lt;
					armAsm->Sxth(a64::w16, a64::w16);
					armAsm->Cmp(a64::w16, 0);
					armAsm->B(reject, fail);
					armAsm->Sxth(a64::w17, a64::w17);
					armAsm->Cmp(a64::w17, 0);
					armAsm->B(reject, fail);
					break;
				}
			}
		}
	}

	void VecStats(VecKernel* k, u64& calls, u64& groups)
	{
		vec::Plan* p = reinterpret_cast<vec::Plan*>(k);
		calls = p->desc->calls;
		groups = p->desc->groups;
	}
} // namespace vuaot
