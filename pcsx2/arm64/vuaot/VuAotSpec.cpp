// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "VuAotSpec.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>

namespace vuaot
{
	namespace
	{
		constexpr u32 kSlots = 2048; // of program memory
		constexpr u32 kNopU = 0x000002FF, kNopL = 0x8000033C;
		constexpr u32 kMaxSet = 6; // values followed for one integer register
		constexpr u32 kMaxCells = 250;
		constexpr u32 kMaxPasses = 120;
		constexpr u8 kNoCell = 255;

		// Up to two list cells a value was computed from while they were unknown; `other`: something else went in;
		// `address`: they only say where it was loaded from (knowing them, the word loaded is the next to know).
		struct Taint
		{
			u8 c[2] = {kNoCell, kNoCell};
			bool other = true, address = false;

			static Taint None() { return {{kNoCell, kNoCell}, false}; }
			static Taint Of(int cell) { return {{static_cast<u8>(cell), kNoCell}, false}; }
			Taint Loaded() const
			{
				Taint t = *this;
				t.address = true;
				return t;
			}
			bool operator==(const Taint&) const = default;
			void Add(const Taint& o)
			{
				other |= o.other;
				address |= o.address;
				for (const u8 x : o.c)
				{
					if (x == kNoCell || x == c[0] || x == c[1])
						continue;
					if (c[0] == kNoCell)
						c[0] = x;
					else if (c[1] == kNoCell)
						c[1] = x;
					else
						other = true;
				}
			}
		};

		// An integer register: `n` possible values (0: any). `fixed`: known when the program is written, so it may be
		// folded; otherwise the values only bound an address. `regs`: entry registers the bound rests on.
		struct IVal
		{
			u8 n = 0;
			bool fixed = false;
			u16 regs = 0;
			u16 v[kMaxSet] = {};
			Taint t;

			static IVal Const(u32 x)
			{
				IVal r;
				r.n = 1;
				r.fixed = true;
				r.v[0] = static_cast<u16>(x);
				r.t = Taint::None();
				return r;
			}
			bool operator==(const IVal& o) const
			{
				return n == o.n && fixed == o.fixed && regs == o.regs && t == o.t && std::equal(v, v + n, o.v);
			}
			bool Add(u16 x)
			{
				if (std::find(v, v + n, x) != v + n)
					return true;
				if (n == kMaxSet)
					return false;
				v[n++] = x;
				std::sort(v, v + n);
				return true;
			}
			void Join(const IVal& o)
			{
				regs |= o.regs;
				t.Add(o.t);
				bool fits = n && o.n;
				for (u32 i = 0; fits && i < o.n; i++)
					fits = Add(o.v[i]);
				if (!fits)
					n = 0;
			}
		};
		struct FVal
		{
			bool known = false;
			u32 v = 0;
			Taint t;
			static FVal Known(u32 x)
			{
				FVal f;
				f.known = true;
				f.v = x;
				f.t = Taint::None();
				return f;
			}
			bool operator==(const FVal& o) const { return known == o.known && v == o.v && t == o.t; }
		};
		using VfFile = std::array<std::array<FVal, 4>, 32>;
		using ViFile = std::array<IVal, 16>;
		struct State
		{
			ViFile vi;
			VfFile vf;
			std::vector<FVal> mem; // per cell: its value now
			u16 prevMask = 0; // integer registers the slot before wrote with an ALU op ...
			ViFile prev; // ... and what they held before it (a branch right after reads that)
		};

		enum Kind : u8
		{
			kOther, // flags, Q, P, kicks: always stays
			kPure, // only its registers: goes when nothing reads them
			kStore,
			kJump,
			kBranch,
		};
		struct Slot
		{
			u32 u = kNopU, l = kNopL;
			int target = -1; // slot this one branches to
			Kind kind = kPure;
			bool last = false; // carries the end bit
			bool loadWas = false; // the original loads an integer register
			bool conv = false; // the upper is a conversion: sets no flags
			u16 viRead = 0, viWrite = 0;
			// LQI, LQD, SQI, SQD at a known address: the plain LQ / SQ it can be when nothing reads the pointer after it.
			u32 plain = 0;
			bool Stepping(u16 live) const { return !plain || (viWrite & live); }
			std::array<u8, 32> readL{}, writeL{}, readU{}, writeU{}; // VF components
			u16 viWas = 0; // integer registers the original instruction reads ...
			std::array<u8, 32> readWas{}; // ... and the VF components of its lower word
		};

		// xyzw nibble (x = 8) to a mask with bit 0 = x
		u32 Bits(u32 dest) { return ((dest & 8) >> 3) | ((dest & 4) >> 1) | ((dest & 2) << 1) | ((dest & 1) << 3); }
		s32 Imm11(u32 l) { return static_cast<s32>(l << 21) >> 21; }
		u32 Imm15(u32 l) { return ((l >> 10) & 0x7800) | (l & 0x7ff); }
		// A constant into an integer register: IADDIU or ISUBIU from VI00. False: 0x8000, which neither makes.
		bool ConstVi(u32 reg, u32 v, u32& l)
		{
			if (v == 0x8000)
				return false;
			const u32 im = v < 0x8000 ? v : 0x10000 - v;
			l = ((v < 0x8000 ? 8u : 9u) << 25) | (reg << 16) | ((im & 0x7800) << 10) | (im & 0x7ff);
			return true;
		}

		bool IsLoadVi(u32 l) { return (l >> 25) == 4 || ((l >> 25) == 0x40 && (l & 0x7ff) == 0x3fe); } // ILW, ILWR
		// The integer registers a lower word reads.
		u16 ReadsVi(u32 l)
		{
			const u32 op = l >> 25, it = (l >> 16) & 15, is = (l >> 11) & 15;
			const u32 a = 1u << is, b = 1u << it;
			u32 m = 0;
			switch (op)
			{
				case 0x00: case 0x04: case 0x08: case 0x09: case 0x18: case 0x1a: case 0x1b: case 0x24: case 0x25:
				case 0x2c: case 0x2d: case 0x2e: case 0x2f:
					m = a;
					break;
				case 0x01:
					m = b;
					break;
				case 0x05: case 0x28: case 0x29:
					m = a | b;
					break;
				case 0x40:
				{
					const u32 fn = l & 63, k = (((l >> 6) & 31) << 2) | (l & 3);
					if (fn == 0x32)
						m = a;
					else if (fn < 0x3c)
						m = a | b;
					else if (k == 0x34 || k == 0x36 || k == 0x3d || k == 0x3e || k == 0x6c)
						m = a;
					else if (k == 0x35 || k == 0x37)
						m = b;
					else if (k == 0x3f)
						m = a | b;
					break;
				}
			}
			return static_cast<u16>(m & ~1u);
		}

		u32 Itof(u32 x, u32 shift)
		{
			const bool neg = x >> 31;
			u32 a = neg ? 0u - x : x;
			if (!a)
				return 0;
			if (const int top = 31 - std::countl_zero(a); top > 23)
				a = (a >> (top - 23)) << (top - 23); // toward zero
			const float f = std::ldexp(static_cast<float>(a), -static_cast<int>(shift));
			return std::bit_cast<u32>(neg ? -f : f);
		}
		u32 Ftoi(u32 x, u32 shift)
		{
			const u32 e = (x >> 23) & 255;
			if (!e)
				return 0;
			const int s = static_cast<int>(e) - 127 - 23 + static_cast<int>(shift);
			const u64 m = (x & 0x7fffff) | 0x800000;
			if (s >= 8)
				return (x >> 31) ? 0x80000000u : 0x7fffffffu;
			const u32 a = s >= 0 ? static_cast<u32>(m << s) : (s <= -32 ? 0u : static_cast<u32>(m >> -s));
			return (x >> 31) ? 0u - a : a;
		}

		class Specialiser
		{
		public:
			Specialiser(const u8* micro, const u8* mem, const u16* vi, u32 start, u32 top, u32 itop)
				: micro_(micro)
				, mem_(mem)
				, start_(start / 8)
				, top_(top)
				, itop_(itop)
			{
				for (u32 r = 0; r < 16; r++)
					entry_[r] = {vi[r]};
				cellOf_.fill(kNoCell);
			}

			bool Run(Spec& out, std::string* why)
			{
				// A pass may find one more thing it has to know (a cell, the values of a register at a loop head): again, with it.
				for (u32 pass = 1; pass <= kMaxPasses; pass++)
				{
					again_ = false;
					fail_ = nullptr;
					Walk();
					if (again_)
						continue;
					if (fail_)
					{
						char at[16];
						std::snprintf(at, sizeof(at), " at %04x", at_ * 8);
						*why = std::string(fail_) + at;
						return false;
					}
					out.passes = pass;
					return Finish(out, why);
				}
				*why = "never settles";
				return false;
			}

		private:
			struct Head
			{
				std::array<bool, 16> met{};
				ViFile first;
				VfFile vf;
				bool memMet = false;
				std::vector<FVal> mem;
			};
			struct CellInfo
			{
				u16 word;
				u32 entry; // what it held at entry
				bool demanded = false;
			};
			struct Todo
			{
				u32 pc;
				State st;
				int from;
				int path = -1;
			};
			struct Flow
			{
				int branch = 0; // 0 none, 1 always, 2 decided at run time
				u32 target = 0;
			};
			struct Live
			{
				u16 vi = 0;
				std::array<u8, 32> vf{};
				bool operator==(const Live&) const = default;
			};

			const u8* micro_;
			const u8* mem_;
			u32 start_, top_, itop_;

			// Kept from pass to pass: they only grow.
			std::array<std::vector<u16>, 16> entry_; // values followed for each entry register
			std::vector<CellInfo> cells_;
			u64 code_ = 0; // 256-byte blocks of program memory read
			bool listJump_ = false; // a register jump had to be read out of the list
			std::array<u8, 4096> cellOf_;
			std::array<bool, kSlots> loop_{}; // loop heads: targets of backward branches decided at run time
			std::map<u32, ViFile> bound_; // per loop head: the values its run-time registers take
			std::map<u32, u16> dyn_; // ... and which registers those are
			std::map<u32, std::bitset<kMaxCells>> dynMem_; // cells that change between its visits
			std::map<u32, std::bitset<128>> dynVf_; // VF components that do
			// Loops that step a store address nobody can bound: turned as often as the list says instead.
			std::array<bool, kSlots> unroll_{};

			// One pass.
			std::vector<Slot> out_;
			std::map<u32, Head> heads_;
			std::unordered_map<std::string, int> seen_;
			std::vector<Todo> todo_;
			std::bitset<4096> stored_; // words some store of the pass may have written
			std::array<int, 16> endViKnown_{}; // 0 no end met, 1 known, -1 not
			std::array<u32, 16> endVi_{};
			std::array<std::array<int, 4>, 32> endVfKnown_{};
			std::array<std::array<u32, 4>, 32> endVf_{};
			std::vector<Spec::Exit> exits_;
			u16 regsNeeded_ = 0;
			u32 jumps_ = 0;
			bool again_ = false;
			const char* fail_ = nullptr;
			u32 at_ = 0; // the slot being followed
			int path_ = -1; // the last loop head on the way to it

			u32 Word(u32 at) const
			{
				u32 v;
				std::memcpy(&v, micro_ + at, 4);
				return v;
			}
			u32 U(u32 s) { return code_ |= 1ull << (s >> 5), Word(s * 8 + 4); }
			u32 L(u32 s) { return code_ |= 1ull << (s >> 5), Word(s * 8); }
			bool Fail(const char* w)
			{
				if (!fail_)
					fail_ = w;
				return false;
			}

			FVal CellEntry(int c) const { return cells_[c].demanded ? FVal::Known(cells_[c].entry) : FVal{false, 0, Taint::Of(c)}; }
			FVal CellNow(const State& st, int c) const { return static_cast<size_t>(c) < st.mem.size() ? st.mem[c] : CellEntry(c); }
			void SetCell(State& st, int c, const FVal& v) const
			{
				while (st.mem.size() <= static_cast<size_t>(c))
					st.mem.push_back(CellEntry(static_cast<int>(st.mem.size())));
				st.mem[c] = v;
			}
			// The cell of a word that is read at a known address; -1 when there is no room for more.
			int CellAt(u32 word)
			{
				if (cellOf_[word] != kNoCell)
					return cellOf_[word];
				if (cells_.size() >= kMaxCells)
					return -1;
				CellInfo c{static_cast<u16>(word), 0, false};
				std::memcpy(&c.entry, mem_ + word * 4, 4);
				cells_.push_back(c);
				cellOf_[word] = static_cast<u8>(cells_.size() - 1);
				if (stored_[word]) // the stores before did not look for it
					again_ = true;
				return cellOf_[word];
			}
			// These cells have to be known: one more pass with them. False: they are, or something else went in.
			bool Demand(const Taint& t, bool followLoads = true)
			{
				if (t.other || (t.address && !followLoads))
					return false;
				bool any = false;
				for (const u8 c : t.c)
				{
					if (c == kNoCell || cells_[c].demanded)
						continue;
					cells_[c].demanded = any = true;
				}
				again_ |= any;
				return any;
			}

			static IVal Bin(const IVal& a, const IVal& b, u32 op) // 0 add, 1 sub, 2 and, 3 or
			{
				IVal r;
				r.fixed = a.fixed && b.fixed;
				r.regs = a.regs | b.regs;
				r.t = a.t;
				r.t.Add(b.t);
				bool fits = a.n && b.n;
				for (u32 i = 0; fits && i < a.n; i++)
					for (u32 j = 0; fits && j < b.n; j++)
					{
						const u32 x = a.v[i], y = b.v[j];
						fits = r.Add(static_cast<u16>(op == 0 ? x + y : op == 1 ? x - y : op == 2 ? (x & y) : (x | y)));
					}
				if (!fits)
				{
					r.n = 0, r.fixed = false;
					// What made it unbounded is what would have to be known to bound it.
					if (!a.n != !b.n)
						r.t = a.n ? b.t : a.t;
				}
				return r;
			}
			static FVal Vf(const VfFile& f, u32 r, u32 c) { return r ? f[r][c] : FVal::Known(c == 3 ? 0x3f800000u : 0u); }
			static IVal ToInt(const FVal& f)
			{
				if (f.known)
					return IVal::Const(f.v & 0xffff);
				IVal v;
				v.t = f.t;
				return v;
			}

			std::string Key(u32 pc, const State& st) const;
			void AtHead(u32 pc, State& st);
			bool Store(State& st, const IVal& base, s32 off, u32 dest, const std::array<FVal, 4>& value);
			bool Upper(const VfFile& vf, State& st, u32 w, Slot& s);
			bool Lower(const ViFile& vi, const VfFile& vf, u16 prevMask, State& st, u32 pc, u32 l, Slot& s, Flow& o);
			bool Step(State& st, u32 pc, Slot& s, Flow& o);
			void AtEnd(const State& st, u32 pc);
			bool SameTiming(const std::vector<bool>& dropL, const std::vector<bool>& dropU) const;
			void Walk();
			Live After(const std::vector<Live>& live, int j) const;
			static void Drops(const Slot& s, const Live& o, bool& lower, bool& upper);
			bool Finish(Spec& out, std::string* why);
		};

		std::string Specialiser::Key(u32 pc, const State& st) const
		{
			std::string k;
			const auto put = [&k](const auto& v) { k.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
			const auto taint = [&](const Taint& t) { put(static_cast<u32>(t.c[0] | (t.c[1] << 8) | (t.other << 16) | (t.address << 17))); };
			put(pc);
			for (const IVal& v : st.vi)
			{
				put(static_cast<u32>(v.n | (v.fixed << 8) | (static_cast<u32>(v.regs) << 16)));
				k.append(reinterpret_cast<const char*>(v.v), v.n * sizeof(u16));
				taint(v.t);
			}
			const auto value = [&](u32 id, const FVal& f) {
				if (!f.known && f.t.other)
					return;
				put(id | (static_cast<u32>(f.known) << 16));
				put(f.v);
				taint(f.t);
			};
			for (u32 r = 1; r < 32; r++)
				for (u32 c = 0; c < 4; c++)
					value(r * 4 + c, st.vf[r][c]);
			for (size_t c = 0; c < cells_.size(); c++)
				value(0x100 + static_cast<u32>(c), CellNow(st, static_cast<int>(c)));
			put(st.prevMask);
			return k;
		}

		// A loop head. What changes from visit to visit is a run-time value there, with the values it is seen to take.
		void Specialiser::AtHead(u32 pc, State& st)
		{
			Head& h = heads_[pc];
			u16& dyn = dyn_[pc];
			ViFile& bound = bound_[pc];
			const size_t was = out_.size();
			for (u32 r = 1; r < 16; r++)
			{
				IVal& v = st.vi[r];
				if (!(dyn & (1 << r)))
				{
					if (v.fixed && (!h.met[r] || h.first[r] == v))
					{
						h.met[r] = true;
						h.first[r] = v;
						continue;
					}
					dyn |= 1 << r;
					bound[r] = h.met[r] ? h.first[r] : v;
					bound[r].Join(v);
					again_ |= h.met[r];
				}
				IVal j = bound[r];
				j.Join(v);
				j.fixed = false;
				j.t = Taint();
				if (!(j == bound[r]))
				{
					again_ |= h.met[r] || !(bound[r] == v);
					bound[r] = j;
				}
				if (v.fixed) // from here on it has to be in the register
				{
					Slot s;
					s.viWrite = 1 << r;
					if (!ConstVi(r, v.v[0], s.l))
					{
						Fail("a constant 0x8000 at a loop head");
						return;
					}
					out_.push_back(s);
				}
				v = bound[r];
				h.met[r] = true;
			}
			if (out_.size() != was) // (not right before a branch, which would miss them)
				out_.push_back(Slot());
			// VF values that differ stay computed: no instruction that makes one is ever rewritten, only left out when dead.
			std::bitset<128>& dv = dynVf_[pc];
			for (u32 r = 1; r < 32; r++)
				for (u32 c = 0; c < 4; c++)
				{
					FVal& f = st.vf[r][c];
					if (!h.memMet)
						h.vf[r][c] = f;
					else if (!dv[r * 4 + c] && !(h.vf[r][c] == f))
						dv[r * 4 + c] = again_ = true;
					if (dv[r * 4 + c])
						f = FVal();
				}
			h.memMet = true;
			st.prevMask = 0;
			// Cells that change between visits are read at run time (every store to them stays in the program).
			std::bitset<kMaxCells>& dm = dynMem_[pc];
			for (size_t c = 0; c < cells_.size(); c++)
			{
				const FVal f = CellNow(st, static_cast<int>(c));
				if (c >= h.mem.size())
					h.mem.push_back(f);
				if (!dm[c] && !(h.mem[c] == f))
					dm[c] = true, again_ = true;
				if (dm[c])
					SetCell(st, static_cast<int>(c), FVal());
			}
		}

		// A store: each cell it may hit has to be found, or the program is left alone.
		bool Specialiser::Store(State& st, const IVal& base, s32 off, u32 dest, const std::array<FVal, 4>& value)
		{
			if (!base.n)
			{
				if (Demand(base.t))
					return false;
				if (path_ >= 0 && !unroll_[path_])
				{
					const u32 h = static_cast<u32>(path_);
					unroll_[h] = again_ = true;
					loop_[h] = false;
					bound_.erase(h);
					dyn_.erase(h);
					dynMem_.erase(h);
					dynVf_.erase(h);
					return false;
				}
				return Fail("a store at an unknown address");
			}
			if (!base.fixed)
				regsNeeded_ |= base.regs;
			for (u32 i = 0; i < base.n; i++)
				for (u32 c = 0; c < 4; c++)
				{
					if (!(dest & (1 << c)))
						continue;
					const u32 word = (((base.v[i] + off) & 0x3ff) << 2) | c;
					stored_[word] = true;
					const u8 cell = cellOf_[word];
					if (cell == kNoCell)
						continue;
					if (base.n == 1)
						SetCell(st, cell, value[c]);
					else if (CellNow(st, cell).known)
						return Fail("a store that may hit the list");
					else
						SetCell(st, cell, FVal());
				}
			return true;
		}

		// The upper word: the components it reads and writes; conversions of known values are followed.
		bool Specialiser::Upper(const VfFile& vf, State& st, u32 w, Slot& s)
		{
			const u32 dest = Bits((w >> 21) & 15), ft = (w >> 16) & 31, fs = (w >> 11) & 31, fd = (w >> 6) & 31, op = w & 63, bc = w & 3;
			const auto read = [&](u32 r, u32 m) { s.readU[r] |= m; };
			const auto write = [&](u32 r) {
				if (r)
					s.writeU[r] |= dest;
				for (u32 c = 0; r && c < 4; c++)
					if (dest & (1 << c))
						st.vf[r][c] = FVal();
			};
			if (op < 0x3c)
			{
				const bool cross = op == 0x2e; // OPMSUB
				if (op > 0x2f)
					return false;
				read(fs, cross ? 7 : dest);
				if (op < 0x1c)
					read(ft, 1 << bc);
				else if (op >= 0x28)
					read(ft, cross ? 7 : dest);
				write(fd);
				return true;
			}
			const u32 sub = (w >> 6) & 31;
			if (sub == 4 || sub == 5) // ITOF, FTOI
			{
				static constexpr u32 kShift[4] = {0, 4, 12, 15};
				read(fs, dest);
				s.conv = true;
				for (u32 c = 0; ft && c < 4; c++)
				{
					if (!(dest & (1 << c)))
						continue;
					FVal f = Vf(vf, fs, c);
					if (f.known)
						f.v = sub == 4 ? Itof(f.v, kShift[bc]) : Ftoi(f.v, kShift[bc]);
					st.vf[ft][c] = f;
					s.writeU[ft] |= 1 << c;
				}
				return true;
			}
			if (sub <= 3 || sub == 6) // broadcast to ACC
				read(fs, dest), read(ft, 1 << bc);
			else if (sub == 7 && bc == 3) // CLIP
				read(fs, 7), read(ft, 8);
			else if (sub == 7 && bc == 1) // ABS
				read(fs, dest), write(ft);
			else if (sub >= 7 && sub <= 9) // Q and I to ACC
				read(fs, dest);
			else if (sub == 11 && bc == 2) // OPMULA
				read(fs, 7), read(ft, 7);
			else if (sub == 10 || (sub == 11 && bc < 2))
			{
				if (bc == 3)
					return false;
				read(fs, dest), read(ft, dest);
			}
			else if (!(sub == 11 && bc == 3)) // NOP
				return false;
			return true;
		}

		bool Specialiser::Lower(const ViFile& vi, const VfFile& vf, u16 prevMask, State& st, u32 pc, u32 l, Slot& s, Flow& o)
		{
			const u32 op = l >> 25, dest = Bits((l >> 21) & 15), ft = (l >> 16) & 31, fs = (l >> 11) & 31, id = (l >> 6) & 15;
			const u32 it = ft & 15, is = fs & 15;
			s.kind = kPure;
			const auto known = [](const IVal& v) { return v.fixed && v.n == 1; };
			const auto readVi = [&](u32 r) { s.viRead |= r ? (1 << r) : 0; };
			const auto setVi = [&](u32 r, const IVal& v) {
				if (r)
					st.vi[r] = v, s.viWrite |= 1 << r;
			};
			// Written by an integer operation: a branch in the next slot sees what was there before it (before the first of
			// several in a row). The flag readers and the loads are exempt, as in microVU (analyzeBranchVI).
			const auto alu = [&](u32 r) {
				if (!r)
					return;
				st.prevMask |= 1 << r;
				if (!(prevMask & (1 << r)))
					st.prev[r] = vi[r];
			};
			const auto constant = [&](u32 r) { // a known result: a constant in place of the operation
				if (u32 c; r && known(st.vi[r]) && ConstVi(r, st.vi[r].v[0], c))
					s.l = c, s.viRead = 0, s.readWas = s.readL, s.readL.fill(0);
			};
			const auto branchVi = [&](u32 r) { return (prevMask & (1 << r)) ? st.prev[r] : vi[r]; };
			const auto loadF = [&](const IVal& base, s32 off) {
				for (u32 c = 0; ft && c < 4; c++)
				{
					if (!(dest & (1 << c)))
						continue;
					FVal f;
					if (!base.n || !base.fixed)
						f.t = base.t.Loaded();
					if (known(base))
						if (const int cell = CellAt((((base.v[0] + off) & 0x3ff) << 2) | c); cell >= 0)
							f = CellNow(st, cell);
					st.vf[ft][c] = f;
					s.writeL[ft] |= 1 << c;
				}
			};
			const auto loadI = [&](const IVal& base, s32 off) {
				IVal v;
				v.t = known(base) ? Taint() : base.t.Loaded();
				if (std::popcount(dest) != 1)
					return Fail("an integer load of several components");
				if (known(base))
					if (const int cell = CellAt((((base.v[0] + off) & 0x3ff) << 2) | std::countr_zero(dest)); cell >= 0)
						v = ToInt(CellNow(st, cell));
				setVi(it, v);
				return true;
			};
			const auto stored = [&]() { // the values of a VF store
				std::array<FVal, 4> v;
				for (u32 c = 0; c < 4; c++)
					v[c] = Vf(vf, fs, c);
				s.readL[fs] |= dest;
				return v;
			};
			const auto storedInt = [&]() { // ... of an integer one: 16 bits, zero extended
				std::array<FVal, 4> v;
				if (known(vi[it]))
					v.fill(FVal::Known(vi[it].v[0]));
				readVi(it);
				return v;
			};
			// The address in the immediate field, over VI00, when it is known; else the register is read.
			const auto address = [&](u32 reg, s32 off, u32 opcode, u32 keep) {
				if (known(vi[reg]))
				{
					s.l = (opcode << 25) | (l & keep) | ((vi[reg].v[0] + off) & 0x3ff);
					return true;
				}
				readVi(reg);
				return false;
			};
			constexpr u32 kDest = 0x01e00000, kFt = 0x001f0000, kFs = 0x0000f800;

			switch (op)
			{
				case 0x00: // LQ
					loadF(vi[is], Imm11(l));
					address(is, Imm11(l), 0, kDest | kFt);
					return true;
				case 0x01: // SQ
					s.kind = kStore;
					address(it, Imm11(l), 1, kDest | kFs);
					return Store(st, vi[it], Imm11(l), dest, stored());
				case 0x04: // ILW
					if (!loadI(vi[is], Imm11(l)))
						return false;
					address(is, Imm11(l), 4, kDest | kFt);
					// (a branch in the next slot waits for a load, but not for the IADDIU that would replace it)
					if (const u32 nx = L(pc + 1) >> 25; nx < 0x20 || nx > 0x2f || (U(pc + 1) >> 31))
						constant(it);
					return true;
				case 0x05: // ISW
				{
					s.kind = kStore;
					const std::array<FVal, 4> v = storedInt();
					address(is, Imm11(l), 5, kDest | kFt);
					return Store(st, vi[is], Imm11(l), dest, v);
				}
				case 0x08: // IADDIU
				case 0x09: // ISUBIU
					readVi(is);
					setVi(it, Bin(vi[is], IVal::Const(Imm15(l)), op & 1));
					alu(it);
					constant(it);
					return true;
				case 0x11: // FCSET
				case 0x15: // FSSET
					s.kind = kOther;
					return true;
				case 0x10: // FCEQ
				case 0x12: // FCAND
				case 0x13: // FCOR
					setVi(1, IVal());
					return true;
				case 0x14: // FSEQ
				case 0x16: // FSAND
				case 0x17: // FSOR
				case 0x1c: // FCGET
				case 0x18: // FMEQ
				case 0x1a: // FMAND
				case 0x1b: // FMOR
					if (op == 0x18 || op == 0x1a || op == 0x1b)
						readVi(is);
					setVi(it, IVal());
					return true;
				case 0x20: // B
				case 0x21: // BAL
				case 0x24: // JR
				case 0x25: // JALR
				{
					s.kind = kJump;
					u32 t = pc + 1 + Imm11(l);
					if (op >= 0x24)
					{
						const IVal v = branchVi(is);
						if (!known(v))
						{
							if (!Demand(v.t))
								return Fail("a jump through an unknown register");
							listJump_ = true;
							return false;
						}
						t = v.v[0];
						jumps_++;
					}
					s.l = kNopL;
					if (op & 1)
					{
						setVi(it, IVal::Const(pc + 2));
						alu(it);
						constant(it);
					}
					o = {1, t & (kSlots - 1)};
					return true;
				}
				case 0x28: // IBEQ
				case 0x29: // IBNE
				case 0x2c: // IBLTZ
				case 0x2d: // IBGTZ
				case 0x2e: // IBLEZ
				case 0x2f: // IBGEZ
				{
					const IVal a = branchVi(is), b = op < 0x2a ? branchVi(it) : IVal::Const(0);
					const u32 t = (pc + 1 + Imm11(l)) & (kSlots - 1);
					if (known(a) && known(b))
					{
						const s16 x = static_cast<s16>(a.v[0]), y = static_cast<s16>(b.v[0]);
						const bool taken = op == 0x28 ? x == y : op == 0x29 ? x != y : op == 0x2c ? x < 0 : op == 0x2d ? x > 0 : op == 0x2e ? x <= 0 : x >= 0;
						s.kind = kJump;
						s.l = kNopL;
						o = {1, taken ? t : pc + 2};
						return true;
					}
					// A forward branch on list words alone is part of the decoding. (A backward one counts elements.)
					Taint both = a.t;
					both.Add(b.t);
					if (t > pc && Demand(both, false))
						return false;
					if (t <= pc && unroll_[t])
						return Demand(both) ? false : Fail("a loop that stores at unknown addresses");
					if (t <= pc && !loop_[t])
						loop_[t] = again_ = true;
					s.kind = kBranch;
					readVi(is);
					if (op < 0x2a)
						readVi(it);
					o = {2, t};
					return true;
				}
				case 0x40:
					break;
				default:
					return Fail("an unknown lower instruction");
			}

			const u32 fn = l & 63;
			if (fn == 0x30 || fn == 0x31 || fn == 0x34 || fn == 0x35) // IADD, ISUB, IAND, IOR
			{
				readVi(is), readVi(it);
				setVi(id, Bin(vi[is], vi[it], fn == 0x30 ? 0 : fn == 0x31 ? 1 : fn == 0x34 ? 2 : 3));
				alu(id);
				constant(id);
				return true;
			}
			if (fn == 0x32) // IADDI
			{
				readVi(is);
				setVi(it, Bin(vi[is], IVal::Const(static_cast<u32>(static_cast<s32>(((l >> 6) & 31) << 27) >> 27)), 0));
				alu(it);
				constant(it);
				return true;
			}
			if (fn < 0x3c)
				return Fail("an unknown lower instruction");
			const u32 fsf = (l >> 21) & 3, ftf = (l >> 23) & 3, k = (((l >> 6) & 31) << 2) | (l & 3);
			switch (k)
			{
				case 0x30: // MOVE
				case 0x31: // MR32
					for (u32 c = 0; c < 4; c++)
					{
						if (!(dest & (1 << c)))
							continue;
						const u32 from = k & 1 ? (c + 1) & 3 : c;
						s.readL[fs] |= 1 << from;
						if (ft)
							st.vf[ft][c] = Vf(vf, fs, from), s.writeL[ft] |= 1 << c;
					}
					return true;
				case 0x34: // LQI
				case 0x36: // LQD
				{
					const s32 before = k == 0x36 ? -1 : 0;
					loadF(vi[is], before);
					if (address(is, before, 0, kDest | kFt))
						s.plain = s.l, s.l = l;
					readVi(is);
					setVi(is, Bin(vi[is], IVal::Const(k == 0x36 ? 0xffff : 1), 0));
					alu(is);
					return true;
				}
				case 0x35: // SQI
				case 0x37: // SQD
				{
					const s32 before = k == 0x37 ? -1 : 0;
					s.kind = kStore;
					const std::array<FVal, 4> v = stored();
					if (address(it, before, 1, kDest | kFs))
						s.plain = s.l, s.l = l;
					readVi(it);
					setVi(it, Bin(vi[it], IVal::Const(k == 0x37 ? 0xffff : 1), 0));
					alu(it);
					return Store(st, vi[it], before, dest, v);
				}
				case 0x38: // DIV
				case 0x3a: // RSQRT
					s.readL[fs] |= 1 << fsf;
					[[fallthrough]];
				case 0x39: // SQRT
					s.kind = kOther;
					s.readL[ft] |= 1 << ftf;
					return true;
				case 0x3b: // WAITQ
				case 0x7b: // WAITP
					s.kind = kOther;
					return true;
				case 0x3c: // MTIR
					s.readL[fs] |= 1 << fsf;
					setVi(it, ToInt(Vf(vf, fs, fsf)));
					alu(it);
					constant(it);
					return true;
				case 0x3d: // MFIR
					readVi(is);
					for (u32 c = 0; ft && c < 4; c++)
					{
						if (!(dest & (1 << c)))
							continue;
						FVal f{false, 0, vi[is].t};
						if (known(vi[is]))
							f = FVal::Known(static_cast<u32>(static_cast<s32>(static_cast<s16>(vi[is].v[0]))));
						st.vf[ft][c] = f;
						s.writeL[ft] |= 1 << c;
					}
					return true;
				case 0x3e: // ILWR
					readVi(is);
					return loadI(vi[is], 0);
				case 0x3f: // ISWR
				{
					s.kind = kStore;
					readVi(is);
					const std::array<FVal, 4> v = storedInt();
					return Store(st, vi[is], 0, dest, v);
				}
				case 0x64: // MFP
					for (u32 c = 0; ft && c < 4; c++)
						if (dest & (1 << c))
							st.vf[ft][c] = FVal(), s.writeL[ft] |= 1 << c;
					return true;
				case 0x68: // XTOP
				case 0x69: // XITOP
					setVi(it, IVal::Const(k & 1 ? itop_ : top_));
					alu(it);
					constant(it);
					return true;
				case 0x6c: // XGKICK
					s.kind = kOther;
					readVi(is);
					return true;
				case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: // the EFU
				case 0x78: case 0x79: case 0x7a: case 0x7c: case 0x7d: case 0x7e:
					s.kind = kOther;
					s.readL[fs] |= 15;
					return true;
				default: // the random number unit, and what is no instruction
					return Fail("a lower instruction it does not follow");
			}
		}

		bool Specialiser::Step(State& st, u32 pc, Slot& s, Flow& o)
		{
			const u32 u = U(pc), l = L(pc);
			at_ = pc;
			if ((u >> 27) & 3) // D / T
				return Fail("a debug bit");
			// Both words read the registers as they were before the slot; where both write one, the upper's stays.
			const ViFile vi = st.vi;
			const VfFile vf = st.vf;
			const u16 prevMask = st.prevMask;
			st.prevMask = 0;
			s.u = u;
			s.l = l;
			if (u >> 31) // the lower word is a constant for I
				s.kind = kOther;
			else
			{
				if (!Lower(vi, vf, prevMask, st, pc, l, s, o))
					return false;
				s.viWas = ReadsVi(l);
				s.loadWas = IsLoadVi(l);
				for (u32 r = 0; r < 32; r++)
					s.readWas[r] |= s.readL[r];
			}
			if (!Upper(vf, st, u & 0x7ffffff, s))
				return Fail("an unknown upper instruction");
			return !again_;
		}

		// What is known in every state the program ends in need not be computed: the caller writes it.
		void Specialiser::AtEnd(const State& st, u32 pc)
		{
			exits_.push_back({static_cast<u16>(start_ + out_.size()), static_cast<u16>(pc)});
			const auto note = [](int& have, u32& value, bool known, u32 v) {
				if (!known || (have == 1 && value != v))
					have = -1;
				else if (!have)
					have = 1, value = v;
			};
			for (u32 r = 1; r < 16; r++)
				note(endViKnown_[r], endVi_[r], st.vi[r].fixed && st.vi[r].n == 1, st.vi[r].v[0]);
			for (u32 r = 1; r < 32; r++)
				for (u32 c = 0; c < 4; c++)
					note(endVfKnown_[r][c], endVf_[r][c], st.vf[r][c].known, st.vf[r][c].v);
		}

		void Specialiser::Walk()
		{
			out_.clear();
			heads_.clear();
			seen_.clear();
			todo_.clear();
			stored_.reset();
			endViKnown_ = {};
			endVfKnown_ = {};
			regsNeeded_ = 0;
			jumps_ = 0;
			exits_.clear();
			{
				// One slot of its own in front: IADDIU VI00 with a number made of the program, so that every program made
				// from one entry begins differently (compiled routines are filed under their first pair).
				Slot id;
				id.kind = kOther;
				out_.push_back(id);
			}

			State st;
			st.vi[0] = IVal::Const(0);
			for (u32 r = 1; r < 16; r++)
			{
				IVal& v = st.vi[r];
				v.regs = static_cast<u16>(1 << r);
				bool fits = true;
				for (const u16 x : entry_[r])
					fits = fits && v.Add(x);
				if (!fits)
					v.n = 0;
			}
			todo_.push_back({start_, std::move(st), -1});
			while (!todo_.empty())
			{
				Todo t = std::move(todo_.back());
				todo_.pop_back();
				u32 pc = t.pc;
				State& s = t.st;
				for (;;)
				{
					if (pc + 2 >= kSlots)
					{
						Fail("runs off the program memory");
						return;
					}
					const int here = static_cast<int>(out_.size());
					if (loop_[pc])
					{
						AtHead(pc, s);
						t.path = static_cast<int>(pc);
					}
					path_ = t.path;
					if (again_ || fail_)
						return;
					if (t.from >= 0)
						out_[t.from].target = here;
					t.from = -1;
					const auto [it, fresh] = seen_.try_emplace(Key(pc, s), static_cast<int>(out_.size()));
					if (!fresh) // written already: go there
					{
						if (const u32 op = L(pc) >> 25; s.prevMask && op >= 0x20 && op <= 0x2f && !(U(pc) >> 31))
						{
							Fail("a branch that depends on the slot before a join");
							return;
						}
						Slot b;
						b.kind = kJump;
						b.target = it->second;
						out_.push_back(b);
						out_.push_back(Slot());
						break;
					}
					if (out_.size() > kSlots)
					{
						Fail("too long");
						return;
					}
					Slot a, d;
					Flow o, od;
					if (!Step(s, pc, a, o))
						return;
					const bool end = (U(pc) >> 30) & 1;
					a.last = end;
					out_.push_back(a);
					if (!end && !o.branch)
					{
						pc++;
						continue;
					}
					const int me = static_cast<int>(out_.size()) - 1;
					if (!Step(s, pc + 1, d, od))
						return;
					if (od.branch || (end && o.branch) || ((U(pc + 1) >> 30) & 1))
					{
						Fail("a branch or an end where none is followed");
						return;
					}
					out_.push_back(d);
					if (end)
					{
						AtEnd(s, pc + 2);
						break;
					}
					if (o.branch == 2)
					{
						todo_.push_back({o.target, s, me, t.path});
						pc += 2;
					}
					else
						pc = o.target;
				}
			}
			// Store addresses were bounded from the entry values given. Whatever such a register holds at a loop head it may
			// hold at the next entry too (a buffer address a program flips): follow it from all of those.
			for (u32 r = 1; r < 16; r++)
			{
				if (!(regsNeeded_ & (1 << r)))
					continue;
				for (const auto& [pc, b] : bound_)
				{
					if (!b[r].n || b[r].regs != (1 << r) || !(dyn_[pc] & (1 << r)))
						continue;
					for (u32 i = 0; i < b[r].n; i++)
						if (std::find(entry_[r].begin(), entry_[r].end(), b[r].v[i]) == entry_[r].end())
							entry_[r].push_back(b[r].v[i]), again_ = true;
				}
			}
		}

		// What is read after slot j. (j - 1 branches: j is its delay slot.)
		Specialiser::Live Specialiser::After(const std::vector<Live>& live, int j) const
		{
			Live r;
			const auto join = [&](size_t t) {
				r.vi |= live[t].vi;
				for (u32 k = 0; k < 32; k++)
					r.vf[k] |= live[t].vf[k];
			};
			const Slot* const p = j ? &out_[j - 1] : nullptr;
			if (p && p->last)
			{
				// The end: every register stays for whatever runs next, except the ones the caller writes.
				for (u32 k = 1; k < 16; k++)
					r.vi |= endViKnown_[k] == 1 ? 0 : 1 << k;
				for (u32 k = 1; k < 32; k++)
					for (u32 c = 0; c < 4; c++)
						r.vf[k] |= endVfKnown_[k][c] == 1 ? 0 : 1 << c;
				return r;
			}
			if (p && p->target >= 0)
			{
				join(p->target);
				if (p->kind != kBranch)
					return r;
			}
			join(j + 1);
			return r;
		}

		void Specialiser::Drops(const Slot& s, const Live& o, bool& lower, bool& upper)
		{
			lower = (s.kind == kPure || (s.kind == kJump && s.target < 0)) && !(s.viWrite & o.vi);
			upper = s.conv;
			for (u32 k = 1; k < 32; k++)
			{
				lower = lower && !(s.writeL[k] & o.vf[k]);
				upper = upper && !(s.writeU[k] & o.vf[k]);
			}
		}

		// A resolved instruction no longer waits for its operands. That shows only where the program counts cycles instead of
		// waiting: a flag read within four cycles of what sets it, Q or P read with no WAITQ or WAITP since they were started.
		bool Specialiser::SameTiming(const std::vector<bool>& dropL, const std::vector<bool>& dropU) const
		{
			const int n = static_cast<int>(out_.size());
			std::vector<std::vector<int>> preds(n);
			for (int j = 0; j < n; j++)
			{
				const Slot* const p = j ? &out_[j - 1] : nullptr; // (j is its delay slot)
				if (p && p->last)
					continue;
				if (p && p->target >= 0)
				{
					preds[p->target].push_back(j);
					if (p->kind != kBranch)
						continue;
				}
				if (j + 1 < n)
					preds[j + 1].push_back(j);
			}
			// Calls f(slot, distance) for the slots up to `depth` before j, on every path, while f says to go on.
			const auto back = [&](int j, int depth, const auto& f) {
				std::vector<int> best(n, -1); // the most distance left it was reached with
				std::vector<std::pair<int, int>> work{{j, 0}};
				while (!work.empty())
				{
					const auto [k, d] = work.back();
					work.pop_back();
					for (const int q : preds[k])
					{
						if (d + 1 > depth || best[q] >= depth - d)
							continue;
						best[q] = depth - d;
						if (f(q))
							work.push_back({q, d + 1});
					}
				}
			};
			std::vector<bool> lost(n);
			for (int j = 0; j < n; j++)
			{
				const Slot& s = out_[j];
				back(j, 4, [&](int k) {
					const Slot& w = out_[k];
					if (w.loadWas && (w.viWrite & s.viWas))
						lost[j] = lost[j] || dropL[j] || dropL[k] || !IsLoadVi(w.l) || !(ReadsVi(s.l) & w.viWrite);
					for (u32 r = 1; r < 32; r++)
					{
						const u32 wrote = w.writeL[r] | w.writeU[r], writes = (dropL[k] ? 0 : w.writeL[r]) | (dropU[k] ? 0 : w.writeU[r]);
						const u32 read = s.readWas[r] | s.readU[r], reads = (dropL[j] ? 0 : s.readL[r]) | (dropU[j] ? 0 : s.readU[r]);
						if ((wrote & read) && (wrote & read) != (writes & reads))
							lost[j] = true;
					}
					return true;
				});
			}
			for (int j = 0; j < n; j++)
			{
				const Slot& s = out_[j];
				const u32 op = s.l >> 25, k = op == 0x40 && (s.l & 63) >= 0x3c ? (((s.l >> 6) & 31) << 2) | (s.l & 3) : 0;
				const u32 uop = s.u & 63, usub = (s.u >> 6) & 31, ubc = s.u & 3;
				const bool readsFlag = !(s.u >> 31) && !dropL[j] && op >= 0x10 && op <= 0x1c && op != 0x11 && op != 0x15;
				const bool readsQ = uop == 0x1c || uop == 0x20 || uop == 0x21 || uop == 0x24 || uop == 0x25 ||
				                    (uop >= 0x3c && ((usub == 7 && ubc == 0) || ((usub == 8 || usub == 9) && ubc <= 1)));
				const bool readsP = k == 0x64;
				bool ok = true;
				if (readsFlag)
				{
					ok = !lost[j];
					back(j, 4, [&](int q) { return ok = ok && !lost[q]; });
				}
				if (readsQ || readsP)
				{
					// Back to where it was started; the slots in between must not have lost a stall, unless it was waited for.
					const auto wait = [&](const Slot& w) {
						return !(w.u >> 31) && (w.l >> 25) == 0x40 && (w.l & 0x7ff) == (readsQ ? 0x3bfu : 0x7bfu);
					};
					if (wait(s))
						continue;
					bool lostHere = lost[j], started = false;
					back(j, readsQ ? 13 : 54, [&](int q) {
						const Slot& w = out_[q];
						if (wait(w))
							return false;
						const u32 wk = !(w.u >> 31) && (w.l >> 25) == 0x40 && (w.l & 63) >= 0x3c ? (((w.l >> 6) & 31) << 2) | (w.l & 3) : 0;
						if (readsQ ? (wk >= 0x38 && wk <= 0x3a) : (wk >= 0x70 && wk <= 0x7e && wk != 0x7b))
							return started = true, false;
						lostHere = lostHere || lost[q];
						return true;
					});
					ok = !(lostHere && started);
				}
				if (!ok)
					return false;
			}
			return true;
		}

		bool Specialiser::Finish(Spec& out, std::string* why)
		{
			const int n = static_cast<int>(out_.size());
			if (!listJump_)
				return *why = "no jump out of a list", false;
			if (static_cast<u32>(n) + start_ >= kSlots)
				return *why = "too long", false;

			// A branch to a lone jump goes where that goes.
			for (Slot& s : out_)
				for (int hops = 0; hops < 8 && s.target >= 0; hops++)
				{
					const Slot& t = out_[s.target];
					const Slot& d = out_[s.target + 1];
					if (t.kind != kJump || t.target < 0 || t.l != kNopL || t.u != kNopU || d.l != kNopL || d.u != kNopU || d.kind != kPure)
						break;
					s.target = t.target;
				}

			// Loads, moves, conversions and integer work that only fed resolved instructions go; none of them sets a flag.
			std::vector<Live> live(n + 1);
			for (bool change = true; change;)
			{
				change = false;
				for (int j = n - 1; j >= 0; j--)
				{
					const Slot& s = out_[j];
					Live o = After(live, j);
					bool dl, du;
					Drops(s, o, dl, du);
					if (!dl && s.Stepping(o.vi))
						o.vi = static_cast<u16>((o.vi & ~s.viWrite) | s.viRead);
					for (u32 k = 1; k < 32; k++)
						o.vf[k] = static_cast<u8>((o.vf[k] & ~((dl ? 0 : s.writeL[k]) | (du ? 0 : s.writeU[k]))) |
						                          (dl ? 0 : s.readL[k]) | (du ? 0 : s.readU[k]));
					if (!(o == live[j]))
						live[j] = o, change = true;
				}
			}

			out.micro.resize(kSlots * 8);
			const auto put = [&](u32 slot, u32 u, u32 l) {
				std::memcpy(&out.micro[slot * 8], &l, 4);
				std::memcpy(&out.micro[slot * 8 + 4], &u, 4);
			};
			for (u32 p = 0; p < kSlots; p++)
				put(p, kNopU, kNopL);
			out.work = 0;
			std::vector<bool> dropL(n), dropU(n);
			for (int j = 0; j < n; j++)
			{
				const Slot& s = out_[j];
				bool dl, du;
				const Live o = After(live, j);
				Drops(s, o, dl, du);
				dropL[j] = dl;
				dropU[j] = du;
				const u32 u = du ? (s.u & 0xF8000000u) | kNopU : s.u;
				u32 l = dl ? kNopL : s.Stepping(o.vi) ? s.l : s.plain;
				if (s.target >= 0)
				{
					const s32 off = s.target - (j + 1);
					if (off < -1024 || off > 1023)
						return *why = "a branch too far", false;
					l = (s.kind == kBranch ? (s.l & ~0x7ffu) : (0x20u << 25)) | (static_cast<u32>(off) & 0x7ff);
				}
				put(start_ + j, u, l);
				out.work += l != kNopL || (u & 0x7ffffff) != kNopU;
			}
			if (!SameTiming(dropL, dropU))
				return *why = "a stall it takes away may be counted on", false;
			u32 id = top_ * 31 + itop_;
			for (const u8 b : out.micro)
				id = (id ^ b) * 16777619u;
			id = (id ^ (id >> 15)) & 0x7fff;
			put(start_, kNopU, (8u << 25) | ((id & 0x7800) << 10) | (id & 0x7ff));
			out.code = code_;
			out.exits = exits_;
			out.slots = static_cast<u32>(n);
			out.jumps = jumps_;
			out.top = top_;
			out.itop = itop_;
			out.cells.clear();
			for (const CellInfo& c : cells_)
				if (c.demanded)
					out.cells.push_back({c.word, c.entry});
			out.regs.clear();
			out.endVi.clear();
			out.endVf.clear();
			for (u32 r = 1; r < 16; r++)
			{
				if (regsNeeded_ & (1 << r))
					out.regs.push_back({static_cast<u8>(r), entry_[r]});
				if (endViKnown_[r] == 1)
					out.endVi.push_back({static_cast<u8>(r), 0, endVi_[r]});
			}
			for (u32 r = 1; r < 32; r++)
				for (u32 c = 0; c < 4; c++)
					if (endVfKnown_[r][c] == 1)
						out.endVf.push_back({static_cast<u8>(r), static_cast<u8>(c), endVf_[r][c]});
			return true;
		}
	} // namespace

	bool Specialise(const u8* micro, const u8* mem, const u16* vi, u32 startPC, u32 top, u32 itop, Spec& out, std::string* why)
	{
		return Specialiser(micro, mem, vi, startPC, top, itop).Run(out, why);
	}
} // namespace vuaot
