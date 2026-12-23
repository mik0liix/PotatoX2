// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Dependency analysis of a fused step's probe shader (see GSFuseProof.h). Flow-insensitive over memory and
// iterated to a fixed point, so loops, phis and stores before loads are all covered; every unknown is a union.

#include "GS/Renderers/Vulkan/GSFuseProof.h"

#include <array>
#include <cstring>
#include <unordered_map>

namespace
{
	struct Sc
	{
		u16 any = 0;      // deps of the whole value (always valid)
		bool bits = false; // per-bit tracking valid (ints, and floats holding an exact int)
		u32 kmask = 0, kval = 0; // known bits (bits only)
		std::array<u16, 32> b{};  // per-bit deps (bits only)

		static Sc Generic(u16 d) { Sc s; s.any = d; return s; }
		static Sc Const(u32 v)
		{
			Sc s;
			s.bits = true;
			s.kmask = 0xffffffffu;
			s.kval = v;
			return s;
		}
		u16 All() const
		{
			if (!bits)
				return any;
			u16 d = 0;
			for (int i = 0; i < 32; i++)
				if (!(kmask >> i & 1))
					d |= b[i];
			return d;
		}
		bool operator==(const Sc& o) const
		{
			return any == o.any && bits == o.bits && kmask == o.kmask && kval == o.kval && b == o.b;
		}
	};

	Sc Join(const Sc& a, const Sc& c)
	{
		if (a.bits && c.bits)
		{
			Sc r;
			r.bits = true;
			for (int i = 0; i < 32; i++)
			{
				const bool ka = a.kmask >> i & 1, kc = c.kmask >> i & 1;
				const u32 va = a.kval >> i & 1, vc = c.kval >> i & 1;
				if (ka && kc && va == vc)
				{
					r.kmask |= 1u << i;
					r.kval |= va << i;
				}
				else
					r.b[i] = (ka ? 0 : a.b[i]) | (kc ? 0 : c.b[i]);
			}
			r.any = r.All();
			return r;
		}
		return Sc::Generic(a.All() | c.All());
	}

	using Val = std::vector<Sc>;

	struct Type
	{
		u32 op = 0;
		u32 count = 1; // flattened scalars
		u32 width = 32;
		bool sgn = false;
		std::vector<u32> members; // struct member type ids / [elem, len] for array, vector, matrix
	};

	struct Ptr
	{
		u32 var = 0, off = 0, count = 0;
		bool precise = true;
		// An element picked by an index that is not a constant (a loop over rows): one of `reps` elements, `stride` apart.
		u32 stride = 0, reps = 1;
	};
} // namespace

GSFuseDeps GSFuseAnalyzeProbe(const std::vector<u32>& spv)
{
	GSFuseDeps res;
	if (spv.size() < 5 || spv[0] != 0x07230203u)
		return res;

	std::unordered_map<u32, Type> types;
	std::unordered_map<u32, u32> type_of;   // result id -> type id
	std::unordered_map<u32, Val> vals;      // SSA values and constants
	std::unordered_map<u32, Ptr> ptrs;      // pointer values
	std::unordered_map<u32, Val> mem;       // variable -> flattened scalars
	std::unordered_map<u32, u32> location;  // variable -> Location
	std::unordered_map<u32, u32> storage;   // variable -> storage class
	std::unordered_map<u32, u32> var_type;  // variable -> pointee type
	std::unordered_map<u32, u32> consts_u;  // constant id -> value (scalar ints)
	u32 glsl_ext = 0;
	u16 ctrl = 0;

	struct Ins
	{
		u32 op;
		const u32* w;
		u32 n;
	};
	std::vector<Ins> body;
	bool in_func = false;

	auto flat = [&](u32 t) -> u32 { auto it = types.find(t); return it == types.end() ? 1 : it->second.count; };

	for (size_t i = 5; i < spv.size();)
	{
		const u32 n = spv[i] >> 16, op = spv[i] & 0xffff;
		if (n == 0 || i + n > spv.size())
			return res;
		const u32* w = &spv[i];
		if (op == 54)
			in_func = true;
		if (in_func && op != 59)
		{
			if (op == 57) // OpFunctionCall: the probe must be fully inlined
				return res;
			body.push_back({op, w, n});
			i += n;
			continue;
		}
		switch (op)
		{
			case 11: // OpExtInstImport
				if (std::strncmp(reinterpret_cast<const char*>(&w[2]), "GLSL.std.450", 12) == 0)
					glsl_ext = w[1];
				break;
			case 71: // OpDecorate
				if (n >= 4 && w[2] == 30) // Location
					location[w[1]] = w[3];
				break;
			case 19: case 20: case 25: case 26: case 27: case 33: // void bool image sampler sampledimage function
				types[w[1]] = Type{op, 1};
				break;
			case 21: case 22: // int, float
			{
				Type t{op, 1, w[2]};
				t.sgn = (op == 21) && w[3] != 0;
				types[w[1]] = t;
				break;
			}
			case 23: case 24: // vector, matrix
			{
				Type t{op, flat(w[2]) * w[3]};
				t.members = {w[2], w[3]};
				types[w[1]] = t;
				break;
			}
			case 28: // array
			{
				const u32 len = consts_u.count(w[3]) ? consts_u[w[3]] : 1;
				Type t{op, flat(w[2]) * len};
				t.members = {w[2], len};
				types[w[1]] = t;
				break;
			}
			case 30: // struct
			{
				Type t{op, 0};
				for (u32 k = 2; k < n; k++)
				{
					t.members.push_back(w[k]);
					t.count += flat(w[k]);
				}
				types[w[1]] = t;
				break;
			}
			case 32: // pointer
			{
				Type t{op, 1};
				t.members = {w[3]};
				types[w[1]] = t;
				break;
			}
			case 41: case 42: // true / false
				vals[w[2]] = {Sc::Const(op == 41 ? 1 : 0)};
				type_of[w[2]] = w[1];
				break;
			case 43: // OpConstant
			{
				type_of[w[2]] = w[1];
				const Type& t = types[w[1]];
				if (t.op == 21)
				{
					consts_u[w[2]] = w[3];
					vals[w[2]] = {Sc::Const(w[3])};
				}
				else
				{
					float f;
					std::memcpy(&f, &w[3], 4);
					Sc s;
					const float r = static_cast<float>(static_cast<s64>(f));
					if (f >= 0.0f && f < 16777216.0f && r == f)
					{
						s = Sc::Const(static_cast<u32>(f)); // a float constant holding an exact int
					}
					vals[w[2]] = {s};
				}
				break;
			}
			case 44: // OpConstantComposite
			{
				type_of[w[2]] = w[1];
				Val v;
				for (u32 k = 3; k < n; k++)
				{
					const Val& c = vals[w[k]];
					v.insert(v.end(), c.begin(), c.end());
				}
				vals[w[2]] = v;
				break;
			}
			case 1: // OpUndef: some value no input chooses, nothing known of its bits
				type_of[w[2]] = w[1];
				vals[w[2]] = Val(flat(w[1]), Sc::Generic(0));
				break;
			case 46: // OpConstantNull
				type_of[w[2]] = w[1];
				vals[w[2]] = Val(flat(w[1]), Sc::Const(0));
				break;
			case 59: // OpVariable
			{
				const u32 pointee = types[w[1]].members.empty() ? 0 : types[w[1]].members[0];
				storage[w[2]] = w[3];
				var_type[w[2]] = pointee;
				ptrs[w[2]] = Ptr{w[2], 0, flat(pointee), true};
				// Private/Function/Output start as their initializer or zero (an unwritten read is undefined anyway);
				// resources hold values no input changes, but nothing is known of their bits; inputs are set below.
				if (w[3] == 6 || w[3] == 7 || w[3] == 3)
					mem[w[2]] = (n >= 5 && vals.count(w[4]) && vals[w[4]].size() == flat(pointee)) ? vals[w[4]] : Val(flat(pointee), Sc::Const(0));
				else
					mem[w[2]] = Val(flat(pointee), Sc::Generic(0));
				break;
			}
			default:
				break;
		}
		i += n;
	}

	// Inputs: probe_src (0) groups 0-3, probe_rt (1) groups 4-7, probe_fc (2) group 8.
	u32 out_var = 0;
	bool have_out = false;
	for (const auto& [var, sc] : storage)
	{
		const auto loc = location.find(var);
		if (loc == location.end())
		{
			if (sc == 1) // a built-in input: may depend on anything
				for (Sc& s : mem[var])
					s = Sc::Generic(0x1ff);
			continue;
		}
		if (sc == 1) // Input
		{
			Val& m = mem[var];
			for (u32 c = 0; c < m.size(); c++)
				m[c] = Sc::Generic(loc->second == 0 ? (1u << c) : loc->second == 1 ? (16u << c) : 256u);
		}
		else if (sc == 3 && loc->second == 0) // Output probe_out
		{
			out_var = var;
			have_out = true;
		}
	}
	if (!have_out)
		return res;

	auto get = [&](u32 id) -> Val {
		auto it = vals.find(id);
		return it == vals.end() ? Val() : it->second;
	};
	auto all = [&](const Val& v) { u16 d = 0; for (const Sc& s : v) d |= s.All(); return d; };
	auto result_count = [&](u32 type) { return flat(type); };

	// An integer known only as a whole: every bit may depend on all it depends on.
	auto per_bit = [](const Sc& x) -> Sc {
		if (x.bits)
			return x;
		Sc r;
		r.bits = true;
		r.b.fill(x.any);
		r.any = x.any;
		return r;
	};
	// Integer binary op per bit.
	auto bitop = [&per_bit](const Sc& a0, const Sc& c0, u32 op) -> Sc {
		const Sc a = per_bit(a0), c = per_bit(c0);
		Sc r;
		r.bits = true;
		for (int i = 0; i < 32; i++)
		{
			const bool ka = a.kmask >> i & 1, kc = c.kmask >> i & 1;
			const u32 va = a.kval >> i & 1, vc = c.kval >> i & 1;
			const u16 da = ka ? 0 : a.b[i], dc = kc ? 0 : c.b[i];
			if (op == 199) // and
			{
				if ((ka && !va) || (kc && !vc)) { r.kmask |= 1u << i; }
				else if (ka && kc) { r.kmask |= 1u << i; r.kval |= 1u << i; }
				else r.b[i] = ka ? dc : kc ? da : (da | dc);
			}
			else if (op == 197) // or
			{
				if ((ka && va) || (kc && vc)) { r.kmask |= 1u << i; r.kval |= 1u << i; }
				else if (ka && kc) { r.kmask |= 1u << i; }
				else r.b[i] = ka ? dc : kc ? da : (da | dc);
			}
			else // xor
			{
				if (ka && kc) { r.kmask |= 1u << i; r.kval |= (va ^ vc) << i; }
				else r.b[i] = da | dc;
			}
		}
		r.any = r.All();
		return r;
	};
	auto shift = [&per_bit](const Sc& a0, const Sc& s, u32 op, u32 width) -> Sc {
		if (!s.bits || s.kmask != 0xffffffffu)
			return Sc::Generic(a0.All() | s.All());
		const Sc a = per_bit(a0);
		const u32 k = s.kval;
		if (k >= width)
			return Sc::Generic(a.All());
		Sc r;
		r.bits = true;
		for (int i = 0; i < 32; i++)
		{
			int src;
			if (op == 196)
				src = i - static_cast<int>(k);
			else
				src = i + static_cast<int>(k);
			if (i >= static_cast<int>(width))
				src = -2; // above the type: known zero
			if (src == -2 || (op == 196 && src < 0) || (op == 194 && src >= static_cast<int>(width)))
			{
				r.kmask |= 1u << i;
				continue;
			}
			if (op == 195 && src >= static_cast<int>(width))
				src = static_cast<int>(width) - 1; // sign copies
			if (a.kmask >> src & 1)
			{
				r.kmask |= 1u << i;
				r.kval |= (a.kval >> src & 1) << i;
			}
			else
				r.b[i] = a.b[src];
		}
		r.any = r.All();
		return r;
	};
	// A float holding an exact int stays bit-tracked through conversions while it fits 24 bits.
	auto fits24 = [](const Sc& a) { return a.bits && (a.kmask & 0xff000000u) == 0xff000000u && (a.kval & 0xff000000u) == 0; };

	bool changed = true;
	for (int iter = 0; changed && iter < 64; iter++)
	{
		changed = false;
		auto set = [&](u32 id, Val v) {
			auto it = vals.find(id);
			if (it == vals.end() || it->second.size() != v.size() ||
				!std::equal(v.begin(), v.end(), it->second.begin()))
			{
				vals[id] = std::move(v);
				changed = true;
			}
		};
		for (const Ins& in : body)
		{
			const u32* w = in.w;
			const u32 op = in.op, n = in.n;
			switch (op)
			{
				case 54: case 55: case 56: case 248: case 249: case 253: case 254: case 246: case 247:
					break; // function, param, end, label, branch, return, loop/selection merge
				case 250: // OpBranchConditional
				{
					const u16 d = all(get(w[1]));
					if ((ctrl | d) != ctrl) { ctrl |= d; changed = true; }
					break;
				}
				case 251: // OpSwitch
				{
					const u16 d = all(get(w[1]));
					if ((ctrl | d) != ctrl) { ctrl |= d; changed = true; }
					break;
				}
				case 252: case 4416: // OpKill, OpTerminateInvocation: the probe has none
					return res;
				case 61: // OpLoad
				{
					const auto p = ptrs.find(w[3]);
					if (p == ptrs.end())
					{
						set(w[2], Val(result_count(w[1]), Sc::Generic(0x1ff)));
						break;
					}
					const Val& m = mem[p->second.var];
					Val v(result_count(w[1]));
					if (p->second.precise && p->second.reps > 1 && p->second.off + (p->second.reps - 1) * p->second.stride + v.size() <= m.size())
					{
						// Which element is not known, which component of it is: any of the elements' own.
						for (u32 c = 0; c < v.size(); c++)
						{
							v[c] = m[p->second.off + c];
							for (u32 e = 1; e < p->second.reps; e++)
								v[c] = Join(v[c], m[p->second.off + e * p->second.stride + c]);
						}
					}
					else if (p->second.precise && p->second.reps == 1 && p->second.off + v.size() <= m.size())
						for (u32 c = 0; c < v.size(); c++)
							v[c] = m[p->second.off + c];
					else
					{
						u16 d = 0;
						for (u32 c = 0; c < p->second.count && p->second.off + c < m.size(); c++)
							d |= m[p->second.off + c].All();
						for (Sc& s : v)
							s = Sc::Generic(d);
					}
					set(w[2], v);
					break;
				}
				case 62: // OpStore
				{
					const auto p = ptrs.find(w[1]);
					if (p == ptrs.end())
						return res; // a store through a pointer not followed
					Val& m = mem[p->second.var];
					const Val v = get(w[2]);
					if (p->second.precise && p->second.off + (p->second.reps - 1) * p->second.stride + v.size() <= m.size())
					{
						for (u32 e = 0; e < p->second.reps; e++)
							for (u32 c = 0; c < v.size(); c++)
							{
								Sc& s = m[p->second.off + e * p->second.stride + c];
								const Sc j = Join(s, v[c]);
								if (!(j == s)) { s = j; changed = true; }
							}
					}
					else
					{
						const Sc g = Sc::Generic(all(v));
						for (u32 c = 0; c < p->second.count && p->second.off + c < m.size(); c++)
						{
							const Sc j = Join(m[p->second.off + c], g);
							if (!(j == m[p->second.off + c])) { m[p->second.off + c] = j; changed = true; }
						}
					}
					break;
				}
				case 65: case 66: // OpAccessChain
				{
					const auto b = ptrs.find(w[3]);
					if (b == ptrs.end())
						break;
					Ptr p = b->second;
					// Walk the pointee type of the base.
					u32 t = (p.var == w[3]) ? var_type[p.var] : 0;
					if (!t)
					{
						// Base is itself a chain: keep it imprecise.
						p.precise = false;
						if (p.reps > 1)
							p.count = flat(var_type[p.var]), p.off = 0, p.reps = 1; // anywhere in the variable
						ptrs[w[2]] = p;
						break;
					}
					// Re-derive from the variable for chains of chains: only direct chains are precise.
					for (u32 k = 4; k < n && p.precise; k++)
					{
						const Type& tt = types[t];
						const auto ci = consts_u.find(w[k]);
						if (ci == consts_u.end())
						{
							// An index that depends on no input (a loop counter) picks one of the elements, the same for every input.
							if ((tt.op == 24 || tt.op == 28) && p.reps == 1 && all(get(w[k])) == 0 && flat(tt.members[0]) != 0)
							{
								p.stride = flat(tt.members[0]);
								p.reps = flat(t) / p.stride;
								t = tt.members[0];
								p.count = p.stride;
								continue;
							}
							p.precise = false;
							break;
						}
						const u32 idx = ci->second;
						if (tt.op == 30)
						{
							u32 off = 0;
							for (u32 m = 0; m < idx && m < tt.members.size(); m++)
								off += flat(tt.members[m]);
							p.off += off;
							t = idx < tt.members.size() ? tt.members[idx] : 0;
						}
						else if (tt.op == 23 || tt.op == 24 || tt.op == 28)
						{
							p.off += idx * flat(tt.members[0]);
							t = tt.members[0];
						}
						else
						{
							p.precise = false;
							break;
						}
						p.count = flat(t);
					}
					// Lost after an element of unknown place: anywhere in the variable.
					if (p.reps > 1 && (!p.precise || p.off + (p.reps - 1) * p.stride + p.count > flat(var_type[p.var])))
						p.precise = false, p.count = flat(var_type[p.var]), p.off = 0, p.reps = 1;
					ptrs[w[2]] = p;
					break;
				}
				case 79: // OpVectorShuffle
				{
					const Val a = get(w[3]), c = get(w[4]);
					Val v;
					for (u32 k = 5; k < n; k++)
					{
						const u32 s = w[k];
						if (s == 0xffffffffu)
							v.push_back(Sc::Generic(0));
						else
							v.push_back(s < a.size() ? a[s] : (s - a.size() < c.size() ? c[s - a.size()] : Sc::Generic(all(a) | all(c))));
					}
					set(w[2], v);
					break;
				}
				case 80: // OpCompositeConstruct
				{
					Val v;
					for (u32 k = 3; k < n; k++)
					{
						const Val c = get(w[k]);
						v.insert(v.end(), c.begin(), c.end());
					}
					set(w[2], v);
					break;
				}
				case 81: // OpCompositeExtract
				{
					const Val c = get(w[3]);
					u32 t = type_of.count(w[3]) ? type_of[w[3]] : 0;
					u32 off = 0;
					bool ok = t != 0;
					for (u32 k = 4; k < n && ok; k++)
					{
						const Type& tt = types[t];
						if (tt.op == 30)
						{
							for (u32 m = 0; m < w[k] && m < tt.members.size(); m++)
								off += flat(tt.members[m]);
							t = w[k] < tt.members.size() ? tt.members[w[k]] : 0;
						}
						else if (tt.op == 23 || tt.op == 24 || tt.op == 28)
						{
							off += w[k] * flat(tt.members[0]);
							t = tt.members[0];
						}
						else
							ok = false;
						ok = ok && t != 0;
					}
					const u32 cnt = result_count(w[1]);
					Val v(cnt);
					for (u32 k = 0; k < cnt; k++)
						v[k] = (ok && off + k < c.size()) ? c[off + k] : Sc::Generic(all(c));
					set(w[2], v);
					break;
				}
				case 82: // OpCompositeInsert
				{
					Val c = get(w[4]);
					const Val o = get(w[3]);
					u32 t = type_of.count(w[4]) ? type_of[w[4]] : 0;
					u32 off = 0;
					bool ok = t != 0;
					for (u32 k = 5; k < n && ok; k++)
					{
						const Type& tt = types[t];
						if (tt.op == 30)
						{
							for (u32 m = 0; m < w[k] && m < tt.members.size(); m++)
								off += flat(tt.members[m]);
							t = w[k] < tt.members.size() ? tt.members[w[k]] : 0;
						}
						else if (tt.op == 23 || tt.op == 24 || tt.op == 28)
						{
							off += w[k] * flat(tt.members[0]);
							t = tt.members[0];
						}
						else
							ok = false;
					}
					if (ok)
						for (u32 k = 0; k < o.size() && off + k < c.size(); k++)
							c[off + k] = o[k];
					else
						for (Sc& s : c)
							s = Sc::Generic(s.All() | all(o));
					set(w[2], c);
					break;
				}
				case 83: case 113: case 114: // copy, UConvert, SConvert
				case 124: // OpBitcast (int <-> int keeps bits; int <-> float handled as generic below)
				{
					Val v = get(w[3]);
					const u32 cnt = result_count(w[1]);
					if (op == 124)
					{
						const u32 rt = type_of.count(w[3]) ? type_of[w[3]] : 0;
						const Type& a = types[types[w[1]].op == 23 ? types[w[1]].members[0] : w[1]];
						const Type& b = types[rt && types[rt].op == 23 ? types[rt].members[0] : rt];
						if (a.op != b.op)
							for (Sc& s : v)
								s = Sc::Generic(s.All());
					}
					v.resize(cnt, Sc::Generic(all(v)));
					set(w[2], v);
					break;
				}
				case 109: case 110: // FToU, FToS: exact-int floats keep their bits
				case 111: case 112: // SToF, UToF
				{
					Val v = get(w[3]);
					for (Sc& s : v)
						if (!fits24(s))
							s = Sc::Generic(s.All());
					set(w[2], v);
					break;
				}
				case 194: case 195: case 196: // shifts
				{
					const Val a = get(w[3]), s = get(w[4]);
					const u32 width = types[types[w[1]].op == 23 ? types[w[1]].members[0] : w[1]].width;
					Val v(a.size());
					for (u32 k = 0; k < a.size(); k++)
						v[k] = shift(a[k], s.size() == a.size() ? s[k] : (s.empty() ? Sc::Generic(0) : s[0]), op, width);
					set(w[2], v);
					break;
				}
				case 197: case 198: case 199: // or xor and
				{
					const Val a = get(w[3]), c = get(w[4]);
					Val v(a.size());
					for (u32 k = 0; k < a.size(); k++)
						v[k] = bitop(a[k], k < c.size() ? c[k] : Sc::Generic(all(c)), op);
					set(w[2], v);
					break;
				}
				case 169: // OpSelect: per component join, plus the condition
				{
					const Val cond = get(w[3]), a = get(w[4]), c = get(w[5]);
					Val v(a.size());
					for (u32 k = 0; k < a.size(); k++)
					{
						const u16 cd = (k < cond.size() ? cond[k] : (cond.empty() ? Sc() : cond[0])).All();
						Sc j = Join(a[k], k < c.size() ? c[k] : Sc::Generic(all(c)));
						if (cd)
						{
							if (j.bits)
							{
								for (int i = 0; i < 32; i++)
									if (!(j.kmask >> i & 1))
										j.b[i] |= cd;
								// A known bit that is the same either way stays known.
								j.any = j.All() | cd;
							}
							else
								j.any |= cd;
						}
						v[k] = j;
					}
					set(w[2], v);
					break;
				}
				case 245: // OpPhi
				{
					Val v;
					for (u32 k = 3; k + 1 < n; k += 2)
					{
						const Val c = get(w[k]);
						if (v.empty())
							v = c;
						else
							for (u32 m = 0; m < v.size() && m < c.size(); m++)
								v[m] = Join(v[m], c[m]);
					}
					if (v.empty())
						v = Val(result_count(w[1]), Sc::Generic(0));
					set(w[2], v);
					break;
				}
				case 12: // OpExtInst
				{
					const u32 inst = w[4];
					Val v;
					if (w[3] == glsl_ext && (inst == 1 || inst == 2 || inst == 3 || inst == 8 || inst == 9))
					{
						// Round, RoundEven, Trunc, Floor, Ceil: identity on exact ints.
						v = get(w[5]);
						for (Sc& s : v)
							if (!fits24(s))
								s = Sc::Generic(s.All());
					}
					else
					{
						// Component-wise: each result component depends on the same component of every operand.
						const u32 cnt = result_count(w[1]);
						v = Val(cnt);
						for (u32 k = 5; k < n; k++)
						{
							const Val c = get(w[k]);
							for (u32 m = 0; m < cnt; m++)
								v[m].any |= (c.size() == cnt ? c[m].All() : all(c));
						}
					}
					set(w[2], v);
					break;
				}
				default:
				{
					// Any other result-producing op: component-wise union of operands of the same size, else a
					// union of everything. Operand words that are not value ids contribute nothing.
					if (n < 3 || !types.count(w[1]))
						break;
					const u32 cnt = result_count(w[1]);
					Val v(cnt);
					for (u32 k = 3; k < n; k++)
					{
						const auto it = vals.find(w[k]);
						if (it == vals.end())
							continue;
						const Val& c = it->second;
						for (u32 m = 0; m < cnt; m++)
							v[m].any |= (c.size() == cnt ? c[m].All() : all(c));
					}
					// Exact int arithmetic is not tracked per bit: generic results.
					set(w[2], v);
					break;
				}
			}
			if (op != 62 && n >= 3 && types.count(w[1]) && !type_of.count(w[2]))
				type_of[w[2]] = w[1];
		}
	}
	if (changed)
		return res; // no fixed point: give up
	// Every value the body defines must have been worked out: anything missed would read as "depends on nothing".
	for (const Ins& in : body)
	{
		if (in.n < 3 || in.op == 54 || in.op == 55 || in.op == 59 || !types.count(in.w[1]))
			continue;
		if (ptrs.count(in.w[2]))
			continue;
		const auto v = vals.find(in.w[2]);
		if (v == vals.end() || v->second.size() != flat(in.w[1]))
			return res;
	}

	const Val& o = mem[out_var];
	for (u32 c = 0; c < 4 && c < o.size(); c++)
		res.out[c] = o[c].All() | ctrl;
	res.ok = true;
	return res;
}
