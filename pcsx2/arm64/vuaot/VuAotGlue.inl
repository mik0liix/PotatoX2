// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Included by VuAotStrip.inl.
//
// Glued strips. Where a strip's vertices are a function of one vertex each (VuAotStrip.inl), the way from the first
// call of the vertex routine (the trips that prime its pipeline) to the end of its loop is replaced by a loop over that
// function: no priming, nothing carried from trip to trip, no flags. While two more strips follow, that is all: what the
// new loop does not compute is followed through the region from there; if anything but the next priming could read it, the
// strip loop is left alone. The last two strips also leave behind what the game does: before the loop the primings' stores
// into the scratch quads, after it one block that works out the pipeline's registers and the flags from the last vertices
// (GlueLoop 7; vuoff bit 0x80000000: those two go the game's way).
//
//   P -> A(prime) -> ... -> B(first trip) -> C(loop) -> X     becomes
//   P -> tests -> set-up -> V(one vertex, on itself) -> X     with A.. as the way out of every test
//             \-> scratch -> set-up -> V -> leftovers -> X     when fewer than two strips follow

namespace strip
{
	// An address as an integer variable, a number of steps and a constant, from the variables before node `at`. The same
	// has to hold `turns` trips earlier, before node `first`: where the loop is entered.
	inline bool AsAddress(Path& p, int at, int first, int turns, const Sum& want, const Sum& step, u32& base, s32& steps, s32& c)
	{
		s32 best = 0x7fffffff;
		for (u32 v = var::VI(1); v <= var::VI(15); v++)
		{
			Sum away = want;
			away.Add(p.SumOf(p.Var(at, v)), -1);
			s32 m = 0;
			if (!away.part.empty())
			{
				if (step.part.size() != 1 || step.c || away.part.size() != 1 || away.part.begin()->first != step.part.begin()->first ||
					away.part.begin()->second % step.part.begin()->second)
					continue;
				m = away.part.begin()->second / step.part.begin()->second;
			}
			Sum then = want;
			then.Add(step, -turns - m);
			then.Add(p.SumOf(p.Var(first, v)), -1);
			if (!then.part.empty() || then.c != away.c)
				continue;
			if (std::abs(m) * 4096 + std::abs(away.c) >= best || std::abs(m) > 4 || std::abs(away.c) > 1023)
				continue;
			best = std::abs(m) * 4096 + std::abs(away.c);
			base = v;
			steps = m;
			c = away.c;
		}
		return best != 0x7fffffff;
	}
	// Arithmetic of a one-vertex block on nothing but what comes in unchanged (a matrix row plus zero, a colour times one):
	// taken out of it, its value read from a register of `spare` that the set-up fills.
	inline void Lift(Function& f, const LiveSet& spare, std::vector<std::pair<u32, ValueId>>& lifted)
	{
		if (vuOffBits() & 1073741824)
			return;
		std::vector<ValueId> order;
		int body = -1, entry = -1;
		const Inst* leave = nullptr;
		for (size_t b = 0; b < f.blocks.size(); b++)
			if (f.blocks[b].node >= 0)
				body = static_cast<int>(b);
		LiveSet read, given;
		for (const Inst& i : f.insts)
		{
			if (i.op == Op::LiveIn && i.var < var::Count)
				read.set(i.var), entry = i.block;
			if (i.op == Op::Leave)
				leave = &i;
		}
		for (u32 v = 0; v < var::Count; v++)
			if (leave->args[v] && !(f.insts[leave->args[v]].op == Op::LiveIn && f.insts[leave->args[v]].var == v))
				given.set(v);
		std::vector<u32> room; // whole registers nobody misses: ACC last (it has a price elsewhere)
		for (u32 r = 1; r <= 31; r++)
		{
			bool ok = true;
			for (u32 l = 0; l < 4; l++)
				ok = ok && spare.test(r * 4 + l) && !read.test(r * 4 + l) && !given.test(r * 4 + l);
			if (ok)
				room.push_back(r);
		}
		// the lane an operand is read at (-1: all of them)
		const auto laneOf = [&](const Inst& i, size_t k) -> int {
			if (i.op == Op::Fmac)
				return k == 4 && DecodeUpper(i.word).form != FtForm::Reg ? i.lane : static_cast<int>(k & 3);
			if (i.op == Op::Fmac2 || i.op == Op::Move || i.op == Op::Mr32 || i.op == Op::Opmula || i.op == Op::Opmsub)
				return static_cast<int>(k & 3);
			if (i.op == Op::Div)
				return static_cast<int>((i.word >> (k ? 23 : 21)) & 3);
			if (i.op == Op::StoreQ && k >= 2)
				return static_cast<int>((k - 2) & 3);
			return -1;
		};
		std::vector<u8> fixed(f.insts.size(), 0);
		for (const ValueId v : std::vector<ValueId>(f.blocks[body].insts))
		{
			const Inst i = f.insts[v];
			const auto still = [&](ValueId a) {
				return !a || fixed[a] || f.insts[a].op == Op::Const || (f.insts[a].op == Op::LiveIn && i.op != Op::Leave && f.insts[a].var < 132 && !given.test(f.insts[a].var));
			};
			if (i.op != Op::Fmac || (i.imm & 1) || i.mask != 15 || room.empty() || !std::all_of(i.args.begin(), i.args.end(), still))
				continue;
			// every reader has to take it lane by lane
			bool plain = true;
			for (const Inst& u : f.insts)
				for (size_t k = 0; k < u.args.size(); k++)
					plain = plain && (u.args[k] != v || laneOf(u, k) >= 0);
			if (!plain)
				continue;
			const u32 r = room.front();
			room.erase(room.begin());
			lifted.push_back({r, v});
			ValueId in[4] = {};
			for (size_t u = 1; u < fixed.size(); u++)
				for (size_t k = 0; k < f.insts[u].args.size(); k++)
				{
					if (f.insts[u].args[k] != v)
						continue;
					const int l = laneOf(f.insts[u], k);
					if (!in[l])
					{
						Inst n;
						n.op = Op::LiveIn;
						n.type = Type::Vec;
						n.var = r * 4 + l;
						n.lane = static_cast<u8>(l);
						n.block = entry;
						f.insts.push_back(std::move(n));
						in[l] = static_cast<ValueId>(f.insts.size() - 1);
						f.blocks[entry].insts.push_back(in[l]);
						fixed.push_back(0);
					}
					f.insts[u].args[k] = in[l];
				}
			auto& list = f.blocks[body].insts;
			list.erase(std::remove(list.begin(), list.end(), v), list.end());
		}
	}

	// Numbers a block's values in the order they are made: what comes in, then the operations as they stand (every pass
	// over the values takes a value's operands to come before it).
	inline void Renumber(Function& f)
	{
		std::vector<Inst> insts(1);
		std::vector<ValueId> to(f.insts.size(), 0);
		const auto take = [&](ValueId v) {
			to[v] = static_cast<ValueId>(insts.size());
			insts.push_back(f.insts[v]);
		};
		for (int pass = 0; pass < 2; pass++)
			for (const Block& b : f.blocks)
				for (const ValueId v : b.insts)
					if ((f.insts[v].op == Op::LiveIn) == !pass)
						take(v);
		for (Inst& i : insts)
			for (size_t k = 0; k < i.args.size(); k++)
				i.args[k] = to[i.args[k]];
		for (Block& b : f.blocks)
			for (ValueId& v : b.insts)
				v = to[v];
		f.insts = std::move(insts);
	}
} // namespace strip

// `seg`: the nodes from A to C (C the loop, the one before it its first trip).
bool RegionBuilder::GlueLoop(const std::vector<int>& seg, std::string& why)
{
	using namespace ir;
	const auto no = [&](const char* w) {
		why = w;
		return false;
	};
	const int A = seg.front(), C = seg.back(), B = static_cast<int>(seg.size()) - 2; // (B: its place in the path)
	const int X = nodes_[C]->fall;
	if (X < 0 || X == 0x7fffffff || nodes_[A]->paid || nodes_[X]->paid)
		return no("where the loop leaves to");
	strip::Dag dag;
	strip::Path p(dag);
	for (size_t k = 0; k + 1 < seg.size(); k++)
		p.Push(&nodes_[seg[k]]->fn);
	constexpr int kTurns = 4; // B is trip 0
	for (int k = 1; k <= kTurns; k++)
		p.Push(&nodes_[C]->fn);
	const int R = B + kTurns;
	for (const Inst* l : p.leave)
		if (!l)
			return no("a node without an end");

	// 1. The stores: in every trip the same function of a vertex; before the loop only the primings', into scratch.
	const auto storesOf = [&](int at) {
		std::vector<ValueId> s;
		for (size_t v = 1; v < p.fns[at]->insts.size(); v++)
			if (p.fns[at]->insts[v].op == Op::StoreQ)
				s.push_back(static_cast<ValueId>(v));
		return s;
	};
	for (int at = 0; at <= R; at++)
		for (const Inst& in : p.fns[at]->insts)
			if (in.op == Op::StoreI || in.op == Op::Kick || in.op == Op::Efu || in.op == Op::RUpd || in.op == Op::StatusSet || in.op == Op::ClipSet ||
				in.op == Op::ClipUpd)
				return no("something besides vertices is done on the way");
	const std::vector<ValueId> st = storesOf(R);
	if (st.empty())
		return no("no stores");
	strip::Sum step;
	std::map<int, bool> seen;
	for (size_t k = 0; k < st.size(); k++)
	{
		int form[kTurns + 1][4];
		std::set<std::pair<std::string, std::vector<int>>> places;
		{
			const std::vector<ValueId> x = storesOf(B), y = storesOf(B + 1);
			if (x.size() != st.size() || y.size() != st.size())
				return no("trips that store differently");
			const Inst &a = p.fns[B]->insts[x[k]], &b = p.fns[B + 1]->insts[y[k]];
			step = p.SumOf(p.Val(B + 1, b.args[1], 0));
			step.c += b.imm - a.imm;
			step.Add(p.SumOf(p.Val(B, a.args[1], 0)), -1);
		}
		for (int turn = 1; turn <= kTurns + 1; turn++)
		{
			const int t = turn % (kTurns + 1); // (trip 0 last)
			const int at = B + t;
			const std::vector<ValueId> own = storesOf(at);
			if (own.size() != st.size())
				return no("trips that store differently");
			const Inst& in = p.fns[at]->insts[own[k]];
			strip::Sum s = p.SumOf(p.Val(at, in.args[1], 0));
			s.c += in.imm;
			std::map<int, int> done;
			strip::Leaves l;
			l.known = &places;
			for (int c = 0; c < 4; c++)
				form[t][c] = (in.mask >> (3 - c)) & 1 ? strip::Relative(p, p.Val(at, in.args[2 + c], c), s, step, t, done, l) : 0;
			places.insert(l.places.begin(), l.places.end());
			if (t != 1 && !std::equal(form[t], form[t] + 4, form[1]))
			{
				no("a store that is no function of one vertex");
				for (int c = 0; c < 4; c++)
					if (form[t][c] != form[1][c])
					{
						why += ", trip " + std::to_string(t) + " lane " + std::to_string(c) + ": " + strip::Part(dag, form[t][c], form[1][c]);
						break;
					}
				return false;
			}
		}
	}
	if (step.part.size() > 1 || (step.part.size() == 1 && step.c))
		return no("the step");

	// 2. The one-vertex block. A variable that no trip changes any more comes in; any other is followed to its loads.
	const auto stays = [&](u32 v) { return p.Var(R - 1, v) == p.Var(R - 2, v); };
	const auto counts = [&](u32 v) { // an integer the loop steps by itself
		return v >= var::VI(1) && v <= var::VI(15) && p.leave[R]->args[v] && !strip::Loads(dag, p.Var(R, v), seen);
	};
	strip::Copier vtx(p, nodes_[C]->fn);
	vtx.stop = [&](int at, u32 v) {
		if (at < B)
		{
			vtx.ok = false;
			return true;
		}
		return stays(v) || (at == R - 1 && counts(v));
	};
	const auto stepVar = [&]() -> u32 {
		for (u32 v = var::VI(1); v <= var::VI(15); v++)
			if (strip::Sum s = p.SumOf(p.Var(R - 1, v)); stays(v) && p.Var(B - 1, v) == p.Var(R - 1, v) && !step.part.empty() && s.c == step.c && s.part == step.part)
				return v;
		return 0;
	}();
	std::map<std::pair<u32, s32>, ValueId> placed;
	const auto place = [&](const strip::Sum& want, s32& imm) -> ValueId {
		u32 base = 0;
		s32 m = 0;
		if (!strip::AsAddress(p, R - 1, B - 1, kTurns, want, step, base, m, imm) || (m && !stepVar))
		{
			vtx.ok = false;
			return 0;
		}
		if (const auto it = placed.find({base, m}); it != placed.end())
			return it->second;
		ValueId a = vtx.Live(base);
		for (int k = 0; k < std::abs(m); k++)
		{
			Inst i;
			i.op = Op::IAlu;
			i.type = Type::Int;
			i.sub = static_cast<u16>(m > 0 ? LOp::IADD : LOp::ISUB);
			i.args.push_back(a);
			i.args.push_back(vtx.Live(stepVar));
			a = vtx.Add(std::move(i));
		}
		return placed[{base, m}] = a;
	};
	vtx.address = [&](int at, const Inst& in, s32& imm) -> ValueId {
		strip::Sum s = p.SumOf(p.Val(at, in.args[1], 0));
		s.c += in.imm;
		return place(s, imm);
	};
	std::vector<Inst> out;
	for (const ValueId v : st)
	{
		Inst n = p.fns[R]->insts[v];
		strip::Sum s = p.SumOf(p.Val(R, n.args[1], 0));
		s.c += n.imm;
		ArgVec a;
		a.push_back(0);
		a.push_back(place(s, n.imm));
		for (int c = 0; c < 4; c++)
			a.push_back(n.args[2 + c] ? vtx.Val(R, n.args[2 + c]) : 0);
		n.args = std::move(a);
		out.push_back(std::move(n));
	}
	LiveSet junk; // what the segment changes and the glued loop does not give
	for (int at = 0; at <= R; at++)
		for (u32 v = 0; v < var::Count; v++)
			if (v != var::MEM && p.leave[at]->args[v] && p.Var(R, v) != dag.Make(Op::LiveIn, v, "", {}))
				junk.set(v);
	std::vector<std::pair<u32, ValueId>> gives;
	std::vector<u32> fixed;
	for (u32 v = 0; v < var::Count; v++)
	{
		if (v == var::MEM || !p.leave[R]->args[v])
			continue;
		if (counts(v) || (v < var::S(0) && stays(v) && p.Var(R, v) == p.Var(R - 1, v)))
		{
			const Inst& x = p.fns[R]->insts[p.leave[R]->args[v]];
			if (x.op == Op::Const)
			{
				fixed.push_back(v); // (the set-up gives it once)
				junk.reset(v);
				continue;
			}
			gives.push_back({v, vtx.Val(R, p.leave[R]->args[v])});
			junk.reset(v);
		}
	}
	const ValueId cond = p.leave[R]->args[var::Count] ? vtx.Val(R, p.leave[R]->args[var::Count]) : 0;
	if (!vtx.ok || !cond)
		return no("a vertex that needs more than the last trips");
	std::set<u32> idle;
	ValueId mem = vtx.Live(var::MEM);
	for (Inst& n : out)
	{
		n.args[0] = mem;
		mem = vtx.Add(std::move(n));
	}
	for (const auto& [v, x] : gives)
	{
		// (an integer the loop steps but never looks at - a copy of a pointer - is left to whoever writes it next)
		const auto live = [&](const Inst& i) { return i.op == Op::LiveIn && i.var == v; };
		if (v >= var::VI(1) && v <= var::VI(15) && std::none_of(vtx.f.insts.begin(), vtx.f.insts.end(), live))
		{
			junk.set(v);
			idle.insert(v);
			continue;
		}
		vtx.End(v, x);
	}
	vtx.End(var::MEM, mem);
	vtx.Finish(cond);
	const Function plain = vtx.f; // (before anything is taken out of it)
	std::vector<std::pair<u32, ValueId>> lifted; // (register, the operation of `vtx` whose value the set-up puts there)
	strip::Lift(vtx.f, junk, lifted);

	// 3. The set-up: the integers as they are when the first trip starts. `filled`: registers `more` gives.
	const auto setUp = [&](const Function& body, const std::vector<std::pair<u32, ValueId>>& lifted, const std::set<u32>& filled,
						   const std::function<void(strip::Copier&)>& more, Function& to) -> const char* {
		strip::Copier set(p, nodes_[C]->fn);
		set.stop = [](int at, u32) { return at < 0; };
		for (u32 v = 0; v < var::Count; v++)
		{
			if (v < 128 && filled.count(v / 4))
				continue;
			if (v < 128 && std::any_of(lifted.begin(), lifted.end(), [&](const auto& x) { return x.first == v / 4; }))
				continue; // (filled below)
			if (v == var::MEM || idle.count(v) || p.Var(B - 1, v) == dag.Make(Op::LiveIn, v, "", {}))
				continue;
			const bool read = std::any_of(body.insts.begin(), body.insts.end(), [&](const Inst& i) { return i.op == Op::LiveIn && i.var == v; });
			const bool plain = (read || (v >= var::VI(1) && v <= var::VI(15))) && !strip::Loads(dag, p.Var(B - 1, v), seen);
			if (plain)
			{
				set.End(v, set.Var(B - 1, v));
				if (!p.leave[B]->args[v] && !p.leave[R]->args[v])
					junk.reset(v);
			}
			else if (read)
				return ("a vertex that rests on the priming");
		}
		for (const u32 v : fixed)
			set.End(v, set.Val(R, p.leave[R]->args[v]));
		{
			// what no trip changes, worked out once: in the order the vertex block has it
			std::map<ValueId, ValueId> here;
			const auto get = [&](ValueId x) -> ValueId {
				if (!x)
					return 0;
				if (body.insts[x].op == Op::LiveIn)
				{
					// (it may read a register lifted before it)
					for (const auto& [r, y] : lifted)
						if (body.insts[x].var / 4 == r && body.insts[x].var < 132 && here.count(y))
							return here[y];
					return set.Var(B - 1, body.insts[x].var);
				}
				const auto it = here.find(x);
				return it != here.end() ? it->second : 0;
			};
			for (const auto& [r, y] : lifted)
			{
				Inst n = body.insts[y];
				for (size_t k = 0; k < n.args.size(); k++)
					if (n.args[k] && body.insts[n.args[k]].op == Op::Const)
					{
						if (!here.count(n.args[k]))
						{
							Inst cst = body.insts[n.args[k]];
							here[n.args[k]] = set.Add(std::move(cst));
						}
						n.args[k] = here[n.args[k]];
					}
					else
						n.args[k] = get(n.args[k]);
				here[y] = set.Add(std::move(n));
				for (u32 l = 0; l < 4; l++)
					set.End(r * 4 + l, here[y]);
			}
		}
		if (more)
			more(set);
		if (!set.ok)
			return ("the integers of the loop's start");
		set.Finish(0);
		to = std::move(set.f);
		return nullptr;
	};
	Function setFn;
	if (const char* w = setUp(vtx.f, lifted, {}, nullptr, setFn))
		return no(w);

	strip::Renumber(vtx.f);

	// 4. The branches passed over: each has to go the segment's way.
	struct Test
	{
		ir::Function f;
		u32 kind;
		bool taken;
	};
	std::vector<Test> tests;
	const auto test = [&](strip::Path& q, int at, const Node& n, bool taken) {
		strip::Copier t(q, nodes_[C]->fn);
		t.stop = [](int a, u32) { return a < 0; };
		const ValueId c = t.Val(at, q.leave[at]->args[var::Count]);
		if (!t.ok || !c)
			return false;
		t.Finish(c);
		tests.push_back({std::move(t.f), n.br.branchKind, taken});
		return true;
	};
	std::set<u32> routine; // registers a jump on the way goes through: the one that led to A has to be it
	std::map<u32, u32> returns; // register -> where the segment returns to by it: a link the node before A has to have set
	const auto linkTo = [&](const Function& f, ValueId v) -> u32 { // the address a link holds (~0: it is none)
		if (!v || (f.insts[v].op != Op::Link && f.insts[v].op != Op::IConst))
			return ~0u;
		const u32 pair = f.insts[v].op == Op::IConst ? static_cast<u32>(f.insts[v].imm) : ((env_.rootPC / 8 + f.insts[v].imm) & 0x7ff) + 2;
		return (pair * 8) & 0x3ff8;
	};
	for (int k = 0; k < B; k++)
	{
		const Node& n = *nodes_[seg[k]];
		const int to = seg[k + 1];
		if (n.br.endKind == BlockEnd::CondBranch)
		{
			if (n.taken == n.fall || !test(p, k, n, n.taken == to))
				return no("a branch on the way");
		}
		else if (n.br.endKind == BlockEnd::Jump && n.taken == 0x7fffffff)
		{
			const ValueId j = p.leave[k]->args.size() > var::Count + 1 ? p.leave[k]->args[var::Count + 1] : 0;
			const int je = j ? p.Val(k, j, 0) : 0;
			const strip::Dag::Node e = dag.nodes[je];
			if (const u32 pc = p.Target(je, env_.rootPC); pc != ~0u)
			{
				if (pc != nodes_[to]->pc)
					return no("a jump that goes elsewhere");
				continue;
			}
			if (e.op != Op::LiveIn)
				return no("a jump on the way");
			if (nodes_[to]->pc == nodes_[A]->pc)
				routine.insert(e.key);
			else if (returns.try_emplace(e.key, nodes_[to]->pc).first->second != nodes_[to]->pc)
				return no("a jump on the way");
		}
	}

	// 5. Where the strips end: the branches between the loop and the next A that can lead past it. Two more strips have
	// to follow, so each is asked for this strip and for the next.
	const size_t own = tests.size(); // (up to here: whether this strip goes the segment's way)
	const size_t NN = nodes_.size();
	const auto links = [&](int i) {
		std::vector<int> t;
		const Node& n = *nodes_[i];
		if (n.br.endKind == BlockEnd::EBit)
			return t;
		for (const int x : {n.taken, n.br.endKind == BlockEnd::CondBranch ? n.fall : -1})
			if (x >= 0 && x != 0x7fffffff)
				t.push_back(x);
		for (const auto& j : n.jumps)
			if (j.second >= 0)
				t.push_back(j.second);
		return t;
	};
	// (the way out of the loop is a return shared by several callers: here it is known whose)
	const auto after = [&](int i) {
		std::vector<int> t = links(i);
		if (i != X || nodes_[X]->br.endKind != BlockEnd::Jump || nodes_[X]->taken != 0x7fffffff)
			return t;
		const Inst* l = nullptr;
		for (const Inst& x : nodes_[X]->fn.insts)
			if (x.op == Op::Leave)
				l = &x;
		const ValueId j = l && l->args.size() > var::Count + 1 ? l->args[var::Count + 1] : 0;
		if (!j || nodes_[X]->fn.insts[j].op != Op::LiveIn)
			return t;
		const u32 pc = p.Target(p.Var(R, nodes_[X]->fn.insts[j].var), env_.rootPC);
		if (pc != ~0u)
			t.erase(std::remove_if(t.begin(), t.end(), [&](int x) { return nodes_[x]->pc != pc; }), t.end());
		return t;
	};
	std::vector<u8> back(NN, 0); // can reach A
	back[A] = 1;
	for (bool more = true; more;)
	{
		more = false;
		for (size_t i = 0; i < NN; i++)
			if (!back[i] && !nodes_[i]->alias)
				for (const int t : links(static_cast<int>(i)))
					if (back[t])
						back[i] = 1, more = true;
	}
	std::vector<int> from(NN, -2), q{X};
	from[X] = -1;
	for (size_t k = 0; k < q.size() && from[A] == -2; k++)
		for (const int t : after(q[k]))
			if (from[t] == -2)
				from[t] = q[k], q.push_back(t);
	if (from[A] == -2)
		return no("no next strip");
	std::vector<int> way;
	for (int i = from[A]; i >= 0; i = from[i])
		way.insert(way.begin(), i);
	strip::Path two(dag);
	size_t one = 0; // how much of `two` is this strip
	std::set<int> asked;
	std::set<std::tuple<int, u32, bool>> answers; // (condition, kind, which way goes on) asked for the next strip
	for (int round = 0; round < 2; round++)
	{
		for (const int i : seg)
			two.Push(&nodes_[i]->fn);
		for (size_t k = 0; k < way.size(); k++)
		{
			const Node& n = *nodes_[way[k]];
			two.Push(&n.fn);
			if (!two.leave.back())
				return no("a node without an end");
			if (n.br.endKind != BlockEnd::CondBranch)
				continue;
			const int to = k + 1 < way.size() ? way[k + 1] : A, other = n.taken == to ? n.fall : n.taken;
			if (other >= 0 && other != 0x7fffffff && back[other])
				continue;
			asked.insert(way[k]);
			if (!test(two, static_cast<int>(two.fns.size()) - 1, n, n.taken == to))
				return no("the branch that ends the strips");
			if (round)
				answers.insert({two.Val(static_cast<int>(two.fns.size()) - 1, two.leave.back()->args[var::Count], 0), n.br.branchKind, n.taken == to});
		}
		if (round)
			break;
		// One question, one answer. A strip of another kind takes other nodes and ends at a branch of its own; when that
		// asks what has been asked already (the same expression, the same way on), the answer holds there too.
		one = two.fns.size();
	}
	{
		std::vector<int> from2(NN, -2), q2{A};
		from2[A] = -1;
		for (size_t k = 0; k < q2.size(); k++)
			for (const int t : links(q2[k]))
				if (back[t] && from2[t] == -2)
					from2[t] = q2[k], q2.push_back(t);
		for (const int z : q2)
		{
			const Node& n = *nodes_[z];
			if (n.br.endKind != BlockEnd::CondBranch || asked.count(z) || n.taken == 0x7fffffff || n.fall == 0x7fffffff || n.taken < 0 || n.fall < 0 ||
				back[n.taken] == back[n.fall])
				continue;
			std::vector<int> to;
			for (int i = z; i >= 0; i = from2[i])
				to.insert(to.begin(), i);
			strip::Path other(dag);
			for (size_t k = 0; k < one; k++)
				other.Push(two.fns[k]);
			bool whole = true;
			for (const int i : to)
			{
				other.Push(&nodes_[i]->fn);
				whole = whole && other.leave.back();
			}
			const ValueId c = whole ? other.leave.back()->args[var::Count] : 0;
			if (c && answers.count({other.Val(static_cast<int>(other.fns.size()) - 1, c, 0), n.br.branchKind, back[n.taken] != 0}))
				asked.insert(z);
		}
	}

	// 6. What the glued loop leaves behind wrong must not be read: followed from X through two more strips.
	constexpr int kMore = 2;
	std::vector<std::array<LiveSet, kMore + 1>> at(NN);
	std::vector<std::array<u8, kMore + 1>> met(NN, std::array<u8, kMore + 1>{});
	std::vector<std::pair<int, int>> work{{X, 0}};
	at[X][0] = junk;
	met[X][0] = 1;
	std::set<int> segment(seg.begin(), seg.end());
	const auto self = [&](int i) { return nodes_[i]->br.endKind == BlockEnd::CondBranch && nodes_[i]->taken == i; };
	while (!work.empty())
	{
		const auto [i, c] = work.back();
		work.pop_back();
		const Node& n = *nodes_[i];
		const LiveSet in = at[i][c];
		if (in.none())
			continue;
		const std::vector<u8> t = strip::Rests(n.fn, in);
		const Inst* leave = nullptr;
		for (const Inst& x : n.fn.insts)
		{
			if (x.op == Op::Leave)
				leave = &x;
			else if (x.op == Op::StoreI || x.op == Op::Kick || x.op == Op::StoreQ || x.op == Op::LoadQ || x.op == Op::LoadI)
			{
				if (x.args[1] && t[x.args[1]])
					return no("a leftover read as an address");
				if (x.op == Op::StoreI && x.args[2] && t[x.args[2]])
					return no("a leftover stored");
				if (x.op == Op::StoreQ && nodes_[i]->pc != nodes_[A]->pc)
					for (int l = 0; l < 4; l++)
						if (x.args[2 + l] && ((t[x.args[2 + l]] >> l) & 1))
							return no("a leftover stored");
			}
		}
		if (n.br.endKind == BlockEnd::EBit)
			return no("a leftover at the program's end");
		if (!leave)
			return no("a node without an end");
		for (size_t k = var::Count; k < leave->args.size(); k++)
			if (leave->args[k] && t[leave->args[k]])
				return no("a leftover decides a branch");
		LiveSet o;
		for (u32 v = 0; v < var::Count; v++)
			if (const ValueId a = leave->args[v]; a ? (v < 132 ? (t[a] >> (v & 3)) & 1 : t[a] != 0) : in.test(v))
				o.set(v);
		o.reset(var::MEM);
		const int more = std::min(kMore, c + (segment.count(i) && self(i) ? 1 : 0));
		for (const int to : c ? links(i) : after(i))
		{
			if (c < kMore && asked.count(i) && !back[to])
				continue; // (asked: it does not go there yet)
			const int cc = to == i ? c : more;
			if (cc >= kMore)
			{
				// (the flags' sticky half is no part of what the relaxed STATUS keeps)
				LiveSet rest = o;
				for (u32 k = 0; k < 4; k++)
					rest.reset(var::S(k));
				if (rest.any())
				{
					why = "a leftover that outlives the next strips:";
					for (u32 v = 0; v < var::Count; v++)
						if (rest.test(v))
							why += " " + var::Name(v);
					return false;
				}
				continue;
			}
			const LiveSet m = at[to][cc] | o;
			if (m != at[to][cc] || !met[to][cc])
			{
				at[to][cc] = m;
				met[to][cc] = 1;
				work.push_back({to, cc});
			}
		}
	}

	// 7. The last two strips: what the game would leave behind, as a function of the vertices near the end.
	std::string tail;
	strip::Path deep(dag); // (long enough that no pipeline reaches back to its start)
	constexpr int kDeep = 10;
	for (size_t k = 0; k + 1 < seg.size(); k++)
		deep.Push(&nodes_[seg[k]]->fn);
	for (int k = 1; k <= kDeep; k++)
		deep.Push(&nodes_[C]->fn);
	const int D = B + kDeep;
	strip::Copier scratch(p, nodes_[C]->fn), rest(deep, nodes_[C]->fn);
	Function set2, vtx2;
	LiveSet atOnce; // leftovers the block before the loop gives
	// The vertices a leftover comes from may be gone by then: programs write a vertex where they read it. So the loop of
	// these strips hands the quads it read on, in registers the game leaves junk in: a quad of the last trip, of the one
	// before...
	struct Quad
	{
		ValueId addr;
		u32 base;
		s32 m, imm;
		strip::Sum last; // its address in the last trip
		std::vector<u32> regs; // by trips back
	};
	std::vector<Quad> quads;
	std::vector<u32> room;
	for (u32 r = 1; r <= 31; r++)
	{
		bool ok = true;
		for (u32 l = 0; l < 4; l++)
			ok = ok && junk.test(r * 4 + l) && deep.Var(D, r * 4 + l) != deep.Var(B - 1, r * 4 + l) &&
				std::none_of(plain.insts.begin(), plain.insts.end(), [&](const Inst& i) { return i.op == Op::LiveIn && i.var == r * 4 + l; });
		if (ok)
			room.push_back(r);
	}
	for (const Inst& i : plain.insts)
		if (i.op == Op::LoadQ || i.op == Op::LoadI)
			for (const auto& [k, id] : placed)
				if (id == i.args[1] && std::none_of(quads.begin(), quads.end(), [&](const Quad& x) { return x.addr == id && x.imm == i.imm; }))
				{
					strip::Sum s = deep.SumOf(deep.Var(D - 1, k.first));
					s.Add(step, k.second);
					s.c += i.imm;
					quads.push_back({id, k.first, k.second, i.imm, s, {}});
				}
	if (vuOffBits() & 0x80000000u)
		tail = "off";
	// (the same function in every trip, the first one included: then for a strip of any length)
	for (u32 v = 0; v < var::Count && tail.empty(); v++)
	{
		if (!junk.test(v) || (v >= var::S(0) && v <= var::S(3)))
			continue;
		std::set<std::pair<std::string, std::vector<int>>> places;
		int form = -1;
		for (int turn = 1; turn <= 2 * (kTurns + 1); turn++) // (once to learn the vertex loads, once to compare)
		{
			const int t = turn % (kTurns + 1), at = B + t;
			const Inst& in = p.fns[at]->insts[storesOf(at)[0]];
			strip::Sum s = p.SumOf(p.Val(at, in.args[1], 0));
			s.c += in.imm;
			std::map<int, int> done;
			strip::Leaves l;
			l.known = &places;
			const int e = strip::Relative(p, p.Var(at, v), s, step, t, done, l);
			places.insert(l.places.begin(), l.places.end());
			if (turn <= kTurns + 1)
				continue;
			if (form < 0)
				form = e;
			else if (e != form && strip::Loads(dag, p.Var(at, v), seen))
				tail = "a leftover that depends on the strip's length: " + var::Name(v);
		}
	}
	if (tail.empty())
	{
		// the primings' stores
		scratch.stop = [](int at, u32) { return at < 0; };
		std::vector<Inst> early;
		for (int at = 0; at < B; at++)
			for (const ValueId v : storesOf(at))
			{
				Inst n = p.fns[at]->insts[v];
				ArgVec a;
				a.push_back(0);
				for (size_t k = 1; k < n.args.size(); k++)
					a.push_back(n.args[k] ? scratch.Val(at, n.args[k]) : 0);
				n.args = std::move(a);
				early.push_back(std::move(n));
			}
		ValueId m = scratch.Live(var::MEM);
		for (Inst& n : early)
		{
			n.args[0] = m;
			m = scratch.Add(std::move(n));
		}
		scratch.End(var::MEM, m);
		// ... and what they leave that no trip changes any more
		for (u32 v = 0; v < var::Count; v++)
			if (junk.test(v) && !(v >= var::S(0) && v <= var::S(3)) && deep.Var(D, v) == deep.Var(B - 1, v))
			{
				atOnce.set(v);
				scratch.End(v, scratch.Var(B - 1, v));
			}
		scratch.Finish(0);
		if (!scratch.ok)
			tail = "the primings' stores";
	}
	if (tail.empty())
	{
		// Integers without a load: a register the loop leaves right, some steps and a constant away from it.
		std::map<std::pair<u32, s32>, ValueId> stepped;
		const auto place = [&](const strip::Sum& want, s32& c) -> ValueId {
			s32 best = 0x7fffffff, steps = 0;
			u32 base = 0;
			for (u32 v = var::VI(1); v <= var::VI(15); v++)
			{
				if (junk.test(v))
					continue;
				strip::Sum away = want;
				away.Add(deep.SumOf(deep.Var(D, v)), -1);
				s32 m = 0;
				if (!away.part.empty())
				{
					if (!stepVar || step.part.size() != 1 || away.part.size() != 1 || away.part.begin()->first != step.part.begin()->first ||
						away.part.begin()->second % step.part.begin()->second)
						continue;
					m = away.part.begin()->second / step.part.begin()->second;
				}
				if (std::abs(m) > kDeep || std::abs(away.c) > 1023 || std::abs(m) * 4096 + std::abs(away.c) >= best)
					continue;
				best = std::abs(m) * 4096 + std::abs(away.c);
				base = v;
				steps = m;
				c = away.c;
			}
			if (best == 0x7fffffff)
				return 0;
			ValueId a = rest.Live(base);
			for (s32 k = 1; k <= std::abs(steps); k++)
			{
				const s32 at = steps > 0 ? k : -k;
				ValueId& to = stepped[{base, at}];
				if (!to)
				{
					Inst i;
					i.op = Op::IAlu;
					i.type = Type::Int;
					i.sub = static_cast<u16>(steps > 0 ? LOp::IADD : LOp::ISUB);
					i.args.push_back(a);
					i.args.push_back(rest.Live(stepVar));
					to = rest.Add(std::move(i));
				}
				a = to;
			}
			return a;
		};
		std::string lost;
		rest.address = [&](int at, const Inst& in, s32& imm) -> ValueId {
			strip::Sum s = deep.SumOf(deep.Val(at, in.args[1], 0));
			s.c += in.imm;
			const ValueId a = place(s, imm);
			if (!a)
				rest.ok = false, lost += " (address)";
			return a;
		};
		rest.loaded = [&](int at, const Inst& in) -> ValueId {
			strip::Sum s = deep.SumOf(deep.Val(at, in.args[1], 0));
			s.c += in.imm;
			for (Quad& x : quads)
				for (u32 back = 0; back < 4; back++)
				{
					strip::Sum d = x.last;
					d.Add(step, -static_cast<s32>(back));
					d.Add(s, -1);
					if (!d.part.empty() || d.c)
						continue;
					while (x.regs.size() <= back)
					{
						if (room.empty())
						{
							rest.ok = false, lost += " (no register to hand a vertex on)";
							return 0;
						}
						x.regs.push_back(room.back());
						room.pop_back();
					}
					Inst v;
					v.op = Op::Move;
					v.type = Type::Vec;
					v.sub = static_cast<u16>(LOp::MOVE);
					v.mask = 15;
					v.pc = in.pc;
					for (u32 l = 0; l < 4; l++)
						v.args.push_back(rest.Live(x.regs[back] * 4 + l));
					const ValueId whole = rest.Add(std::move(v));
					if (in.op == Op::LoadQ)
						return whole;
					Inst n; // ILW: the low half of a lane
					n.op = Op::Mtir;
					n.type = Type::Int;
					n.sub = static_cast<u16>(LOp::MTIR);
					n.pc = in.pc;
					n.word = 0x800003fcu | (static_cast<u32>(in.mask & 8 ? 0 : in.mask & 4 ? 1 : in.mask & 2 ? 2 : 3) << 21);
					n.args.push_back(whole);
					return rest.Add(std::move(n));
				}
			return 0;
		};
		rest.value = [&](int at, u32 v) -> ValueId {
			if (at < 0 || !((v >= var::VI(1) && v <= var::VI(15)) || v == var::VIBACKUP) || strip::Loads(dag, deep.Var(at, v), seen) || ((!junk.test(v) || atOnce.test(v)) && deep.Var(at, v) == deep.Var(D, v)))
				return 0;
			s32 c = 0;
			const ValueId a = place(deep.SumOf(deep.Var(at, v)), c);
			if (!a || !c)
				return a;
			Inst i;
			i.op = Op::IAlu;
			i.type = Type::Int;
			i.sub = static_cast<u16>(c > 0 ? LOp::IADDIU : LOp::ISUBIU);
			i.imm = std::abs(c);
			i.args.push_back(a);
			return rest.Add(std::move(i));
		};
		rest.stop = [&](int at, u32 v) {
			// as it is after the loop: what the segment leaves alone or the loop gives
			if ((!junk.test(v) || atOnce.test(v)) && deep.Var(at, v) == deep.Var(D, v))
				return true;
			if (v >= var::S(0) && v <= var::S(3))
				return true; // (an older status gives only its sticky half: see 6)
			if (at >= B)
				return false;
			rest.ok = false, lost += " " + var::Name(v);
			return true;
		};
		for (u32 v = 0; v < var::Count && rest.ok; v++)
			if (junk.test(v) && !atOnce.test(v))
			{
				if (v < var::S(0) || v > var::S(3))
				{
					rest.End(v, rest.Var(D, v));
					continue;
				}
				// the update that made this status, through the nodes that only hand it on
				int at = D;
				u32 x = v;
				while (at >= B)
				{
					const ValueId a = deep.leave[at]->args[x];
					const Inst& i = deep.fns[at]->insts[a];
					if (a && i.op != Op::LiveIn)
						break;
					if (a)
						x = i.var;
					at--;
				}
				if (at < B)
					rest.ok = false, lost += " " + var::Name(v);
				else
					rest.End(v, rest.Val(at, deep.leave[at]->args[x]));
			}
		rest.Finish(0);
		if (!rest.ok)
			tail = "leftovers from before the last vertices:" + lost;
		else
		{
			// the vertex block that hands them on
			vtx2 = plain;
			LiveSet spare = junk & ~atOnce;
			std::set<u32> held;
			int body = -1, entry = -1;
			for (size_t b = 0; b < vtx2.blocks.size(); b++)
				if (vtx2.blocks[b].node >= 0)
					body = static_cast<int>(b);
			for (const Inst& i : vtx2.insts)
				if (i.op == Op::LiveIn)
					entry = i.block;
			const auto give = [&](u32 v, ValueId x) {
				for (Inst& i : vtx2.insts)
					if (i.op == Op::Leave)
						i.args[v] = x;
				vtx2.leaveArgs.push_back(v);
			};
			ValueId memory = 0;
			for (size_t i = 1; i < vtx2.insts.size(); i++)
				if (vtx2.insts[i].op == Op::LiveIn && vtx2.insts[i].var == var::MEM)
					memory = static_cast<ValueId>(i);
			for (const Quad& x : quads)
				for (size_t k = 0; k < x.regs.size(); k++)
				{
					held.insert(x.regs[k]);
					for (u32 l = 0; l < 4; l++)
						spare.reset(x.regs[k] * 4 + l);
					if (!k)
					{
						Inst n;
						n.op = Op::LoadQ;
						n.type = Type::Vec;
						n.sub = static_cast<u16>(LOp::LQ);
						n.mask = 15;
						n.imm = x.imm;
						n.pc = nodes_[C]->pc;
						n.block = body;
						n.args.push_back(memory);
						n.args.push_back(x.addr);
						vtx2.insts.push_back(std::move(n));
						const ValueId id = static_cast<ValueId>(vtx2.insts.size() - 1);
						auto& list = vtx2.blocks[body].insts;
						list.insert(std::find_if(list.begin(), list.end(), [&](ValueId v) { return vtx2.insts[v].op == Op::StoreQ; }), id);
						for (u32 l = 0; l < 4; l++)
							give(x.regs[0] * 4 + l, id);
						continue;
					}
					for (u32 l = 0; l < 4; l++)
					{
						Inst n;
						n.op = Op::LiveIn;
						n.type = Type::Vec;
						n.var = x.regs[k - 1] * 4 + l;
						n.lane = static_cast<u8>(l);
						n.block = entry;
						vtx2.insts.push_back(std::move(n));
						const ValueId id = static_cast<ValueId>(vtx2.insts.size() - 1);
						vtx2.blocks[entry].insts.push_back(id);
						give(x.regs[k] * 4 + l, id);
					}
				}
			std::sort(vtx2.leaveArgs.begin(), vtx2.leaveArgs.end());
			std::vector<std::pair<u32, ValueId>> lifted2;
			strip::Lift(vtx2, spare, lifted2);
			// before the first trip they are the quads its priming read
			const auto before = [&](strip::Copier& s) {
				for (const Quad& x : quads)
					for (size_t k = 0; k + 1 < x.regs.size(); k++)
					{
						const s32 m = x.m - static_cast<s32>(k) - 1;
						ValueId at = s.Var(B - 1, x.base);
						s32 imm = x.imm;
						if (step.part.empty())
							imm += m * step.c;
						else
							for (s32 i = 0; i < std::abs(m); i++)
							{
								Inst n;
								n.op = Op::IAlu;
								n.type = Type::Int;
								n.sub = static_cast<u16>(m > 0 ? LOp::IADD : LOp::ISUB);
								n.args.push_back(at);
								n.args.push_back(s.Var(B - 1, stepVar));
								at = s.Add(std::move(n));
							}
						Inst n;
						n.op = Op::LoadQ;
						n.type = Type::Vec;
						n.sub = static_cast<u16>(LOp::LQ);
						n.mask = 15;
						n.imm = imm;
						n.pc = nodes_[C]->pc;
						n.args.push_back(s.Live(var::MEM));
						n.args.push_back(at);
						const ValueId id = s.Add(std::move(n));
						for (u32 l = 0; l < 4; l++)
							s.End(x.regs[k] * 4 + l, id);
						if (!step.part.empty() && !stepVar)
							s.ok = false;
					}
			};
			if (const char* w = setUp(vtx2, lifted2, held, before, set2))
				tail = std::string("the last strips' set-up: ") + w;
			for (const Inst& i : set2.insts)
				if (i.op == Op::LiveIn && i.var < var::Count && atOnce.test(i.var))
					tail = "a leftover of the primings the set-up still reads as it was";
			strip::Renumber(vtx2);
			if (tail.empty() && (!NodeLowering::Lowerable(set2, le_) || !NodeLowering::Lowerable(vtx2, le_)))
				tail = "the last strips' loop does not lower";
			strip::Renumber(scratch.f);
			strip::Renumber(rest.f);
			if (tail.empty() && (!NodeLowering::Lowerable(scratch.f, le_) || !NodeLowering::Lowerable(rest.f, le_)))
				tail = "the leftovers do not lower";
		}
	}

	// 8. The nodes: tests in a row, the set-up, the loop.
	const auto add = [&](ir::Function f, BlockEnd end, u32 kind, u32 cycles) {
		auto n = std::make_unique<Node>();
		n->pc = nodes_[C]->pc;
		n->key = nodes_[C]->key;
		n->made = true;
		n->fn = std::move(f);
		n->br.startPC = n->pc;
		n->br.endKind = end;
		n->br.branchKind = kind;
		n->br.cycles = cycles;
		n->rep = static_cast<int>(nodes_.size());
		nodes_.push_back(std::move(n));
		return static_cast<int>(nodes_.size()) - 1;
	};
	u32 cycles = 0;
	for (int k = 0; k < B; k++)
		cycles += nodes_[seg[k]]->br.cycles;
	const int first = static_cast<int>(nodes_.size());
	for (Test& t : tests)
	{
		if (!NodeLowering::Lowerable(t.f, le_))
			return no("a test that does not lower");
		(void)t;
	}
	if (!NodeLowering::Lowerable(setFn, le_) || !NodeLowering::Lowerable(vtx.f, le_))
		return no("the loop does not lower");
	for (Test& t : tests)
	{
		const int id = add(std::move(t.f), BlockEnd::CondBranch, t.kind, 0);
		nodes_[id]->taken = t.taken ? id + 1 : A;
		nodes_[id]->fall = t.taken ? A : id + 1;
		nodes_[id]->other = A;
	}
	nodes_[first]->instead = A;
	nodes_[A]->primes = true;
	nodes_[A]->checkpoint = true; // (where a value that is not clean leaves for microVU's code)
	const int s = add(std::move(setFn), BlockEnd::Branch, 0, cycles);
	nodes_[s]->taken = s + 1;
	const int v = add(std::move(vtx.f), BlockEnd::CondBranch, nodes_[C]->br.branchKind, nodes_[C]->br.cycles);
	nodes_[v]->taken = v;
	nodes_[v]->fall = X;
	int last = v;
	if (tail.empty())
	{
		const int s0 = add(std::move(scratch.f), BlockEnd::Branch, 0, 0);
		const int s1 = add(std::move(set2), BlockEnd::Branch, 0, cycles);
		const int v1 = add(std::move(vtx2), BlockEnd::CondBranch, nodes_[C]->br.branchKind, nodes_[C]->br.cycles);
		last = add(std::move(rest.f), BlockEnd::Branch, 0, 0);
		nodes_[s0]->taken = s1;
		nodes_[s1]->taken = v1;
		nodes_[v1]->taken = v1;
		nodes_[v1]->fall = last;
		nodes_[last]->taken = X;
		for (size_t k = own; k < tests.size(); k++)
		{
			Node& n = *nodes_[first + static_cast<int>(k)];
			(n.taken == A ? n.taken : n.fall) = s0;
			n.other = s0;
		}
	}
	if (const char* e = std::getenv("PCSX2_VU_GLUEDUMP"); e && *e == '2')
		for (int i = first; i <= last; i++)
		{
			std::fprintf(stderr, "[glue] made n%d taken %d fall %d\n", i, nodes_[i]->taken, nodes_[i]->fall);
			VecDumpNodeFn(nodes_[i]->fn, stderr);
		}
	// every way into A from outside the segment, by the routine's own register
	int ways = 0;
	for (int i = 0; i < first; i++)
	{
		Node& n = *nodes_[i];
		if (n.alias || segment.count(i))
			continue;
		bool same = n.br.endKind == BlockEnd::Jump && n.taken == 0x7fffffff;
		const Inst* l = nullptr;
		for (const Inst& x : n.fn.insts)
			if (x.op == Op::Leave)
				l = &x;
		if (std::getenv("PCSX2_VU_GLUEDUMP") && (n.taken == A || std::any_of(n.jumps.begin(), n.jumps.end(), [&](const auto& j) { return j.second == A; })))
		{
			std::fprintf(stderr, "[glue]   way in n%d pc %04x kind %d taken %x", i, n.pc, static_cast<int>(n.br.endKind), n.taken);
			for (const auto& ret : returns)
				std::fprintf(stderr, " | vi%02u should be %04x, is %s %04x", ret.first - var::VI(0), ret.second, l && l->args[ret.first] ? OpName(n.fn.insts[l->args[ret.first]].op) : "untouched",
					l ? linkTo(n.fn, l->args[ret.first]) : 0);
			for (const u32 x : routine)
				std::fprintf(stderr, " | by vi%02u", x - var::VI(0));
			std::fprintf(stderr, "\n");
		}
		if (!l || std::any_of(returns.begin(), returns.end(), [&](const auto& ret) { return linkTo(n.fn, l->args[ret.first]) != ret.second; }))
			continue;
		if (!routine.empty())
		{
			const ValueId j = l->args.size() > var::Count + 1 ? l->args[var::Count + 1] : 0;
			same = same && j && n.fn.insts[j].op == Op::LiveIn && n.fn.insts[j].var == *routine.begin() && routine.size() == 1;
			const ValueId kept = same ? l->args[n.fn.insts[j].var] : 0; // (read: itself)
			same = same && (!kept || (n.fn.insts[kept].op == Op::LiveIn && n.fn.insts[kept].var == n.fn.insts[j].var));
		}
		if (!same && !routine.empty())
			continue;
		if (n.taken == A)
			n.taken = first, ways++;
		if (n.br.endKind == BlockEnd::CondBranch && n.fall == A)
			n.fall = first, ways++;
		for (auto& j : n.jumps)
			if (j.second == A)
				j.second = first, ways++;
	}
	why = "glued: " + std::to_string(tests.size()) + " tests, " + std::to_string(nodes_[v]->fn.insts.size()) + " operations a vertex, " + std::to_string(ways) + " ways in, the last strips: " + (tail.empty() ? "glued" : tail);
	return ways != 0;
}

void RegionBuilder::GlueStrips()
{
	static const bool off = (vuOffBits() & 268435456) != 0, dump = std::getenv("PCSX2_VU_GLUEDUMP") != nullptr;
	if (off || acc_)
		return;
	const int NN = static_cast<int>(nodes_.size());
	const auto self = [&](int i) { return nodes_[i]->br.endKind == BlockEnd::CondBranch && nodes_[i]->taken == i; };
	for (int a = 0; a < NN; a++)
	{
		if (nodes_[a]->alias || self(a))
			continue;
		// from a call of a loop's code on to the loop, over at most the routine's returns and calls
		std::vector<int> path{a};
		std::vector<std::vector<int>> found;
		const auto walk = [&](const auto& me) -> void {
			const Node& n = *nodes_[path.back()];
			if (path.size() > 6 || n.br.endKind == BlockEnd::EBit)
				return;
			std::vector<int> t;
			for (const int x : {n.taken, n.br.endKind == BlockEnd::CondBranch ? n.fall : -1})
				if (x >= 0 && x != 0x7fffffff)
					t.push_back(x);
			for (const auto& j : n.jumps)
				if (j.second >= 0)
					t.push_back(j.second);
			for (const int x : t)
			{
				if (std::find(path.begin(), path.end(), x) != path.end())
					continue;
				path.push_back(x);
				if (self(x) && nodes_[x]->pc == nodes_[a]->pc)
					found.push_back(path);
				else
					me(me);
				path.pop_back();
			}
		};
		walk(walk);
		for (const std::vector<int>& seg : found)
		{
			if (seg.size() < 2)
				continue;
			std::string why;
			const bool ok = GlueLoop(seg, why);
			if (dump)
			{
				std::fprintf(stderr, "[glue] %s:", ok ? "yes" : "no");
				for (const int x : seg)
					std::fprintf(stderr, " n%d(%04x)", x, nodes_[x]->pc);
				std::fprintf(stderr, " - %s\n", why.c_str());
			}
		}
	}
}
