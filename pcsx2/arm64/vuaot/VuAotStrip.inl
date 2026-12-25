// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Included by VuAotRegion.cpp.
//
// Strip loops. A run of many short strips (a skinned character) goes, for every strip, through a preparation (the
// strip's bone matrix), one to three trips of the vertex loop that only fill its pipeline, the loop itself and some
// bookkeeping. What each vertex stores is a function of that vertex and of the strip's preparation; the pipeline is the
// PS2's. This finds such loops: it follows every store of the vertex loop back, through the trips and the nodes before
// it, and compares the expressions trip against trip. Equal for every trip, they hold no value that feeds itself.

namespace strip
{
	using namespace ir;

	// Expressions, each kept once: equal numbers, equal expressions.
	class Dag
	{
	public:
		struct Node
		{
			Op op = Op::None;
			u32 key = 0; // Input: the variable
			std::string tag;
			std::vector<int> args;
		};
		std::vector<Node> nodes{Node()};
		int Make(Op op, u32 key, std::string tag, std::vector<int> args)
		{
			std::string k = std::to_string(static_cast<int>(op)) + ":" + std::to_string(key) + ":" + tag;
			for (const int a : args)
				k += "," + std::to_string(a);
			const auto [it, fresh] = index_.try_emplace(std::move(k), static_cast<int>(nodes.size()));
			if (fresh)
				nodes.push_back({op, key, std::move(tag), std::move(args)});
			return it->second;
		}

	private:
		std::unordered_map<std::string, int> index_;
	};

	// An integer as a sum: expressions with their factors, and a constant.
	struct Sum
	{
		std::map<int, s32> part;
		s32 c = 0;
		void Add(const Sum& o, s32 f)
		{
			c += o.c * f;
			for (const auto& [k, v] : o.part)
				if (!(part[k] += v * f))
					part.erase(k);
		}
	};

	// The nodes of a path in a row, one's end feeding the next.
	class Path
	{
	public:
		Dag& d;
		std::vector<const Function*> fns;
		std::vector<const Inst*> leave;
		explicit Path(Dag& dag)
			: d(dag)
		{
		}
		void Push(const Function* f)
		{
			fns.push_back(f);
			const Inst* l = nullptr;
			for (const Inst& i : f->insts)
				if (i.op == Op::Leave)
					l = &i;
			leave.push_back(l);
			memo_.emplace_back(f->insts.size() * 4, -1);
		}
		// What variable `v` holds after node `at` (-1: before the path).
		int Var(int at, u32 v)
		{
			if (at < 0)
				return d.Make(Op::LiveIn, v, "", {});
			const ValueId a = leave[at]->args[v];
			return a ? Val(at, a, v < var::VI(1) ? v & 3 : 0) : Var(at - 1, v); // (none: the node leaves it alone)
		}
		// Lane `lane` of value `id` of the node at `at` (a scalar: lane 0). Lane by lane: the other lanes of a register are
		// other values, and may feed themselves where this one does not.
		int Val(int at, ValueId id, int lane)
		{
			if (!id)
				return 0;
			const Inst& i = fns[at]->insts[id];
			const bool vec = i.type == Type::Vec;
			const size_t slot = id * 4 + (vec ? lane : 0);
			if (memo_[at][slot] >= 0)
				return memo_[at][slot];
			const u32 fsf = (i.word >> 21) & 3, ftf = (i.word >> 23) & 3;
			std::vector<int> a;
			int own = vec ? lane : 0; // the lane as a part of the operation's name: only where it is not a lane-wise one
			int r = -1;
			switch (i.op)
			{
				case Op::LiveIn:
					r = Var(at - 1, i.var);
					break;
				case Op::Fmac:
				{
					const UpperInst u = DecodeUpper(i.word);
					a.push_back(Val(at, i.args[0 + lane], lane));
					a.push_back(u.form == FtForm::Reg ? Val(at, i.args[4 + lane], lane) : Val(at, i.args[4], u.form == FtForm::Bc ? i.lane : 0));
					if (i.args.size() > static_cast<size_t>(8 + lane))
						a.push_back(Val(at, i.args[8 + lane], lane));
					own = 0;
					break;
				}
				case Op::Move:
				case Op::Fmac2:
					a.push_back(Val(at, i.args[lane], lane));
					own = 0;
					break;
				case Op::Mr32:
					a.push_back(Val(at, i.args[(lane + 1) & 3], (lane + 1) & 3));
					own = 0;
					break;
				case Op::Mtir:
					a.push_back(Val(at, i.args[0], fsf));
					break;
				case Op::Div:
				case Op::DivFlags:
					a.push_back(Val(at, i.args[0], fsf));
					a.push_back(Val(at, i.args[1], ftf));
					break;
				case Op::LoadQ:
				case Op::LoadI:
				{
					Sum s = SumOf(Val(at, i.args[1], 0)); // (not the memory before it)
					s.c += i.imm;
					a.push_back(Address(s));
					break;
				}
				default:
					for (size_t k = 0; k < i.args.size(); k++)
						a.push_back(Val(at, i.args[k], static_cast<int>(k & 3)));
					break;
			}
			if (r < 0)
			{
				const bool load = i.op == Op::LoadQ || i.op == Op::LoadI;
				if (i.op == Op::Move || i.op == Op::Mr32) // (the same number)
					r = a[0];
				else
				{
					char tag[64];
					std::snprintf(tag, sizeof(tag), "%u.%u.%u.%d", static_cast<u32>(i.sub), i.op == Op::LoadI ? static_cast<u32>(i.mask) : 0u, static_cast<u32>(own),
						load ? 0 : static_cast<int>(i.imm));
					const Dag::Node& x = d.nodes[a.empty() ? 0 : a[0]];
					// MIN and MAX: held twice at the same bound is held once (a colour's w that every trip caps again).
					const bool bound = i.op == Op::Fmac && !(i.imm & 1) &&
						(DecodeUpper(i.word).kind == FmacKind::Max || DecodeUpper(i.word).kind == FmacKind::Mini);
					r = bound && x.op == i.op && x.tag == tag && x.args.size() > 1 && x.args[1] == a[1] ? a[0] : d.Make(i.op, 0, tag, std::move(a));
				}
			}
			return memo_[at][slot] = r;
		}
		Sum SumOf(int e)
		{
			const Dag::Node n = d.nodes[e];
			Sum s;
			if (!e)
				return s;
			if (n.op == Op::Const)
			{
				s.c = Imm(n);
				return s;
			}
			if (n.op == Op::IConst)
			{
				s.part[e] = 1;
				return s;
			}
			if (n.op == Op::IncVI && n.args.size() == 1)
			{
				s = SumOf(n.args[0]);
				s.c += Imm(n);
				return s;
			}
			if (n.op == Op::IAlu)
			{
				const LOp op = static_cast<LOp>(std::atoi(n.tag.c_str()));
				if (op == LOp::IADDI || op == LOp::IADDIU || op == LOp::ISUBIU)
				{
					s = SumOf(n.args[0]);
					s.c += op == LOp::ISUBIU ? -Imm(n) : Imm(n);
					return s;
				}
				if ((op == LOp::IADD || op == LOp::ISUB) && n.args.size() >= 2)
				{
					s = SumOf(n.args[0]);
					s.Add(SumOf(n.args[1]), op == LOp::IADD ? 1 : -1);
					return s;
				}
			}
			s.part[e] = 1;
			return s;
		}
		int Address(const Sum& s)
		{
			std::vector<int> a;
			std::string t = std::to_string(s.c);
			for (const auto& [k, f] : s.part)
			{
				a.push_back(k);
				t += "*" + std::to_string(f);
			}
			return d.Make(Op::Link, 1, t, std::move(a)); // (Link with key 1: a sum)
		}
		// Known return address. A jump through a register is no riddle when the program put the address there itself on the
		// way: BAL and JALR leave a link, and a routine may add to it (coroutines that return into each other's middle do).
		// Whatever moves the value about in between, its expression is still one link and a constant. The micro-memory
		// address it comes to, for code compiled at `rootPC`; ~0: not known. Of use wherever a return point is shared by
		// several callers: the callers seen from it are many, the one that is running is one.
		u32 Target(int e, u32 rootPC)
		{
			const Sum s = SumOf(e);
			if (s.part.size() != 1 || s.part.begin()->second != 1)
				return ~0u;
			const Dag::Node n = d.nodes[s.part.begin()->first];
			if (n.op != Op::Link || n.key)
				return ~0u;
			return static_cast<u32>((((rootPC / 8 + Imm(n)) & 0x7ff) + 2 + s.c) * 8) & 0x3ff8;
		}
		static s32 Imm(const Dag::Node& n)
		{
			const char* p = n.tag.c_str();
			for (int k = 0; k < 3; k++)
				p = std::strchr(p, '.') + 1;
			return std::atoi(p);
		}

	private:
		std::vector<std::vector<int>> memo_;
	};

	// An expression with the loads that move along with the store written as distances from it. Leaves are collected.
	struct Leaves
	{
		std::set<u32> vars; // variables from before the path
		std::set<std::string> vertex, fixed; // loads at a distance from the store; other loads
		int flags = 0, ops = 0;
		std::set<std::pair<std::string, std::vector<int>>> places; // the vertex loads' addresses, as of trip 0
		const std::set<std::pair<std::string, std::vector<int>>>* known = nullptr; // ... and those of the other trips
	};
	// `step`: how far the store moves from trip to trip.
	inline int Relative(Path& p, int e, const Sum& at, const Sum& step, int turn, std::map<int, int>& done, Leaves& l)
	{
		if (!e)
			return 0;
		if (const auto it = done.find(e); it != done.end())
			return it->second;
		const Dag::Node n = p.d.nodes[e];
		int r = e;
		if (n.op == Op::LiveIn)
			l.vars.insert(n.key);
		else if ((n.op == Op::LoadQ || n.op == Op::LoadI) && !n.args.empty())
		{
			const Dag::Node a = p.d.nodes[n.args[0]];
			Sum s;
			s.c = std::atoi(a.tag.c_str());
			const char* f = a.tag.c_str();
			for (const int k : a.args)
			{
				f = std::strchr(f, '*') + 1;
				s.part[k] = std::atoi(f);
			}
			// It moves with the trips when its address holds the step (or, a constant step, when it keeps its distance from
			// the store); then it is written as it would be in trip 0.
			Sum away = s;
			away.Add(at, -1);
			bool moves = away.part.empty();
			for (const auto& [k, x] : step.part)
				moves = moves || s.part.count(k);
			Sum zero = s;
			zero.Add(step, -turn);
			std::string where = std::to_string(zero.c);
			std::vector<int> roots;
			for (const auto& [k, x] : zero.part)
			{
				where += "*" + std::to_string(x);
				roots.push_back(k);
			}
			// (a load the priming made before the first step: known by the later trips' doing the same)
			moves = moves || (l.known && l.known->count({where, roots}));
			if (moves)
			{
				l.places.insert({where, roots});
				l.vertex.insert(where);
				r = p.d.Make(n.op, 2, n.tag + "@" + where, std::move(roots));
			}
			else
			{
				for (const int k : a.args)
					Relative(p, k, at, step, turn, done, l);
				l.fixed.insert(std::to_string(s.c));
			}
		}
		else
		{
			l.ops++;
			l.flags += n.op == Op::FlagRead || n.op == Op::MacFlags || n.op == Op::StatusUpd;
			std::vector<int> a;
			for (const int k : n.args)
				a.push_back(Relative(p, k, at, step, turn, done, l));
			r = p.d.Make(n.op, n.key, n.tag, std::move(a));
		}
		done[e] = r;
		return r;
	}
	// Where two expressions first part.
	inline std::string Part(const Dag& d, int a, int b, int depth = 0)
	{
		const Dag::Node &x = d.nodes[a], &y = d.nodes[b];
		const auto show = [&](const Dag::Node& n) {
			return std::string(OpName(n.op)) + "[" + (n.op == Op::LiveIn ? var::Name(n.key) : n.tag) + "]";
		};
		if (x.op != y.op || x.key != y.key || x.tag != y.tag || x.args.size() != y.args.size() || depth > 60)
			return show(x) + " / " + show(y);
		for (size_t k = 0; k < x.args.size(); k++)
			if (x.args[k] != y.args[k])
				return std::string(OpName(x.op)) + " > " + Part(d, x.args[k], y.args[k], depth + 1);
		return "same";
	}
	// Copies operations of a path into one new block. Values from before the path's node `from` come in as variables.
	class Copier
	{
	public:
		Path& p;
		Function f;
		bool ok = true;
		// What variable `v` is before node `at`, when it is not to be followed further back (0: follow it).
		std::function<bool(int at, u32 v)> stop;
		// The address of a load at `at` as this block can form it (0: as the copy has it).
		std::function<ValueId(int at, const Inst& in, s32& imm)> address;
		// What variable `v` is before node `at`, made another way (0: as the path has it).
		std::function<ValueId(int at, u32 v)> value;
		// A load at `at` that is not made again (0: it is).
		std::function<ValueId(int at, const Inst& in)> loaded;

		Copier(Path& path, const Function& shape)
			: p(path)
			, f(shape)
		{
			// (the blocks as BuildNodeLocal lays them out, emptied)
			for (size_t b = 0; b < f.blocks.size(); b++)
			{
				if (f.blocks[b].node >= 0)
					block_ = static_cast<int>(b);
				f.blocks[b].insts.clear();
				f.blocks[b].phis.clear();
			}
			for (const Inst& i : shape.insts)
				if (i.op == Op::LiveIn && i.block >= 0)
					entry_ = i.block;
			f.insts.assign(1, Inst());
			f.leaveArgs.clear();
			f.end = {};
			f.statusHeadOut = f.statusHead;
			ends_.assign(var::Count + 2, 0);
		}
		ValueId Add(Inst in)
		{
			const bool live = in.op == Op::LiveIn;
			in.block = live && entry_ >= 0 ? entry_ : block_;
			f.insts.push_back(std::move(in));
			const ValueId id = static_cast<ValueId>(f.insts.size() - 1);
			f.blocks[f.insts[id].block].insts.push_back(id);
			return id;
		}
		ValueId Live(u32 v)
		{
			if (const auto it = live_.find(v); it != live_.end())
				return it->second;
			Inst in;
			in.op = Op::LiveIn;
			in.type = v < 132 ? Type::Vec : v == var::MEM ? Type::Mem : (v >= var::QL0 && v <= var::R) ? Type::Float : Type::Int;
			in.var = v;
			in.lane = v < 132 ? static_cast<u8>(v & 3) : 0;
			return live_[v] = Add(in);
		}
		ValueId Var(int at, u32 v)
		{
			if (const ValueId x = value ? value(at, v) : 0)
				return x;
			if (at < 0 || (stop && stop(at, v)))
				return Live(v);
			const ValueId a = p.leave[at]->args[v];
			return a ? Val(at, a) : Var(at - 1, v);
		}
		ValueId Val(int at, ValueId id)
		{
			if (!id || !ok)
				return 0;
			if (const auto it = done_.find({at, id}); it != done_.end())
				return it->second;
			const Inst& i = p.fns[at]->insts[id];
			ValueId r;
			if (i.op == Op::LiveIn)
				r = i.var == var::MEM ? Live(var::MEM) : Var(at - 1, i.var);
			else
			{
				Inst n = i;
				n.dead = false;
				const bool load = i.op == Op::LoadQ || i.op == Op::LoadI;
				if (const ValueId x = load && loaded ? loaded(at, i) : 0)
					return done_[{at, id}] = x;
				if (i.op == Op::StoreQ || i.op == Op::StoreI || i.op == Op::Kick || i.op == Op::Phi || i.op == Op::Leave)
				{
					ok = false;
					return 0;
				}
				ArgVec a;
				for (size_t k = 0; k < i.args.size(); k++)
				{
					if (load && k == 0)
						a.push_back(Live(var::MEM));
					else if (const ValueId x = load && k == 1 && address ? address(at, i, n.imm) : 0)
						a.push_back(x);
					else
						a.push_back(Val(at, i.args[k]));
				}
				n.args = std::move(a);
				r = ok ? Add(std::move(n)) : 0;
			}
			return done_[{at, id}] = r;
		}
		void End(u32 v, ValueId x) { ends_[v] = x; }
		// The block's end: what it leaves, then its condition.
		void Finish(ValueId cond)
		{
			ends_[var::Count] = cond;
			for (u32 v = 0; v < ends_.size(); v++)
				if (ends_[v])
					f.leaveArgs.push_back(v);
			Inst l;
			l.op = Op::Leave;
			l.type = Type::None;
			for (const ValueId x : ends_)
				l.args.push_back(x);
			Add(std::move(l));
			f.blocks[block_].term = Term::Exit;
		}

	private:
		int block_ = 0, entry_ = -1;
		std::map<u32, ValueId> live_;
		std::map<std::pair<int, ValueId>, ValueId> done_;
		std::vector<ValueId> ends_;
	};

	// Whether an expression reads memory.
	inline bool Loads(const Dag& d, int e, std::map<int, bool>& seen)
	{
		if (!e)
			return false;
		if (const auto it = seen.find(e); it != seen.end())
			return it->second;
		bool r = d.nodes[e].op == Op::LoadQ || d.nodes[e].op == Op::LoadI;
		for (const int a : d.nodes[e].args)
			r = r || Loads(d, a, seen);
		return seen[e] = r;
	}

	// Which lanes of a block's values rest on the variables of `in` (a scalar: any bit).
	inline std::vector<u8> Rests(const Function& f, const LiveSet& in)
	{
		std::vector<u8> t(f.insts.size(), 0);
		const auto lane = [&](ValueId a, int l) -> bool { return a && (f.insts[a].type == Type::Vec ? (t[a] >> l) & 1 : t[a] != 0); };
		for (size_t v = 1; v < f.insts.size(); v++)
		{
			const Inst& i = f.insts[v];
			u8 r = 0;
			switch (i.op)
			{
				case Op::LiveIn:
					r = i.var < var::Count && in.test(i.var) ? 15 : 0;
					break;
				case Op::Fmac:
				{
					if (i.imm & 1)
						break;
					const UpperInst u = DecodeUpper(i.word);
					for (int l = 0; l < 4; l++)
						if (((i.mask >> (3 - l)) & 1) && (lane(i.args[l], l) || (u.form == FtForm::Reg ? lane(i.args[4 + l], l) : lane(i.args[4], i.lane)) ||
															 (i.args.size() > 11 && lane(i.args[8 + l], l))))
							r |= 1 << l;
					break;
				}
				case Op::Move:
				case Op::Fmac2:
					for (int l = 0; l < 4; l++)
						r |= lane(i.args[l], l) ? 1 << l : 0;
					break;
				case Op::Mr32:
					for (int l = 0; l < 4; l++)
						r |= lane(i.args[(l + 1) & 3], (l + 1) & 3) ? 1 << l : 0;
					break;
				case Op::LoadQ:
				case Op::LoadI:
					r = lane(i.args[1], 0) ? 15 : 0; // (what memory holds is looked at where it is stored)
					break;
				default:
					for (size_t k = 0; k < i.args.size(); k++)
						if (!(k == 0 && i.args[k] && f.insts[i.args[k]].type == Type::Mem))
							r |= i.args[k] && t[i.args[k]] ? 15 : 0;
					break;
			}
			t[v] = r;
		}
		return t;
	}
} // namespace strip

#include "VuAotGlue.inl"

void RegionBuilder::ReportStrips()
{
	using namespace ir;
	const auto links = [&](int i) {
		std::vector<int> t;
		const Node& n = *nodes_[i];
		if (n.br.endKind == BlockEnd::EBit)
			return t;
		if (n.taken >= 0 && n.taken != 0x7fffffff)
			t.push_back(n.taken);
		if (n.br.endKind == BlockEnd::CondBranch && n.fall >= 0 && n.fall != 0x7fffffff)
			t.push_back(n.fall);
		for (const auto& j : n.jumps)
			if (j.second >= 0)
				t.push_back(j.second);
		return t;
	};
	const auto self = [&](int i) { return nodes_[i]->taken == i && nodes_[i]->br.endKind == BlockEnd::CondBranch; };
	const auto stores = [&](int i) {
		for (const Inst& in : nodes_[i]->fn.insts)
			if (in.op == Op::StoreQ)
				return true;
		return false;
	};
	int found = 0;
	for (size_t h = 0; h < nodes_.size() && found < 12; h++)
	{
		if (nodes_[h]->alias || !nodes_[h]->checkpoint || self(static_cast<int>(h)))
			continue;
		// ways round from this head back to it, over a storing loop of one node
		std::vector<std::vector<int>> ways;
		std::vector<int> path{static_cast<int>(h)};
		int steps = 0;
		const auto walk = [&](const auto& me) -> void {
			if (++steps > 20000 || ways.size() >= 16 || path.size() > 40)
				return;
			for (const int t : links(path.back()))
			{
				if (t == static_cast<int>(h))
				{
					if (std::any_of(path.begin(), path.end(), [&](int x) { return self(x) && stores(x); }))
						ways.push_back(path);
					continue;
				}
				if (std::find(path.begin(), path.end(), t) != path.end())
					continue;
				path.push_back(t);
				me(me);
				path.pop_back();
			}
		};
		walk(walk);
		for (const std::vector<int>& w : ways)
		{
			found++;
			strip::Dag dag;
			strip::Path p(dag);
			std::vector<int> trip; // where the loop's trips are in the path
			int loop = -1;
			bool whole = true;
			for (const int x : w)
			{
				const int times = self(x) && stores(x) ? 5 : 1;
				for (int k = 0; k < times; k++)
				{
					if (times > 1)
						trip.push_back(static_cast<int>(p.fns.size())), loop = x;
					p.Push(&nodes_[x]->fn);
					whole = whole && p.leave.back();
				}
			}
			std::fprintf(stderr, "[strip] head %04x loop %04x path", nodes_[h]->pc, nodes_[loop]->pc);
			for (const int x : w)
				std::fprintf(stderr, " %04x", nodes_[x]->pc);
			if (!whole)
			{
				std::fprintf(stderr, " : a node without an end\n");
				continue;
			}
			// the loop's stores: the same expression in the last trips, whatever came before
			const Function& f = nodes_[loop]->fn;
			int n = 0, closed = 0;
			strip::Leaves l;
			for (size_t v = 1; v < f.insts.size(); v++)
			{
				const Inst& in = f.insts[v];
				if (in.op != Op::StoreQ)
					continue;
				n++;
				int form[3][4];
				for (int k = 0; k < 3; k++)
				{
					const int at = trip[trip.size() - 1 - k];
					strip::Sum s = p.SumOf(p.Val(at, in.args[1], 0));
					s.c += in.imm;
					strip::Sum step = s, before = p.SumOf(p.Val(at - 1, in.args[1], 0));
					before.c += in.imm;
					step.Add(before, -1);
					std::map<int, int> done;
					strip::Leaves own;
					for (int c = 0; c < 4; c++)
						form[k][c] = (in.mask >> (3 - c)) & 1 ? strip::Relative(p, p.Val(at, in.args[2 + c], c), s, step, 4 - k, done, k ? own : l) : 0;
				}
				for (int c = 0; c < 4 && found <= 2; c++)
					if (form[0][c] != form[1][c])
					{
						std::fprintf(stderr, " <store %zu.%d: %s>", v, c, strip::Part(dag, form[0][c], form[1][c]).c_str());
						break;
					}
				closed += std::equal(form[0], form[0] + 4, form[1]) && std::equal(form[1], form[1] + 4, form[2]);
			}
			// what the next strip starts with, of the variables the stores rest on
			std::string changed, kept;
			for (const u32 v : l.vars)
				(p.Var(static_cast<int>(p.fns.size()) - 1, v) == dag.Make(Op::LiveIn, v, "", {}) ? kept : changed) += " " + var::Name(v);
			std::fprintf(stderr, " : %d of %d stores closed, %d operations, %d flag reads, vertex quads", closed, n, l.ops, l.flags);
			for (const std::string& s : l.vertex)
				std::fprintf(stderr, " %s", s.c_str());
			std::fprintf(stderr, " | other loads %zu | from the strip before, the same:%s | changed:%s\n", l.fixed.size(), kept.c_str(), changed.c_str());
		}
	}
}
