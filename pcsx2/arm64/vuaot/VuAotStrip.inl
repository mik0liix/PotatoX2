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
			if (n.op == Op::IConst)
			{
				s.c = 0;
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
			if (moves)
			{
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
} // namespace strip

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
