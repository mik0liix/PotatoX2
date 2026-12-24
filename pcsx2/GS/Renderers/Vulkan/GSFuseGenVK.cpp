// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Fused-shader generator (bench). Every step of a GSDevice::FuseProgram is an ordinary TFX draw: its fragment
// source is built exactly as for that draw (BuildTFXFragmentSource), run through the GLSL preprocessor so no macro
// is left, and its functions are pasted into one shader under a per-step suffix. What the step read from memory
// comes from registers instead:
//   - any read of Texture         -> g_src (the register the step's texture is, by the caller's proof, this pixel of)
//   - any read of RtSampler       -> g_rt  (the register of the step's own target)
//   - o_col0                      -> o_sK, then colour mask and the UNORM8 store are applied to the register
//   - cb1 fields                  -> per-step constants with the step's exact bits
//   - vsIn                        -> per-step struct: the flat colour; coordinates are zero (no read uses them)
//   - gl_FragCoord                -> g_fc, the pixel in the step's own target
// The fused main reads X (the draw's target, through the base selector's RT read) and S (Texture, at the instance's
// offset) once, runs the steps in order and writes X once. Anything the generator does not understand fails the
// whole program (the caller then draws the steps as they came).

#include "GS/Renderers/Vulkan/GSDeviceVK.h"
#include "GS/Renderers/Vulkan/VKShaderCache.h"
#include "GS/Renderers/Vulkan/GSFuseProof.h"

#include "common/Console.h"

#include "fmt/format.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>
#include <algorithm>
#include <cstdlib>
#include <thread>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

namespace
{
	struct Item
	{
		bool func = false;
		std::string name; // functions only
		std::string text;
	};

	bool IsId(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

	// Top-level items of preprocessed GLSL: function definitions and everything else (declarations, blocks).
	// Preprocessor lines (#version, #extension, #line) are returned separately.
	bool SplitItems(const std::string& s, std::vector<Item>& items, std::string& directives)
	{
		size_t i = 0;
		const size_t n = s.size();
		std::string cur;
		while (i < n)
		{
			// Directives on their own line.
			if ((i == 0 || s[i - 1] == '\n') && s[i] == '#')
			{
				const size_t e = s.find('\n', i);
				const std::string line = s.substr(i, e == std::string::npos ? std::string::npos : e - i);
				if (line.rfind("#line", 0) != 0)
					directives += line + "\n";
				i = (e == std::string::npos) ? n : e + 1;
				continue;
			}
			const char c = s[i];
			if (c == ';')
			{
				cur += c;
				items.push_back({false, {}, cur});
				cur.clear();
				i++;
				continue;
			}
			if (c == '{')
			{
				// Function body if the header ends with ')'.
				size_t k = cur.find_last_not_of(" \t\r\n");
				const bool func = k != std::string::npos && cur[k] == ')';
				int depth = 0;
				size_t j = i;
				for (; j < n; j++)
				{
					if (s[j] == '{')
						depth++;
					else if (s[j] == '}' && --depth == 0)
						break;
				}
				if (j >= n)
					return false;
				cur += s.substr(i, j + 1 - i);
				i = j + 1;
				if (func)
				{
					const size_t p = cur.find('(');
					size_t e = cur.find_last_not_of(" \t\r\n", p - 1);
					size_t b = e;
					while (b > 0 && IsId(cur[b - 1]))
						b--;
					Item it{true, cur.substr(b, e + 1 - b), cur};
					items.push_back(std::move(it));
					cur.clear();
				}
				continue; // a block declaration goes on to its ';'
			}
			cur += c;
			i++;
		}
		size_t k = cur.find_first_not_of(" \t\r\n");
		return k == std::string::npos;
	}

	// Replaces every call NAME(<first>, ...) / NAME(<first>) whose first argument is the identifier [arg] by [with].
	std::string ReplaceCallsOn(const std::string& s, const char* arg, const char* with)
	{
		std::string out;
		size_t i = 0;
		const size_t alen = std::strlen(arg);
		while (i < s.size())
		{
			const size_t p = s.find(arg, i);
			if (p == std::string::npos)
			{
				out += s.substr(i);
				break;
			}
			const bool whole = (p == 0 || !IsId(s[p - 1])) && (p + alen >= s.size() || !IsId(s[p + alen]));
			// The token must be the first argument: '(' right before it (spaces allowed), a function name before that.
			size_t q = p;
			while (q > 0 && std::isspace(static_cast<unsigned char>(s[q - 1])))
				q--;
			if (!whole || q == 0 || s[q - 1] != '(')
			{
				out += s.substr(i, p + alen - i);
				i = p + alen;
				continue;
			}
			size_t open = q - 1;
			size_t nb = open;
			while (nb > 0 && std::isspace(static_cast<unsigned char>(s[nb - 1])))
				nb--;
			size_t nstart = nb;
			while (nstart > 0 && IsId(s[nstart - 1]))
				nstart--;
			if (nstart == nb || nstart < i)
			{
				out += s.substr(i, p + alen - i);
				i = p + alen;
				continue;
			}
			int depth = 0;
			size_t j = open;
			for (; j < s.size(); j++)
			{
				if (s[j] == '(')
					depth++;
				else if (s[j] == ')' && --depth == 0)
					break;
			}
			out += s.substr(i, nstart - i);
			out += with;
			i = j + 1;
		}
		return out;
	}

	struct Field
	{
		std::string type, name;
		u32 offset;
		std::string prec; // "mediump " when the block declares it so: the step's copy is read at the same precision
	};

	// std140 layout of the cb1 block.
	bool ParseCB1(const std::string& decl, std::vector<Field>& fields)
	{
		const size_t b = decl.find('{'), e = decl.rfind('}');
		if (b == std::string::npos || e == std::string::npos)
			return false;
		const std::string body = decl.substr(b + 1, e - b - 1);
		u32 off = 0;
		size_t i = 0;
		while (true)
		{
			const size_t semi = body.find(';', i);
			if (semi == std::string::npos)
				break;
			std::string f = body.substr(i, semi - i);
			i = semi + 1;
			const size_t a = f.find_first_not_of(" \t\r\n");
			if (a == std::string::npos)
				continue;
			f = f.substr(a);
			std::string prec;
			for (const char* q : {"mediump ", "highp ", "lowp "})
				if (f.rfind(q, 0) == 0)
				{
					prec = q;
					f = f.substr(f.find_first_not_of(" \t", std::strlen(q)));
					break;
				}
			const size_t sp = f.find_first_of(" \t");
			std::string type = f.substr(0, sp), name = f.substr(f.find_first_not_of(" \t", sp));
			while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())))
				name.pop_back();
			if (name.find('[') != std::string::npos)
				return false;
			u32 size, align;
			if (type == "float" || type == "int" || type == "uint")
				size = align = 4;
			else if (type == "vec2" || type == "ivec2" || type == "uvec2")
				size = align = 8;
			else if (type == "vec3" || type == "ivec3" || type == "uvec3")
				size = 12, align = 16;
			else if (type == "vec4" || type == "ivec4" || type == "uvec4")
				size = align = 16;
			else if (type == "mat4")
				size = 64, align = 16;
			else
				return false;
			off = (off + align - 1) & ~(align - 1);
			fields.push_back({type, name, off, prec});
			off += size;
		}
		return !fields.empty();
	}

	std::string ConstOf(const Field& f, const u8* cb, size_t cb_size)
	{
		auto word = [&](u32 k) {
			u32 w = 0;
			if (f.offset + k * 4 + 4 <= cb_size)
				std::memcpy(&w, cb + f.offset + k * 4, 4);
			return w;
		};
		const char base = f.type[0];
		const int comps = (f.type == "mat4") ? 16 : (std::isdigit(static_cast<unsigned char>(f.type.back())) ? f.type.back() - '0' : 1);
		auto one = [&](u32 k) {
			const bool ints = base == 'i' || f.type == "int";
			const bool uints = base == 'u' || f.type == "uint";
			if (uints)
				return fmt::format("{}u", word(k));
			if (ints)
				return fmt::format("int({}u)", word(k));
			return fmt::format("uintBitsToFloat({}u)", word(k));
		};
		std::string v = f.type + "(";
		for (int k = 0; k < comps; k++)
			v += (k ? ", " : "") + one(k);
		return v + ")";
	}
} // namespace

std::string GSDeviceVK::GeneratePairSource(const GSHWDrawConfig::PSSelector& sel)
{
	// The ordinary source declares ps_color_pair() and calls it (tfx.glsl PS_PAIR). Its body is ps_color() again, with
	// every function it may call, under a suffix, where the names of the first texture's read stand for the second's.
	const std::string src = g_vulkan_shader_cache->PreprocessFragment(BuildTFXFragmentSource(sel));
	std::vector<Item> items;
	std::string directives;
	if (src.empty() || !SplitItems(src, items, directives))
	{
		Console.Error("Pair shader: cannot split the source");
		return {};
	}
	static const std::pair<const char*, const char*> renames[] = {
		{"Texture", "Palette"},
		{"WH", "DitherMatrix[0]"},
		{"HalfTexel", "DitherMatrix[1]"},
		{"GsCoord0", "DitherMatrix[2]"},
		{"GsCoord1", "DitherMatrix[3]"},
		{"STScale", "DitherMatrix[3].zw"},
		{"NativeTexelGrid", "vec4(0.0f, 0.0f, 0.0f, DitherMatrix[3].x * 0.0625f)"}, // w only: GsCoord1.x / 16, exact
	};
	std::set<std::string> funcs;
	for (const Item& it : items)
		if (it.func && it.name != "main")
			funcs.insert(it.name);

	std::string out = directives, copies, tail;
	for (const Item& it : items)
	{
		(it.func && it.name == "main" ? tail : out) += it.text + "\n";
		if (!it.func || it.name == "main")
			continue;
		const std::string& t = it.text;
		for (size_t i = 0; i < t.size();)
		{
			if (std::isdigit(static_cast<unsigned char>(t[i])))
			{
				while (i < t.size() && (IsId(t[i]) || t[i] == '.'))
					copies += t[i++];
				continue;
			}
			if (!IsId(t[i]))
			{
				copies += t[i++];
				continue;
			}
			size_t j = i;
			while (j < t.size() && IsId(t[j]))
				j++;
			const std::string id = t.substr(i, j - i);
			size_t pb = i;
			while (pb > 0 && std::isspace(static_cast<unsigned char>(t[pb - 1])))
				pb--;
			const bool member = pb > 0 && t[pb - 1] == '.';
			i = j;
			if (member)
				copies += id;
			else if (id == "ps_color")
				copies += "ps_color_pair";
			else if (funcs.count(id))
				copies += id + "_p2";
			else if (id == "vsIn")
			{
				// vsIn.t.xy is the first coordinate; the second is in vsIn.ti.xy, over the same Q.
				std::string next;
				size_t k = j;
				while (k < t.size() && next.size() < 5)
				{
					if (!std::isspace(static_cast<unsigned char>(t[k])))
						next += t[k];
					k++;
				}
				if (next == ".t.xy" && (k >= t.size() || !IsId(t[k])))
				{
					copies += "vsIn.ti.xy";
					i = k;
				}
				else
					copies += id;
			}
			else
			{
				const char* with = nullptr;
				for (const auto& [from, to] : renames)
					if (id == from)
						with = to;
				copies += with ? std::string(with) : id;
			}
		}
		copies += "\n";
	}
	return out + copies + tail;
}

std::string GSDeviceVK::GenerateFusedSource(const FuseProgram& prog, const FuseGenOpt& opt)
{
	auto pre = [&](const GSHWDrawConfig::PSSelector& sel) {
		return g_vulkan_shader_cache->PreprocessFragment(BuildTFXFragmentSource(sel));
	};
	const bool probe = opt.probe_step >= 0;
	auto fail = [probe](const char* why) {
		if (!probe)
			Console.Error("Fused shader: %s", why);
		return std::string();
	};

	// Declarations from the base selector.
	std::vector<Item> base_items;
	std::string directives;
	if (!SplitItems(pre(prog.base), base_items, directives))
		return fail("cannot split the base source");
	std::string decls, rt_read;
	std::vector<Field> fields;
	for (const Item& it : base_items)
	{
		if (it.func)
			continue;
		if (it.text.find("uniform cb1") != std::string::npos)
		{
			if (!ParseCB1(it.text, fields))
				return fail("cannot read cb1");
		}
		if (it.text.find("subpassInput RtSampler") != std::string::npos)
			rt_read = "subpassLoad(RtSampler)";
		else if (it.text.find("RtSampler") != std::string::npos && rt_read.empty())
			rt_read = "texelFetch(RtSampler, ivec2(gl_FragCoord.xy), 0)";
		// A probe has its own interface: no input, output, uniform block or attachment of the draw's. Textures stay
		// declared, since functions the step never calls name them; a probe that still reads one is refused
		// (GSFuseAnalyzeProbe reads it as unknown, RunFuseProof refuses any set but its own).
		if (probe)
		{
			const std::string& t = it.text;
			const bool tex = t.find("uniform sampler") != std::string::npos || t.find("uniform texture") != std::string::npos ||
							 t.find("uniform usampler") != std::string::npos || t.find("uniform isampler") != std::string::npos;
			if (!tex && (t.find("uniform") != std::string::npos || t.find("layout") != std::string::npos ||
							t.rfind("in ", 0) == 0 || t.rfind("out ", 0) == 0 ||
							t.find(" in ") != std::string::npos || t.find(" out ") != std::string::npos))
				continue;
			if (t.find("subpassInput") != std::string::npos)
				continue;
		}
		decls += it.text + "\n";
	}
	if (rt_read.empty())
		return fail("base has no RT read");
	if (!probe && decls.find("out vec4 o_col0") == std::string::npos && decls.find("out mediump vec4 o_col0") == std::string::npos)
		return fail("base has no o_col0");

	std::string out = directives;
	out += decls;
	out += "vec4 g_src; vec4 g_rt; vec4 g_fc; bool g_discard;\n";
	out += "vec4 fuse_store(vec4 v) { return round(clamp(v, 0.0f, 1.0f) * 255.0f) / 255.0f; }\n";

	std::vector<std::vector<std::pair<std::string, std::string>>> vso_fields;
	std::set<std::string> cb_names;
	for (const Field& f : fields)
		cb_names.insert(f.name);

	for (size_t k = 0; k < prog.steps.size(); k++)
	{
		const FuseStep& st = prog.steps[k];
		std::vector<Item> items;
		std::string dir;
		if (!SplitItems(pre(st.ps), items, dir))
			return fail("cannot split a step");
		const std::string sfx = fmt::format("_s{}", k);
		const bool emit = !probe || static_cast<int>(k) == opt.probe_step;
		std::string sec;

		// The step's vsIn fields.
		std::string vso;
		std::set<std::string> funcs;
		for (const Item& it : items)
		{
			if (it.func)
				funcs.insert(it.name);
			else if (it.text.find("VSOutput") != std::string::npos)
			{
				const size_t b = it.text.find('{'), e = it.text.rfind('}');
				std::string body = it.text.substr(b + 1, e - b - 1);
				for (const char* q : {"flat ", "noperspective ", "centroid ", "smooth "})
					for (size_t p; (p = body.find(q)) != std::string::npos;)
						body.erase(p, std::strlen(q));
				vso = body;
			}
		}
		if (vso.empty())
			return fail("step has no VSOutput");
		{
			auto& vf = vso_fields.emplace_back();
			size_t i = 0;
			for (size_t semi; (semi = vso.find(';', i)) != std::string::npos; i = semi + 1)
			{
				std::vector<std::string> w;
				std::string cur;
				for (char c : vso.substr(i, semi - i) + " ")
				{
					if (IsId(c))
						cur += c;
					else if (!cur.empty())
					{
						w.push_back(cur);
						cur.clear();
					}
				}
				if (w.size() >= 2)
					vf.emplace_back(w[w.size() - 2], w.back());
			}
		}
		sec += "struct VSO" + sfx + " {" + vso + "};\nVSO" + sfx + " vsIn" + sfx + ";\nvec4 o" + sfx + ";\n";
		for (const Field& f : fields)
			sec += f.prec + f.type + " " + f.name + sfx + " = " +
				   ConstOf(f, reinterpret_cast<const u8*>(&st.cb), sizeof(st.cb)) + ";\n";

		for (const Item& it : items)
		{
			if (!it.func)
				continue;
			std::string t = it.text;
			for (const char* bad : {"gl_FragDepth", "gl_PrimitiveID", "gl_HelperInvocation", "o_col1", "DepthSampler",
					 "PrimMinTexture", "RtImageRov", "DepthImageRov", "Interlock"})
				if (t.find(bad) != std::string::npos)
					return fail(bad);
			t = ReplaceCallsOn(t, "Texture", "g_src");
			t = ReplaceCallsOn(t, "RtSampler", "g_rt");
			if (t.find("subpassLoad") != std::string::npos || t.find("Texture") != std::string::npos ||
				t.find("RtSampler") != std::string::npos)
				return fail("a memory read was left");
			if (t.find("discard") != std::string::npos && it.name != "main")
				return fail("discard outside main");
			// Identifiers.
			std::string r;
			for (size_t i = 0; i < t.size();)
			{
				if (IsId(t[i]) && !std::isdigit(static_cast<unsigned char>(t[i])))
				{
					size_t j = i;
					while (j < t.size() && IsId(t[j]))
						j++;
					const std::string id = t.substr(i, j - i);
					size_t pb = i;
					while (pb > 0 && std::isspace(static_cast<unsigned char>(t[pb - 1])))
						pb--;
					const bool member = pb > 0 && t[pb - 1] == '.';
					if (member)
						r += id;
					else if (funcs.count(id))
						r += id + sfx;
					else if (cb_names.count(id))
						r += id + sfx;
					else if (id == "vsIn")
						r += "vsIn" + sfx;
					else if (id == "o_col0")
						r += "o" + sfx;
					else if (id == "gl_FragCoord")
						r += "g_fc";
					else if (id == "discard")
						r += "{ g_discard = true; return; }";
					else
						r += id;
					i = j;
				}
				else if (std::isdigit(static_cast<unsigned char>(t[i])))
				{
					// A number, with any suffix letters, is never an identifier.
					while (i < t.size() && (IsId(t[i]) || t[i] == '.'))
						r += t[i++];
				}
				else
					r += t[i++];
			}
			// "{ g_discard = true; return; };" is fine GLSL.
			sec += r + "\n";
		}
		if (emit)
			out += sec;
	}

	// One step's call: vsIn as the draw had it (coordinates zero, the flat colour), o cleared, the step's main.
	auto call_step = [&](size_t k, const std::string& ind) {
		const FuseStep& st = prog.steps[k];
		const std::string sfx = fmt::format("_s{}", k);
		std::string c = ind + "g_discard = false;\n";
		for (const auto& [type, name] : vso_fields[k])
			c += ind + "vsIn" + sfx + "." + name + " = " + type + "(0);\n";
		c += ind + fmt::format("vsIn{}.c = vec4({}.0f, {}.0f, {}.0f, {}.0f);\n", sfx, st.color & 0xff, (st.color >> 8) & 0xff,
			(st.color >> 16) & 0xff, st.color >> 24);
		c += ind + "o" + sfx + " = vec4(0.0f);\n";
		c += ind + "main" + sfx + "();\n";
		return c;
	};
	// What a step leaves: each written channel of its UNORM8 store, -1 where it discarded, 0 where it writes nothing.
	auto step_result = [&](size_t k) {
		const FuseStep& st = prog.steps[k];
		const std::string q = fmt::format("fuse_store(o_s{})", k);
		std::string r = "vec4(";
		static const char* ch = "rgba";
		for (int c = 0; c < 4; c++)
			r += fmt::format("{}{}", c ? ", " : "",
				(st.wrgba & (1 << c)) ? fmt::format("(g_discard ? -1.0f : {}.{})", q, ch[c]) : std::string("0.0f"));
		return r + ")";
	};

	if (probe && !opt.compute)
	{
		const size_t k = static_cast<size_t>(opt.probe_step);
		out += "layout(location = 0) flat in uvec4 probe_src;\nlayout(location = 1) flat in uvec4 probe_rt;\n"
			   "layout(location = 2) in vec4 probe_fc;\nlayout(location = 0) out vec4 probe_out;\n";
		out += "void main()\n{\n";
		out += std::string("\tg_src = ") + (prog.steps[k].src == 0xff ? "vec4(0.0f)" : "vec4(probe_src) / 255.0f") + ";\n";
		out += "\tg_rt = vec4(probe_rt) / 255.0f;\n\tg_fc = probe_fc;\n";
		out += call_step(k, "\t");
		out += "\tprobe_out = " + step_result(k) + ";\n}\n";
		return out;
	}
	if (probe)
	{
		const size_t k = static_cast<size_t>(opt.probe_step);
		const FuseStep& st = prog.steps[k];
		const size_t n = opt.dom.size();
		out += "layout(local_size_x = 64) in;\n"
			   "layout(set = 0, binding = 0) uniform samplerBuffer probe_vals;\n"
			   "layout(std430, set = 0, binding = 1) buffer ProbeRes { uint probe_bad; uint probe_first; };\n";
		// A slot's value as the fused shader has it: a texel read, or a step's stored result.
		out += "float probe_val(uint slot, uint v)\n{\n"
			   "\treturn ((" + std::to_string(opt.mem) + "u >> slot) & 1u) != 0u ? texelFetch(probe_vals, int(v)).x :"
			   " fuse_store(vec4(float(v) / 255.0f)).x;\n}\n";
		out += "vec4 probe_run(uint s[8])\n{\n"
			   "\tvec4 R0 = vec4(probe_val(0u, s[0]), probe_val(1u, s[1]), probe_val(2u, s[2]), probe_val(3u, s[3]));\n"
			   "\tvec4 R1 = vec4(probe_val(4u, s[4]), probe_val(5u, s[5]), probe_val(6u, s[6]), probe_val(7u, s[7]));\n";
		out += std::string("\tg_src = ") + (st.src == 1 ? "R1" : st.src == 0 ? "R0" : "vec4(0.0f)") + ";\n";
		out += std::string("\tg_rt = ") + (st.dst ? "R1" : "R0") + ";\n\tg_fc = vec4(0.5f, 0.5f, 0.0f, 1.0f);\n";
		out += call_step(k, "\t");
		out += "\treturn " + step_result(k) + ";\n}\n";
		out += "void main()\n{\n\tuint id = gl_GlobalInvocationID.x;\n";
		out += fmt::format("\tif (id >= {}u)\n\t\treturn;\n", n <= 1 ? 1u : (1u << (8 * (n - 1))));
		out += fmt::format("\tfor (uint i = 0u; i < {}u; i++)\n\t{{\n", n == 0 ? 1 : 256);
		out += "\t\tuint code = id * 256u + i;\n\t\tuint s[8] = uint[8](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);\n";
		for (size_t j = 0; j < n; j++)
			out += fmt::format("\t\ts[{}] = (code >> {}u) & 255u;\n", opt.dom[j], 8 * j);
		out += "\t\tvec4 a = probe_run(s);\n";
		for (int sl = 0; sl < 8; sl++)
			if (opt.drop & (1 << sl))
				out += fmt::format("\t\ts[{}] = 0u;\n", sl);
		out += "\t\tvec4 b = probe_run(s);\n"
			   "\t\tif (any(notEqual(floatBitsToUint(a), floatBitsToUint(b))))\n\t\t{\n"
			   "\t\t\tif (atomicAdd(probe_bad, 1u) == 0u)\n\t\t\t\tprobe_first = code;\n\t\t}\n\t}\n}\n";
		return out;
	}

	// The fused main.
	out += "void main()\n{\n\tivec2 P = ivec2(gl_FragCoord.xy);\n\tivec2 off = ivec2(0);\n";
	for (size_t i = 0; i < prog.inst.size(); i++)
	{
		const GSVector4i& v = prog.inst[i];
		out += fmt::format("\t{}if (P.x >= {} && P.x < {}) off = ivec2({}, {});\n", i ? "else " : "", v.x, v.y, v.z, v.w);
	}
	out += "\tvec4 R0 = " + rt_read + ";\n";
	out += opt.s_dead ? "\tvec4 R1 = vec4(0.0f); // S proven unread (ProveSourceDead)\n" : "\tvec4 R1 = texelFetch(Texture, P - off, 0);\n";
	// Bench: debug.armsx2.fusecut=N runs only the first N steps (wrong picture; for cost breakdown).
	size_t cut = prog.steps.size();
#ifdef __ANDROID__
	{
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.fusecut", v) > 0 && v[0] >= '0' && v[0] <= '9')
			cut = std::min<size_t>(cut, static_cast<size_t>(v[0] - '0'));
	}
#endif
	for (size_t k = 0; k < cut; k++)
	{
		const FuseStep& st = prog.steps[k];
		const std::string sfx = fmt::format("_s{}", k);
		const std::string dst = st.dst ? "R1" : "R0";
		out += "\tg_src = " + std::string(st.src == 1 ? "R1" : st.src == 0 ? "R0" : "vec4(0.0f)") + ";\n";
		out += "\tg_rt = " + dst + ";\n";
		out += std::string("\tg_fc = vec4(vec2(P") + (st.dst ? " - off" : "") + ") + 0.5f, gl_FragCoord.zw);\n";
		out += call_step(k, "\t");
		out += "\tif (!g_discard)\n\t{\n\t\tvec4 q = fuse_store(o" + sfx + ");\n";
		static const char* ch = "rgba";
		for (int c = 0; c < 4; c++)
			if (st.wrgba & (1 << c))
				out += fmt::format("\t\t{}.{} = q.{};\n", dst, ch[c], ch[c]);
		out += "\t}\n";
	}
	out += "\to_col0 = R0;\n}\n";
	return out;
}

// Proof that what S holds in memory never reaches the result, so the fused shader need not fetch it.
// Registers are slots: R0.rgba 0-3 (X), R1.rgba 4-7 (S). A slot of S is "memory" until a step that cannot discard
// writes it. For every step that reads S (as source or as its own target) while a slot of S is still memory:
//  1. the step's probe (its exact code, inputs as plain values) is compiled and its SPIR-V analysed: the slots
//     each written channel, and the discard, can depend on (GSFuseAnalyzeProbe only over-approximates);
//  2. if a memory slot of S is among them, the same code runs on this GPU for every value of every slot it can
//     depend on (at most 3 bytes, 16.7M cases), each value made the way the fused shader makes it (a texel
//     read, or a step's UNORM8 store), and the written result must be bit-identical with those S slots at 0.
// Any step not proven, or anything not understood, keeps the fetch.
bool GSDeviceVK::ProveSourceDead(const FuseProgram& prog)
{
	enum : u8 { MEM, COMPUTED, MIXED };
	u8 origin[8] = {MEM, MEM, MEM, MEM, MEM, MEM, MEM, MEM};
	for (size_t k = 0; k < prog.steps.size(); k++)
	{
		const FuseStep& st = prog.steps[k];
		FuseGenOpt opt;
		opt.probe_step = static_cast<int>(k);
		const std::string frag = GenerateFusedSource(prog, opt);
		if (frag.empty())
			return false;
		const bool can_discard = frag.find("g_discard = true") != std::string::npos;
		const bool reads_s = st.src == 1 || st.dst == 1;
		bool s_mem = false;
		for (int c = 4; c < 8; c++)
			s_mem |= origin[c] != COMPUTED;

		if (reads_s && s_mem && st.wrgba)
		{
			const std::vector<u32> spv = g_vulkan_shader_cache->CompileFragmentSPIRV(frag);
			const GSFuseDeps deps = GSFuseAnalyzeProbe(spv);
			if (!deps.ok)
			{
				Console.WriteLn("Fused proof: step %zu not analysed", k);
				return false;
			}
			u16 groups = 0;
			for (int c = 0; c < 4; c++)
				if (st.wrgba & (1 << c))
					groups |= deps.out[c];
			u8 dom = 0;
			for (int g = 0; g < 4; g++)
				if ((groups >> g & 1) && st.src != 0xff)
					dom |= 1u << (st.src * 4 + g);
			for (int g = 0; g < 4; g++)
				if (groups >> (4 + g) & 1)
					dom |= 1u << ((st.dst ? 4 : 0) + g);
			u8 drop = 0;
			for (int sl = 4; sl < 8; sl++)
				if ((dom >> sl & 1) && origin[sl] != COMPUTED)
					drop |= 1u << sl;
			Console.WriteLn("Fused proof: step %zu depends on slots %02x%s, S memory slots among them %02x", k, dom,
				(groups & 0x100) ? " and the pixel position" : "", drop);
#ifdef __ANDROID__
			if (char v[PROP_VALUE_MAX] = {}; __system_property_get("debug.armsx2.fusedump", v) > 0 && v[0] == '1')
				if (FILE* f = std::fopen(fmt::format("/sdcard/Android/data/com.armsx2/files/fuseprobe{}.frag", k).c_str(), "w"))
				{
					std::fwrite(frag.data(), 1, frag.size(), f);
					std::fclose(f);
				}
#endif
			if (drop)
			{
				opt.compute = true;
				opt.drop = drop;
				for (int sl = 0; sl < 8; sl++)
				{
					if (!(dom >> sl & 1))
						continue;
					if (origin[sl] == MIXED || (groups & 0x100))
						return false;
					opt.dom.push_back(static_cast<u8>(sl));
					if (origin[sl] == MEM)
						opt.mem |= 1u << sl;
				}
				if (opt.dom.size() > 3)
				{
					Console.WriteLn("Fused proof: step %zu needs %zu bytes, too many to try", k, opt.dom.size());
					return false;
				}
				const std::string comp = GenerateFusedSource(prog, opt);
				const u32 cases = 1u << (8 * opt.dom.size());
				const u32 inv = opt.dom.size() <= 1 ? 1u : cases / 256u;
				const s64 bad = comp.empty() ? -1 : RunFuseProof(comp, (inv + 63) / 64);
				Console.WriteLn("Fused proof: step %zu, %u cases on the GPU: %lld differ", k, cases, static_cast<long long>(bad));
				if (bad != 0)
					return false;
			}
		}
		for (int c = 0; c < 4; c++)
		{
			if (!(st.wrgba & (1 << c)))
				continue;
			u8& o = origin[(st.dst ? 4 : 0) + c];
			o = !can_discard ? COMPUTED : (o == COMPUTED ? COMPUTED : MIXED);
		}
	}
	return true;
}

s64 GSDeviceVK::RunFuseProof(const std::string& src, u32 groups)
{
	const std::vector<u32> spv = g_vulkan_shader_cache->CompileFragmentSPIRV(src, true);
	if (spv.size() < 5)
		return -1;
	// Only set 0 (the probe's own) may be decorated: a texture of the draw still read would have no descriptor.
	for (size_t i = 5; i < spv.size();)
	{
		const u32 n = spv[i] >> 16, op = spv[i] & 0xffff;
		if (n == 0 || i + n > spv.size())
			return -1;
		if (op == 71 && n >= 4 && spv[i + 2] == 34 && spv[i + 3] != 0) // OpDecorate DescriptorSet != 0
		{
			Console.WriteLn("Fused proof: the probe still reads a resource of the draw");
			return -1;
		}
		i += n;
	}
	VkDevice dev = m_device;
	VkShaderModule mod = VK_NULL_HANDLE;
	const VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
	if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS)
		return -1;
	s64 result = -1;
	// Plain host-coherent memory, not VMA: the allocator is externally synchronized and this runs on the
	// fused-shader worker too.
	struct HostBuf
	{
		VkBuffer buf = VK_NULL_HANDLE;
		VkDeviceMemory mem = VK_NULL_HANDLE;
		void* ptr = nullptr;
	};
	HostBuf vb, rb;
	auto make_buf = [&](HostBuf& h, VkDeviceSize size, VkBufferUsageFlags usage) {
		const VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE};
		if (vkCreateBuffer(dev, &bci, nullptr, &h.buf) != VK_SUCCESS)
			return false;
		VkMemoryRequirements req;
		vkGetBufferMemoryRequirements(dev, h.buf, &req);
		VkPhysicalDeviceMemoryProperties mp;
		vkGetPhysicalDeviceMemoryProperties(m_physical_device, &mp);
		const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
		u32 type = UINT32_MAX;
		for (u32 i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++)
			if ((req.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want)
				type = i;
		if (type == UINT32_MAX)
			return false;
		const VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
		if (vkAllocateMemory(dev, &mai, nullptr, &h.mem) != VK_SUCCESS || vkBindBufferMemory(dev, h.buf, h.mem, 0) != VK_SUCCESS)
			return false;
		return vkMapMemory(dev, h.mem, 0, VK_WHOLE_SIZE, 0, &h.ptr) == VK_SUCCESS;
	};
	VkBuffer& vals = vb.buf;
	VkBuffer& res = rb.buf;
	VkBufferView view = VK_NULL_HANDLE;
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	VkPipelineLayout pl = VK_NULL_HANDLE;
	VkPipeline pipe = VK_NULL_HANDLE;
	VkDescriptorPool pool = VK_NULL_HANDLE;
	VkCommandPool cpool = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	do
	{
		if (!make_buf(vb, 1024, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT) ||
			!make_buf(rb, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
			break;
		// Texel v of the value buffer is (v, v, v, v): a texel read of byte v, converted by the hardware.
		for (u32 v = 0; v < 256; v++)
			std::memset(static_cast<u8*>(vb.ptr) + v * 4, static_cast<int>(v), 4);
		std::memset(rb.ptr, 0, 16);

		const VkBufferViewCreateInfo bvci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, vals,
			VK_FORMAT_R8G8B8A8_UNORM, 0, 1024};
		if (vkCreateBufferView(dev, &bvci, nullptr, &view) != VK_SUCCESS)
			break;
		const VkDescriptorSetLayoutBinding b[2] = {
			{0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
			{1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
		const VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
		if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS)
			break;
		const VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
		if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) != VK_SUCCESS)
			break;
		const VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
			{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr},
			pl, VK_NULL_HANDLE, -1};
		if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS)
			break;
		const VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
		const VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, ps};
		if (vkCreateDescriptorPool(dev, &dpci, nullptr, &pool) != VK_SUCCESS)
			break;
		VkDescriptorSet set = VK_NULL_HANDLE;
		const VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &dsl};
		if (vkAllocateDescriptorSets(dev, &dsai, &set) != VK_SUCCESS)
			break;
		const VkDescriptorBufferInfo rbi = {res, 0, 16};
		const VkWriteDescriptorSet wr[2] = {
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, nullptr, nullptr, &view},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rbi, nullptr}};
		vkUpdateDescriptorSets(dev, 2, wr, 0, nullptr);

		const VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
			VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, m_graphics_queue_family_index};
		if (vkCreateCommandPool(dev, &cpi, nullptr, &cpool) != VK_SUCCESS)
			break;
		VkCommandBuffer cb = VK_NULL_HANDLE;
		const VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool,
			VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
		if (vkAllocateCommandBuffers(dev, &cbai, &cb) != VK_SUCCESS)
			break;
		const VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
			VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
		vkBeginCommandBuffer(cb, &bi);
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
		vkCmdDispatch(cb, groups, 1, 1);
		const VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
		if (vkEndCommandBuffer(cb) != VK_SUCCESS)
			break;
		const VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
		if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS)
			break;
		if (std::this_thread::get_id() == m_fuse_thread.get_id())
		{
			// The GS back thread owns the queue: it submits this after its next frame's submit.
			{
				std::unique_lock lock(m_fuse_mutex);
				m_fuse_submits.push_back({cb, fence});
				m_fuse_submits_waiting.store(true, std::memory_order_release);
			}
			if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 10'000'000'000ull) != VK_SUCCESS)
			{
				// Not run in time (no frames): the command buffer may still be waiting in the list, so everything
				// it uses is left alive rather than freed under the queue. Unproven: S stays fetched.
				return -1;
			}
		}
		else
		{
			const VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
			WaitPresentIdle(); // the present thread may present on this queue
			if (vkQueueSubmit(m_graphics_queue, 1, &si, fence) != VK_SUCCESS)
				break;
			if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 10'000'000'000ull) != VK_SUCCESS)
				break;
		}
		const u32* r = static_cast<const u32*>(rb.ptr);
		result = r[0];
		if (r[0])
			Console.WriteLn("Fused proof: first differing case %08x", r[1]);
	} while (false);
	vkDestroyShaderModule(dev, mod, nullptr);
	if (fence) vkDestroyFence(dev, fence, nullptr);
	if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
	if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
	if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
	if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
	if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
	if (view) vkDestroyBufferView(dev, view, nullptr);
	for (HostBuf* h : {&vb, &rb})
	{
		if (h->buf) vkDestroyBuffer(dev, h->buf, nullptr);
		if (h->mem) vkFreeMemory(dev, h->mem, nullptr);
	}
	return result;
}

static bool FuseAsyncOn()
{
	static const bool on = [] {
		if (const char* e = std::getenv("DEBUG_ARMSX2_FUSEASYNC"))
			return std::atoi(e) != 0;
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.fuseasync", v) > 0)
			return std::atoi(v) != 0;
#endif
		return true;
	}();
	return on;
}

u8 GSDeviceVK::CreateFusedShader(const FuseProgram& prog_in)
{
	FuseProgram prog = prog_in;
	for (FuseStep& s : prog.steps)
		s.cb = CompletePSConstants(s.cb);

	std::string key;
	auto put = [&](const void* p, size_t n) { key.append(static_cast<const char*>(p), n); };
	put(&prog.base, sizeof(prog.base));
	for (const FuseStep& s : prog.steps)
	{
		put(&s.ps, sizeof(s.ps));
		put(&s.cb, sizeof(s.cb));
		put(&s.dst, 1);
		put(&s.src, 1);
		put(&s.wrgba, 1);
		put(&s.color, 4);
	}
	for (const GSVector4i& v : prog.inst)
		put(&v, sizeof(v));

	std::unique_lock lock(m_fuse_mutex);
	if (const auto it = m_fused_ids.find(key); it != m_fused_ids.end())
		return it->second;
	if (m_fused_pending.count(key))
		return 0; // being built: this chain draws in order
	if (m_fused_count.load(std::memory_order_relaxed) + m_fused_pending.size() >= m_fused_modules.size())
		return 0;
	if (!FuseAsyncOn())
	{
		lock.unlock();
		const u8 id = BuildFusedShader(prog);
		lock.lock();
		m_fused_ids.emplace(std::move(key), id);
		return id;
	}
	m_fused_pending.insert(key);
	m_fuse_jobs.emplace_back(std::move(key), prog);
	if (!m_fuse_thread.joinable())
	{
		m_fuse_stop = false;
		m_fuse_thread = std::thread(&GSDeviceVK::FuseWorker, this);
	}
	m_fuse_cv.notify_one();
	return 0;
}

void GSDeviceVK::FuseWorker()
{
	std::unique_lock lock(m_fuse_mutex);
	for (;;)
	{
		m_fuse_cv.wait(lock, [this] { return m_fuse_stop || !m_fuse_jobs.empty(); });
		if (m_fuse_stop)
			return;
		auto job = std::move(m_fuse_jobs.front());
		m_fuse_jobs.pop_front();
		lock.unlock();
		const u8 id = BuildFusedShader(job.second);
		lock.lock();
		m_fused_pending.erase(job.first);
		m_fused_ids.emplace(std::move(job.first), id);
	}
}

void GSDeviceVK::StopFuseWorker()
{
	if (!m_fuse_thread.joinable())
		return;
	// A proof the worker waits on is submitted first, so that it does not wait out its timeout.
	SubmitFuseProofs();
	{
		std::unique_lock lock(m_fuse_mutex);
		m_fuse_stop = true;
		m_fuse_jobs.clear();
	}
	m_fuse_cv.notify_all();
	m_fuse_thread.join();
	SubmitFuseProofs();
}

void GSDeviceVK::SubmitFuseProofs()
{
	std::vector<FuseSubmit> subs;
	{
		std::unique_lock lock(m_fuse_mutex);
		subs.swap(m_fuse_submits);
		m_fuse_submits_waiting.store(false, std::memory_order_release);
	}
	for (const FuseSubmit& s : subs)
	{
		const VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &s.cb, 0, nullptr};
		vkQueueSubmit(m_graphics_queue, 1, &si, s.fence);
	}
}

u8 GSDeviceVK::BuildFusedShader(const FuseProgram& prog)
{
	u8 id = 0;
	FuseGenOpt gen;
	gen.s_dead = ProveSourceDead(prog);
	Console.WriteLn("Fused shader: S %s", gen.s_dead ? "proven unread, not fetched" : "fetched");
	std::string src = GenerateFusedSource(prog, gen);
	if (!src.empty())
	{
		// The fused draw binds the base draw's resources only: a step that still reads one of its own (the
		// palette: set 1, binding 1) would read the wrong one.
		const std::vector<u32> spv = g_vulkan_shader_cache->CompileFragmentSPIRV(src);
		std::unordered_map<u32, u32> set_of, binding_of;
		for (size_t i = 5; i < spv.size();)
		{
			const u32 n = spv[i] >> 16, op = spv[i] & 0xffff;
			if (n == 0 || i + n > spv.size())
				break;
			if (op == 71 && n >= 4 && spv[i + 2] == 34)
				set_of[spv[i + 1]] = spv[i + 3];
			if (op == 71 && n >= 4 && spv[i + 2] == 33)
				binding_of[spv[i + 1]] = spv[i + 3];
			i += n;
		}
		if (spv.empty())
		{
			Console.Error("Fused shader: compile failed (source in fused_fail.glsl)");
			if (FILE* f = std::fopen("/sdcard/Android/data/com.armsx2/files/fused_fail.glsl", "w"))
			{
				std::fwrite(src.data(), 1, src.size(), f);
				std::fclose(f);
			}
		}
		// The palette counts only when an instruction uses it: a declaration alone stays in the SPIR-V under some
		// headers (the RTZ execution mode's spirv_intrinsics), unread.
		std::set<u32> pal_ids;
		for (const auto& [vid, set] : set_of)
			if (set == 1 && binding_of.count(vid) && binding_of[vid] == 1)
				pal_ids.insert(vid);
		bool palette = spv.empty();
		if (!pal_ids.empty())
		{
			for (size_t i = 5; i < spv.size() && !palette;)
			{
				const u32 n = spv[i] >> 16, op = spv[i] & 0xffff;
				if (n == 0 || i + n > spv.size())
					break;
				// OpName 5, OpMemberName 6, OpEntryPoint 15, OpVariable 59, OpDecorate 71: not a use.
				if (op != 5 && op != 6 && op != 15 && op != 59 && op != 71)
					for (u32 w = 1; w < n; w++)
						palette |= pal_ids.count(spv[i + w]) != 0;
				i += n;
			}
		}
		if (palette)
		{
			Console.Error("Fused shader: a step reads its palette");
			src.clear();
		}
	}
	if (!src.empty())
	{
#ifdef __ANDROID__
		if (FILE* f = std::fopen(fmt::format("/sdcard/Android/data/com.armsx2/files/fused_{}.glsl", m_fused_count.load() + 1).c_str(), "w"))
		{
			std::fwrite(src.data(), 1, src.size(), f);
			std::fclose(f);
		}
#endif
		if (VkShaderModule mod = g_vulkan_shader_cache->GetFragmentShader(src))
		{
			std::unique_lock lock(m_fuse_mutex);
			const u32 n = m_fused_count.load(std::memory_order_relaxed);
			if (n < m_fused_modules.size())
			{
				m_fused_modules[n] = mod;
				m_fused_count.store(n + 1, std::memory_order_release);
				id = static_cast<u8>(n + 1);
				Console.WriteLn("Fused shader %u built (%zu steps, %zu instances)", id, prog.steps.size(), prog.inst.size());
			}
			else
				vkDestroyShaderModule(m_device, mod, nullptr);
		}
		else
			Console.Error("Fused shader: compile failed");
	}
	return id;
}
