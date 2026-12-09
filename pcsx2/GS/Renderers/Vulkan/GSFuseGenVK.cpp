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

#include "common/Console.h"

#include "fmt/format.h"

#include <cctype>
#include <cstring>
#include <set>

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
			fields.push_back({type, name, off});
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

std::string GSDeviceVK::GenerateFusedSource(const FuseProgram& prog)
{
	auto pre = [&](const GSHWDrawConfig::PSSelector& sel) {
		return g_vulkan_shader_cache->PreprocessFragment(BuildTFXFragmentSource(sel));
	};
	auto fail = [](const char* why) {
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
		decls += it.text + "\n";
	}
	if (rt_read.empty())
		return fail("base has no RT read");
	if (decls.find("out vec4 o_col0") == std::string::npos)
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
		out += "struct VSO" + sfx + " {" + vso + "};\nVSO" + sfx + " vsIn" + sfx + ";\nvec4 o" + sfx + ";\n";
		for (const Field& f : fields)
			out += f.type + " " + f.name + sfx + " = " +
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
			out += r + "\n";
		}
	}

	// The fused main.
	out += "void main()\n{\n\tivec2 P = ivec2(gl_FragCoord.xy);\n\tivec2 off = ivec2(0);\n";
	for (size_t i = 0; i < prog.inst.size(); i++)
	{
		const GSVector4i& v = prog.inst[i];
		out += fmt::format("\t{}if (P.x >= {} && P.x < {}) off = ivec2({}, {});\n", i ? "else " : "", v.x, v.y, v.z, v.w);
	}
	out += "\tvec4 R0 = " + rt_read + ";\n";
	out += "\tvec4 R1 = texelFetch(Texture, P - off, 0);\n";
	for (size_t k = 0; k < prog.steps.size(); k++)
	{
		const FuseStep& st = prog.steps[k];
		const std::string sfx = fmt::format("_s{}", k);
		const std::string dst = st.dst ? "R1" : "R0";
		out += "\tg_discard = false;\n";
		out += "\tg_src = " + std::string(st.src == 1 ? "R1" : st.src == 0 ? "R0" : "vec4(0.0f)") + ";\n";
		out += "\tg_rt = " + dst + ";\n";
		out += std::string("\tg_fc = vec4(vec2(P") + (st.dst ? " - off" : "") + ") + 0.5f, gl_FragCoord.zw);\n";
		// Zero every vsIn field (declared "type name;"), then the colour.
		for (const auto& [type, name] : vso_fields[k])
			out += "\tvsIn" + sfx + "." + name + " = " + type + "(0);\n";
		out += fmt::format("\tvsIn{}.c = vec4({}.0f, {}.0f, {}.0f, {}.0f);\n", sfx, st.color & 0xff, (st.color >> 8) & 0xff,
			(st.color >> 16) & 0xff, st.color >> 24);
		out += "\to" + sfx + " = vec4(0.0f);\n";
		out += "\tmain" + sfx + "();\n";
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

u8 GSDeviceVK::CreateFusedShader(const FuseProgram& prog)
{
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
	if (const auto it = m_fused_ids.find(key); it != m_fused_ids.end())
		return it->second;
	if (m_fused_modules.size() >= 255)
		return 0;

	u8 id = 0;
	const std::string src = GenerateFusedSource(prog);
	if (!src.empty())
	{
#ifdef __ANDROID__
		if (FILE* f = std::fopen(fmt::format("/sdcard/Android/data/com.armsx2/files/fused_{}.glsl", m_fused_modules.size() + 1).c_str(), "w"))
		{
			std::fwrite(src.data(), 1, src.size(), f);
			std::fclose(f);
		}
#endif
		if (VkShaderModule mod = g_vulkan_shader_cache->GetFragmentShader(src))
		{
			m_fused_modules.push_back(mod);
			id = static_cast<u8>(m_fused_modules.size());
			Console.WriteLn("Fused shader %u built (%zu steps, %zu instances)", id, prog.steps.size(), prog.inst.size());
		}
		else
			Console.Error("Fused shader: compile failed");
	}
	m_fused_ids.emplace(std::move(key), id);
	return id;
}
