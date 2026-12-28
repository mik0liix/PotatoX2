// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// HALF_COLOR (GS option "half-precision colour"): the colour path -- the vertex colour, the
// texel after it is made a whole 0..255 number, the modulate/fog/blend/dither/clamp arithmetic --
// runs at mediump (RelaxedPrecision: FP16 on mobile GPUs). Coordinates, depth, the RT read and
// every 16-bit-range colour (COLCLIP_HW, x65535) stay highp: there FP16 cannot hold the values.
// HALF_COLOR 1: only the vertex colour crosses from the vertex to the pixel shader at half
// precision (HCOLV: half the varying traffic); 2: the colour arithmetic too (HCOL).
// Exact: every 16-bit step works on whole numbers 0..255 (checked for every input). HALF_GS 1 (default):
// the GS's own whole numbers -- the Gouraud colour stored per pixel as a byte (floor), the fog factor
// floored and Cf + floor((Cv - Cf) * F / 256), the bilinear filter with 4-bit weights (PS_HALF_INT) --
// as the software renderer does (GSDrawScanline), so nothing is fractional. HALF_GS 0: the original's
// fractions kept at 32 bits; a Gouraud colour that stays fractional to the output keeps the shader 32-bit.
// PS_BLEND_HW 2..6 hand the blend unit fractions it multiplies with (Alpha * 128 / 255, Cs * Alpha, (A - 1) * 255):
// those stay 32-bit as the output does (device 2026-12-18: 10k px of a frame 1-2 low under RTZ).
#if defined(HALF_COLOR) && HALF_COLOR >= 2 && !(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW) && \
	!(defined(PS_IIP) && PS_IIP != 0 && !(defined(HALF_GS) && HALF_GS) && \
		!(defined(PS_TFX) && (PS_TFX == 0 || PS_TFX == 1) && defined(PS_TCC) && PS_TCC == 1))
	#define HCOL mediump
	#define HCOL_ON 1
#else
	#define HCOL
	#define HCOL_ON 0
#endif
// The blend stage's precision. PS_BLEND_HW 2..6 and blend mix hand the hardware blender fractions (Alpha * 128 / 255,
// Cs * Alpha, (A - 1) * 255, +-124/256 near 255) that 16 bits cannot hold: there the colour after ps_color() -- the
// blend maths, dither, clamp and the output -- runs at 32 bits, everything before it stays 16. Blending those in the
// shader instead (HalfSwBlend) was exact too but cost up to +16% frag on the G52 (fp16cost 2026-12-18).
#if HCOL_ON && ((defined(PS_BLEND_HW) && PS_BLEND_HW >= 2) || (defined(PS_BLEND_MIX) && PS_BLEND_MIX > 0))
	#define HCOLB highp
#else
	#define HCOLB HCOL
#endif
#if defined(HALF_COLOR) && HALF_COLOR >= 1 && !(defined(HALF_VARY) && HALF_VARY == 0)
	#define HCOLV mediump // the flat colour only (whole numbers); a Gouraud one stays 32-bit
#else
	#define HCOLV
#endif

//////////////////////////////////////////////////////////////////////
// Vertex Shader
//////////////////////////////////////////////////////////////////////

#if defined(VERTEX_SHADER)

#ifndef VS_EXPAND_NONE
#define VS_EXPAND_NONE 0
#define VS_EXPAND_POINT 1
#define VS_EXPAND_LINE 2
#define VS_EXPAND_SPRITE 3
#define VS_EXPAND_LINE_AA1 4
#define VS_EXPAND_TRIANGLE_AA1 5
#endif

layout(std140, set = 0, binding = 0) uniform cb0
{
	vec2 VertexScale;
	vec2 VertexOffset;
	vec2 TextureScale;
	vec2 TextureOffset;
	vec2 PointSize;
	uint MaxDepth;
	float LineAA1Width;
};

layout(location = 0) out VSOutput
{
	vec4 t;
	vec4 ti;

	#if VS_IIP != 0
		vec4 c;
	#else
		flat HCOLV vec4 c;
	#endif

	float inv_cov; // We use the inverse to make it simpler to interpolate.
	flat uint interior; // 1 for triangle interior; 0 for edge;
} vsOut;

#if VS_EXPAND == VS_EXPAND_NONE

layout(location = 0) in vec2 a_st;
layout(location = 1) in uvec4 a_c;
layout(location = 2) in float a_q;
layout(location = 3) in uvec2 a_p;
layout(location = 4) in uint a_z;
layout(location = 5) in uvec2 a_uv;
layout(location = 6) in vec4 a_f;

void main()
{
	// Clamp to max depth, gs doesn't wrap
	uint z = min(a_z, MaxDepth);

	// pos -= 0.05 (1/320 pixel) helps avoiding rounding problems (integral part of pos is usually 5 digits, 0.05 is about as low as we can go)
	// example: ceil(afterseveralvertextransformations(y = 133)) => 134 => line 133 stays empty
	// input granularity is 1/16 pixel, anything smaller than that won't step drawing up/left by one pixel
	// example: 133.0625 (133 + 1/16) should start from line 134, ceil(133.0625 - 0.05) still above 133

	gl_Position = vec4(a_p, float(z), 1.0f) - vec4(0.05f, 0.05f, 0, 0);
	gl_Position.xy = gl_Position.xy * vec2(VertexScale.x, -VertexScale.y) - vec2(VertexOffset.x, -VertexOffset.y);
	gl_Position.z *= exp2(-32.0f);		// integer->float depth
	gl_Position.y = -gl_Position.y;

#if GPU_PROFILE_MALI
	// Mali HW bug (PPSSPP EQUAL_WZ_CORRUPTS_DEPTH): clip-space z == w corrupts the
	// depth buffer after the perspective divide. Nudge z off w. No-op off Mali.
	if (gl_Position.z == gl_Position.w) gl_Position.z *= 0.999999f;
#endif

	#if VS_TME
		vec2 uv = a_uv - TextureOffset;
		vec2 st = a_st - TextureOffset;

		// Integer nomalized
		vsOut.ti.xy = uv * TextureScale;

		#if VS_FST
			// Integer integral
			vsOut.ti.zw = uv;
		#else
			// float for post-processing in some games
			vsOut.ti.zw = st / TextureScale;
		#endif

		// Float coords
		vsOut.t.xy = st;
		#if VS_SPRITE_EDGE_CLAMP
			// An FST sprite's ST carries its far-edge sample limit, normalised like the UV.
			vsOut.t.xy = st * TextureScale;
		#endif
		vsOut.t.w = a_q;
	#else
		vsOut.t = vec4(0.0f, 0.0f, 0.0f, 1.0f);
		vsOut.ti = vec4(0.0f);
	#endif

	#if VS_POINT_SIZE
		gl_PointSize = PointSize.x;
	#endif

	vsOut.c = vec4(a_c);
	vsOut.t.z = a_f.r;
	#if VS_PAIR
		// The second texture's ST travels in the colour and the integer UV, bit for bit.
		vsOut.ti.xy = vec2(uintBitsToFloat(a_c.r | (a_c.g << 8) | (a_c.b << 16) | (a_c.a << 24)),
			uintBitsToFloat(a_uv.x | (a_uv.y << 16))) - TextureOffset;
	#endif
}

#else // VS_EXPAND

struct RawVertex
{
	vec2 ST;
	uint RGBA;
	float Q;
	uint XY;
	uint Z;
	uint UV;
	uint FOG;
};

layout(push_constant) uniform cb2
{
	uint BaseVertex;
	uint BaseIndex;
	uint pad_cb2_0;
	uint pad_cb2_1;
};

layout(std140, set = 0, binding = 2) readonly buffer VertexBuffer {
	RawVertex vertex_buffer[];
};

// Warning: use std430 instead of std140 so that the ints are tightly packed.
layout(std430, set = 0, binding = 3) readonly buffer IndexBuffer {
	uint index_buffer[];
};

struct ProcessedVertex
{
	vec4 p;
	vec4 t;
	vec4 ti;
	vec4 c;
};

uint load_index(uint _i)
{
	uint i = _i + BaseIndex;
	// i is even => load lower 16 bits; i odd => load upper 16 bits.
	// uint shift = (i & 1u) << 4u;
	uint shift = (i & 1u) != 0u ? 16u : 0u;
	return (index_buffer[i >> 1u] >> shift) & 0xFFFFu;
}

ProcessedVertex load_vertex(uint index)
{
	RawVertex rvtx = vertex_buffer[BaseVertex + index];

	vec2 a_st = rvtx.ST;
	uvec4 a_c = uvec4(bitfieldExtract(rvtx.RGBA, 0, 8), bitfieldExtract(rvtx.RGBA, 8, 8),
	                  bitfieldExtract(rvtx.RGBA, 16, 8), bitfieldExtract(rvtx.RGBA, 24, 8));
	float a_q = rvtx.Q;
	uvec2 a_p = uvec2(bitfieldExtract(rvtx.XY, 0, 16), bitfieldExtract(rvtx.XY, 16, 16));
	uint a_z = rvtx.Z;
	uvec2 a_uv = uvec2(bitfieldExtract(rvtx.UV, 0, 16), bitfieldExtract(rvtx.UV, 16, 16));
	vec4 a_f = unpackUnorm4x8(rvtx.FOG);

	ProcessedVertex vtx;

	uint z = min(a_z, MaxDepth);
	vtx.p = vec4(a_p, float(z), 1.0f) - vec4(0.05f, 0.05f, 0, 0);
	vtx.p.xy = vtx.p.xy * vec2(VertexScale.x, -VertexScale.y) - vec2(VertexOffset.x, -VertexOffset.y);
	vtx.p.z *= exp2(-32.0f);		// integer->float depth
	vtx.p.y = -vtx.p.y;

	#if VS_TME
		vec2 uv = a_uv - TextureOffset;
		vec2 st = a_st - TextureOffset;
		vtx.ti.xy = uv * TextureScale;

		#if VS_FST
			vtx.ti.zw = uv;
		#else
			vtx.ti.zw = st / TextureScale;
		#endif

		vtx.t.xy = st;
		#if VS_SPRITE_EDGE_CLAMP
			vtx.t.xy = st * TextureScale;
		#endif
		vtx.t.w = a_q;
	#else
		vtx.t = vec4(0.0f, 0.0f, 0.0f, 1.0f);
		vtx.ti = vec4(0.0f);
	#endif

	vtx.c = a_c;
	vtx.t.z = a_f.r;

	return vtx;
}

// Convert XY from NDC to GS pixel coordinates (i.e. 1.0 = 1 GS pixel).
vec2 get_xy_unscaled(vec2 xy)
{
	return round(xy / VertexScale) / 16.0f;
}

// Get the XY deltas in GS pixel coordinates, using first vertex as the origin.
mat2 get_xy_deltas_unscaled(ProcessedVertex v0, ProcessedVertex v1, ProcessedVertex v2)
{
	vec2 xy0 = get_xy_unscaled(v0.p.xy);
	vec2 xy1 = get_xy_unscaled(v1.p.xy);
	vec2 xy2 = get_xy_unscaled(v2.p.xy);
	return mat2(xy1 - xy0, xy2 - xy0);
}

// Get the AA1 outward expand direction to the edge formed by the first two vertices.
// This is up or down for shallow (X dominant) edges, and right or left for steep (Y dominant) edges.
// Similar expansion to line AA1 except instead of expanding on both sides of the line,
// expand on on the side towards the outside of the triangle.
vec2 get_aa1_triangle_expand_dir(ProcessedVertex v0, ProcessedVertex v1, ProcessedVertex v2)
{
	mat2 xy_deltas = get_xy_deltas_unscaled(v0, v1, v2);
	vec2 line_delta = xy_deltas[0];
	vec2 line_opposite = xy_deltas[1];

	vec2 line_normal = vec2(line_delta.y, -line_delta.x);
	vec2 line_expand = abs(line_delta.x) >= abs(line_delta.y) ? vec2(0.0f, 1.0f) : vec2(1.0f, 0.0f);

	if ((dot(line_expand, line_normal) >= 0.0f) == (dot(line_opposite, line_normal) >= 0.0f))
	{
		// Expand direction point towards the interior so flip it.
		line_expand = -line_expand;
	}

	return line_expand;
}

// The console's UV sprite ramp (GSCoordinateWalk.h, GSSpriteRampBias): a texel-coordinate sprite walks
// U (V) a hair below the exact coordinate from its second pixel on, on an axis where the coordinate
// ascends by a whole number of sixteenths of a texel per pixel and the sprite's own pixel extent is not a
// power of two. Where every sample point is on the sixteenth grid (the seed too), that hair reads the same
// texel and the same 4-bit bilinear weight as a sixteenth, so the pixel shader lowers the coordinate by
// a sixteenth. Off the grid the hair changes nothing, so the axis is left alone.
//
// Returns the value this corner carries in ST: the distance in pixels from halfway between the
// sprite's first and second sampled pixel, so it interpolates to above zero exactly where the pixel
// shader lowers the coordinate. -65536 on an axis that does not ramp. Positions and coordinates are the
// raw 12.4 values; an XYOFFSET with a fractional pixel part would move the first pixel, which this ignores.
//
// The divisibility tests use no integer division, which GPUs without a divider expand into a long
// sequence. step is du * 16 / dp rounded through a float divide; it is the step in sixteenths per pixel
// exactly when it multiplies back to du * 16. Every operand is below 2^20 and so exact in a float, and a
// quotient below 2^20 that is off by under 8 ulp still rounds to the whole number. The first sample lies
// (first - p0) sixteenths of a pixel past p0, so its coordinate is on the sixteenth grid when
// (first - p0) * step is a multiple of 16.
float sprite_ramp_mark(uint pa, uint pb, uint ua, uint ub, uint corner)
{
	int p0 = int(min(pa, pb));
	int p1 = int(max(pa, pb));
	int du = pa <= pb ? int(ub) - int(ua) : int(ua) - int(ub);
	int dp = p1 - p0;
	// The first sampled pixel and the sampled extent, both in 12.4. The extent test is non-zero when the
	// pixel count is neither zero nor a power of two.
	int first = (p0 + 15) & ~15;
	int extent = ((p1 + 15) & ~15) - first;
	int step = int(float(du << 4) / float(dp) + 0.5f);
	bool ramps = du > 0 && step * dp == (du << 4) && (extent & (extent - 1)) != 0 && (((first - p0) * step) & 15) == 0;
	return ramps ? (float(int(corner) - first) / 16.0f - 0.5f) : -65536.0f;
}

mat2 get_inverse(mat2 mat, float det)
{
	return mat2(mat[1][1], -mat[0][1], -mat[1][0], mat[0][0]) * (1 / det);
}

// Extrapolate triangle attributes from the first vertex along the given direction.
// dp_mat is derived from the input vertices, it is passed in to avoid recomputing.
void extrapolate_aa1_triangle_edge(inout ProcessedVertex v0, ProcessedVertex v1, ProcessedVertex v2, mat2 dp_mat, vec2 dp)
{
	// Get texture deltas
	#if VS_TME
		#if VS_FST
			mat2 dt = mat2(v1.ti.zw - v0.ti.zw, v2.ti.zw - v0.ti.zw);
		#else
			mat2 dt = mat2(v1.t.xy - v0.t.xy, v2.t.xy - v0.t.xy);
		#endif
	#endif

	// Get color delta if interpolating
	#if VS_IIP
		mat2x4 dc = mat2x4(v1.c - v0.c, v2.c - v0.c);
	#endif

	vec2 dz = vec2(v1.p.z - v0.p.z, v2.p.z - v0.p.z); // Z deltas

	vec2 df = vec2(v1.t.z - v0.t.z, v2.t.z - v0.t.z); // Fog deltas

	vec2 dq = vec2(v1.t.w - v0.t.w, v2.t.w - v0.t.w); // Q deltas

	// To prevent unstable extrapolation, do not extrapolate if the
	// minimum perpendicular length of the triangle is < 2 pixels.
	float dp_det = determinant(dp_mat); // Twice signed triangle area.
	float len0 = length(dp_mat[0]);
	float len1 = length(dp_mat[1]);
	float len2 = length(dp_mat[1] - dp_mat[0]);
	float min_perp_length = abs(dp_det) / max(max(len0, len1), len2);

	// Get the position -> barycentric weight matrix
	mat2 inv_dp_mat = get_inverse(dp_mat, dp_det);

	vec2 weights = min_perp_length < 2 ? vec2(0) : inv_dp_mat * dp;

	v0.p.xy += dp * PointSize; // Extrapolate position

	// Extrapolate texture coords
	#if VS_TME
		#if VS_FST
			v0.ti.zw += dt * weights;
			v0.ti.xy = v0.ti.zw * TextureScale;
		#else
			v0.t.xy += dt * weights;
			v0.ti.zw = v0.t.xy / TextureScale;
			v0.t.w += dot(dq, weights);
		#endif
	#endif

	// Extrapolate and clamp color
	#if VS_IIP
		v0.c += dc * weights;
		v0.c = clamp(v0.c, vec4(0), vec4(255));
	#endif

	v0.p.z += dot(dz, weights); // Extrapolate depth

	v0.t.z += dot(df, weights); // Extrapolate fog
}

void main()
{
	ProcessedVertex vtx;
	uint vid = uint(gl_VertexIndex);

#if VS_EXPAND == VS_EXPAND_POINT

	vtx = load_vertex(vid >> 2);

	vtx.p.x += ((vid & 1u) != 0u) ? PointSize.x : 0.0f;
	vtx.p.y += ((vid & 2u) != 0u) ? PointSize.y : 0.0f;

#elif (VS_EXPAND == VS_EXPAND_LINE) || (VS_EXPAND == VS_EXPAND_LINE_AA1)

	uint vid_base = vid >> 2;

	bool is_bottom = (vid & 2u) != 0u;
	bool is_right = (vid & 1u) != 0u;
	// Lines reach here as index pairs (a, a + 1) whatever the provoking vertex is; a provoking-first
	// device gets its flat colours fixed on the CPU, not its indices reordered.
	// vid_base counts from the draw's first vertex, BaseVertex is where that sits in the ring. No index
	// names the bottom corner of vertex 0 or the top corner of the last vertex, but a GPU that shades
	// every slot of the index range runs them, so neither read may leave the buffer: vertex 0 reads
	// itself (vid_base - 1 would wrap to 2^32 - 1 when BaseVertex is 0), and the host leaves one vertex
	// of ring slack after the draw for the last one.
	uint vid_other = is_bottom ? max(vid_base, 1u) - 1u : vid_base + 1u;

	vtx = load_vertex(vid_base);
	ProcessedVertex other = load_vertex(vid_other);

	// Use bottom minus top for delta regardless of which vertex we are expanding.
	vec2 line_delta = is_bottom ? (vtx.p.xy - other.p.xy) : (other.p.xy - vtx.p.xy);
	vec2 line_vector = normalize(line_delta / VertexScale);
	vec2 line_expand = vec2(line_vector.y, -line_vector.x);
#if VS_EXPAND == VS_EXPAND_LINE_AA1
	line_expand *= 2.0f * LineAA1Width;
#endif
	vec2 line_width = (line_expand * PointSize) / 2;
	vec2 offset = is_right ? line_width : -line_width;
	vtx.p.xy += offset;

#if VS_EXPAND == VS_EXPAND_LINE_AA1
	vsOut.inv_cov = is_right ? 1.0f : -1.0f;
#endif

	// Lines will be run as (0 1 2) (1 2 3)
	// This means that both triangles will have a point based off the top line point as their first point
	// So we don't have to do anything for !IIP

#elif VS_EXPAND == VS_EXPAND_SPRITE

	// Sprite points are always in pairs
	uint vid_base = vid >> 1;
	uint vid_lt = vid_base & ~1u;
	uint vid_rb = vid_base | 1u;

	ProcessedVertex lt = load_vertex(vid_lt);
	ProcessedVertex rb = load_vertex(vid_rb);
	vtx = rb;

	bool is_right = ((vid & 1u) != 0u);
	vtx.p.x = is_right ? lt.p.x : vtx.p.x;
	vtx.t.x = is_right ? lt.t.x : vtx.t.x;
	vtx.ti.xz = is_right ? lt.ti.xz : vtx.ti.xz;

	bool is_bottom = ((vid & 2u) != 0u);
	vtx.p.y = is_bottom ? lt.p.y : vtx.p.y;
	vtx.t.y = is_bottom ? lt.t.y : vtx.t.y;
	vtx.ti.yw = is_bottom ? lt.ti.yw : vtx.ti.yw;

	#if VS_SPRITE_RAMP
		// An FST sprite does not use ST, so it carries the ramp marks (sprite_ramp_mark, PS_SPRITE_RAMP).
		{
			RawVertex r_lt = vertex_buffer[BaseVertex + vid_lt];
			RawVertex r_rb = vertex_buffer[BaseVertex + vid_rb];
			uvec2 p_lt = uvec2(bitfieldExtract(r_lt.XY, 0, 16), bitfieldExtract(r_lt.XY, 16, 16));
			uvec2 p_rb = uvec2(bitfieldExtract(r_rb.XY, 0, 16), bitfieldExtract(r_rb.XY, 16, 16));
			uvec2 uv_lt = uvec2(bitfieldExtract(r_lt.UV, 0, 16), bitfieldExtract(r_lt.UV, 16, 16));
			uvec2 uv_rb = uvec2(bitfieldExtract(r_rb.UV, 0, 16), bitfieldExtract(r_rb.UV, 16, 16));
			vtx.t.x = sprite_ramp_mark(p_lt.x, p_rb.x, uv_lt.x, uv_rb.x, is_right ? p_lt.x : p_rb.x);
			vtx.t.y = sprite_ramp_mark(p_lt.y, p_rb.y, uv_lt.y, uv_rb.y, is_bottom ? p_lt.y : p_rb.y);
		}
	#endif

#elif VS_EXPAND == VS_EXPAND_TRIANGLE_AA1

	// Triangles with AA1 are expanded as follows:
	// - Vertices 0-2: Interior of triangle (1 triangle).
	// - Vertices 3-8: First edge expanded (2 triangles).
	// - Vertices 9-14: Second edge expanded (2 triangles).
	// - Vertices 15-20: Third edge expanded (2 triangles).
	// - Vertices 21-26: First corner cap (2 triangles).
	// - Vertices 27-32: Second corner cap (2 triangles).
	// - Vertices 33-38: Third corner cap (2 triangles).

	uint prim_id = vid / 39u;
	uint prim_offset = vid - 39u * prim_id; // range: 0-38
	bool interior = prim_offset < 3u;
	bool edge = 3u <= prim_offset && prim_offset < 21u;

	if (interior)
	{
		vtx = load_vertex(load_index(3u * prim_id + prim_offset));
		vsOut.inv_cov = 0.0f; // Full coverage
		vsOut.interior = 1u;
	}
	else if (edge)
	{
		// Vertex indices for this edge. We need all 3 for determining exterior/interior.
		uint prim_offset_edges = prim_offset - 3u; // range: 0-17
		uint i0 = prim_offset_edges / 6u;
		uint i1 = (i0 >= 2u) ? i0 - 2u : i0 + 1u;
		uint i2 = (i0 >= 1u) ? i0 - 1u : i0 + 2u;
		uint edge_offset = prim_offset_edges - 6u * i0; // range: 0-5

		// Note: order of top/bottom, inside/outside is arbitrary,
		// as long as it assembles into two triangles forming a quad.
		bool is_bottom = (2u <= edge_offset) && (edge_offset <= 4u);
		bool is_outside = (edge_offset & 1u) != 0u;

		vtx = load_vertex(load_index(3u * prim_id + (is_bottom ? i1 : i0)));
		ProcessedVertex other = load_vertex(load_index(3u * prim_id + (is_bottom ? i0 : i1)));
		ProcessedVertex opposite = load_vertex(load_index(3u * prim_id + i2));

		mat2 pos_deltas = get_xy_deltas_unscaled(vtx, other, opposite);

		vec2 expand_dir = is_outside ? get_aa1_triangle_expand_dir(vtx, other, opposite) : vec2(0);

		// Do actual extrapolation, or no-op if expand_dir == 0.
		extrapolate_aa1_triangle_edge(vtx, other, opposite, pos_deltas, expand_dir);

		vsOut.inv_cov = is_outside ? 1.0f : 0.0f; // No coverage on outside, otherwise full.

		vsOut.interior = 0u;
	}
	else // Corner cap
	{
		// Vertex indices for this cap. We need all 3 for determining exterior/interior.
		uint prim_offset_cap = prim_offset - 21u; // range: 0-8
		uint i0 = prim_offset_cap / 6u;
		uint i1 = (i0 >= 2u) ? i0 - 2u : i0 + 1u;
		uint i2 = (i0 >= 1u) ? i0 - 1u : i0 + 2u;
		uint cap_offset = prim_offset_cap - 6u * i0; // range: 0-5

		bool is_near_corner = cap_offset == 0u || cap_offset == 3u;
		bool is_far_corner = cap_offset == 2u || cap_offset == 5u;
		bool is_first_tri = cap_offset < 3u;

		// First triangle is on the side of vertex i1 and second is on the side of vertex i2.
		vtx = load_vertex(load_index(3u * prim_id + i0));
		ProcessedVertex other = load_vertex(load_index(3u * prim_id + (is_first_tri ? i1 : i2)));
		ProcessedVertex opposite = load_vertex(load_index(3u * prim_id + (is_first_tri ? i2 : i1)));

		mat2 pos_deltas = get_xy_deltas_unscaled(vtx, other, opposite);

		// Get the edge expansion directions of both incident edges.
		vec2 edge_expand_dir_0 = get_aa1_triangle_expand_dir(vtx, other, opposite);
		vec2 edge_expand_dir_1 = get_aa1_triangle_expand_dir(vtx, opposite, other);

		// Check if the corner is already filled by the expanded edges.
		// This happens if the expand directions are the same.
		// If so we output a degenerate triangle at this corner.
		bool corner_filled = all(equal(edge_expand_dir_0, edge_expand_dir_1));

		// Nothing if corner is filled, otherwise opposite to the bisector of the corner angle.
		vec2 far_corner_dir = corner_filled ? vec2(0) : -normalize((pos_deltas[0] + pos_deltas[1]) / 2);

		// Determine the expand direction.
		vec2 expand_dir = is_near_corner ? vec2(0) :       // No extrapolation
		                  is_far_corner ? far_corner_dir : // Opposite to the angle bisector of corner
		                  edge_expand_dir_0;               // Standard AA1 edge expansion

		// Do the actual extrapolation (no-op if expand_dir == 0).
		extrapolate_aa1_triangle_edge(vtx, other, opposite, pos_deltas, expand_dir);

		vsOut.inv_cov = is_near_corner ? 0.0f : 1.0f; // Full coverage at near corner, otherwise none.
	
		vsOut.interior = 0u;

		#if !VS_IIP
			// Get the provoking vertex color (last vertex in VK)
			vtx.c = i0 == 2 ? vtx.c : (i1 == 2 ? other.c : opposite.c);
		#endif
	}

#endif

	gl_Position = vtx.p;
#if GPU_PROFILE_MALI
	// Mali EQUAL_WZ_CORRUPTS_DEPTH nudge (VS_EXPAND path); see the direct path above.
	if (gl_Position.z == gl_Position.w) gl_Position.z *= 0.999999f;
#endif
	vsOut.t = vtx.t;
	vsOut.ti = vtx.ti;
	vsOut.c = vtx.c;
}

#endif // VS_EXPAND

#endif // VERTEX_SHADER

#ifdef FRAGMENT_SHADER

#if defined(HALF_RTZ) && HALF_RTZ
// 16-bit float arithmetic rounds toward zero (SPV_KHR_float_controls RoundingModeRTZ, width 16; the driver runs
// the mediump colour maths at 16 bits). Then trunc(fma(a, b, c)) of the PS2's 8-bit colour values is exactly the
// 32-bit result: the rounded sum never passes the integer below it, nor, for a negative sum, the one above.
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4468], 4463, 16);
#endif

#if (defined(HALF_COLOR) && HALF_COLOR >= 3) || (defined(HALF_RTZ) && HALF_RTZ && defined(HALF_COLOR) && HALF_COLOR >= 2)
// Round-toward-zero 16-bit maths (HALF_RTZ): exact in one fused step. Level 3 without it: one off at times (measuring only).
HCOL vec4 trunc_fma(HCOL vec4 a, HCOL vec4 b, HCOL vec4 c) { return trunc(fma(a, b, c)); }
HCOL vec3 trunc_fma(HCOL vec3 a, HCOL vec3 b, HCOL vec3 c) { return trunc(fma(a, b, c)); }
HCOL float trunc_fma(HCOL float a, HCOL float b, HCOL float c) { return trunc(fma(a, b, c)); }
#elif defined(HALF_COLOR) && HALF_COLOR >= 2 && !(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW)
// floor(a * b + c) exactly as at 32 bits for the PS2's 8-bit colour values: the 16-bit sum may round across an
// integer; fma(a, b, c - r) is the small residual, exact at 16 bits, and its floor moves r back onto the integer.
// Equal to the 32-bit trunc for sums >= 0 and, after the 0..255 clamp, for negative ones (not for colclip wrap).
HCOL vec4 trunc_fma(HCOL vec4 a, HCOL vec4 b, HCOL vec4 c)
{
	HCOL vec4 r = trunc(fma(a, b, c));
	return r + floor(fma(a, b, c - r));
}
HCOL vec3 trunc_fma(HCOL vec3 a, HCOL vec3 b, HCOL vec3 c)
{
	HCOL vec3 r = trunc(fma(a, b, c));
	return r + floor(fma(a, b, c - r));
}
HCOL float trunc_fma(HCOL float a, HCOL float b, HCOL float c)
{
	HCOL float r = trunc(fma(a, b, c));
	return r + floor(fma(a, b, c - r));
}
#else
vec4 trunc_fma(vec4 a, vec4 b, vec4 c) { return trunc(a * b + c); }
vec3 trunc_fma(vec3 a, vec3 b, vec3 c) { return trunc(a * b + c); }
float trunc_fma(float a, float b, float c) { return trunc(a * b + c); }
#endif

#if HCOL_ON
// An 8-bit unorm channel read at 16 bits back to its integer 0..255: k/255 * 255 + 0.5 truncates to k exactly whether
// the channel reached 16 bits rounded to nearest (the texture or tile unit) or toward zero (the shader's own conversion
// under RTZ), and under either rounding of the fma: checked for all 256 in all four cases (any offset 0.125..0.875 is). The 16-bit forms below start from that integer: each constant and offset was
// checked against the 32-bit expression for all 256 inputs, under both round-toward-zero and the exact floor.
#define U8_OF(x) trunc(fma(x, 255.0f, 0.5f))
// U8_OF(TA.x), worked out once per draw by the CPU (16-bit float in GsAref16's high half; exact, 0..255).
#define GS_TA0_BYTE unpackHalf2x16(floatBitsToUint(GsAref16)).y
#define U8_OF4(x) trunc(fma(x, vec4(255.0f), vec4(0.5f)))
#endif

#define FMT_32 0
#define FMT_24 1
#define FMT_16 2

#define SHUFFLE_READ  1
#define SHUFFLE_WRITE 2
#define SHUFFLE_READWRITE 3

#ifndef VS_TME
#define VS_TME 1
#define VS_FST 1
#endif

#ifndef GS_IIP
#define GS_IIP 0
#define GS_PRIM 3
#define GS_POINT 0
#define GS_LINE 0
#endif

#ifndef ZTST_GEQUAL
#define ZTST_GEQUAL 2
#define ZTST_GREATER 3
#endif

#ifndef AFAIL_KEEP
#define AFAIL_KEEP 0
#define AFAIL_FB_ONLY 1
#define AFAIL_ZB_ONLY 2
#define AFAIL_RGB_ONLY 3
#define AFAIL_RGB_ONLY_DSB 4
#define AFAIL_FB_ONLY_TILE_Z 6
#define AFAIL_RGB_ONLY_TILE_Z 7
// A failing alpha test gives back the depth the pixel had, read from tile memory.
#define AFAIL_KEEPS_DS (PS_AFAIL == AFAIL_FB_ONLY_TILE_Z || PS_AFAIL == AFAIL_RGB_ONLY_TILE_Z)
#define AFAIL_RGB_ONLY_SW_Z 5
#endif

#ifndef PS_ATST_NONE
#define PS_ATST_NONE 0
#define PS_ATST_LEQUAL 1
#define PS_ATST_GEQUAL 2
#define PS_ATST_EQUAL 3
#define PS_ATST_NOTEQUAL 4
#endif

#ifndef PS_AA1_NONE
#define PS_AA1_NONE 0
#define PS_AA1_LINE 1
#define PS_AA1_TRIANGLE 2
#define PS_AA1_TRIANGLE_SW_Z 3
#endif

#ifndef PS_ROV_DEPTH_NONE
#define PS_ROV_DEPTH_NONE 0
#define PS_ROV_DEPTH_READ_WRITE 1
#define PS_ROV_DEPTH_READ_ONLY 2
#endif

#ifndef PS_FST
#define PS_FST 0
#define PS_WMS 0
#define PS_WMT 0
#define PS_ADJS 0
#define PS_ADJT 0
#define PS_FMT FMT_32
#define PS_AEM 0
#define PS_TFX 0
#define PS_TCC 1
#define PS_ATST 1
#define PS_AFAIL 0
#define PS_FOG 0
#define PS_BLEND_HW 0
#define PS_A_MASKED 0
#define PS_FBA 0
#define PS_FBMASK 0
#define PS_QUANTIZE_COLOR 0
#define PS_SUBSTITUTE_ALPHA 0
#define PS_LTF 1
#define PS_TCOFFSETHACK 0
#define PS_SHUFFLE 0
#define PS_SHUFFLE_SAME 0
#define PS_PROCESS_BA 0
#define PS_PROCESS_RG 0
#define PS_SHUFFLE_ACROSS 0
#define PS_WRITE_RG 0
#define PS_READ16_SRC 0
#define PS_DST_FMT 0
#define PS_DEPTH_FMT 0
#define PS_PAL_FMT 0
#define PS_CHANNEL_FETCH 0
#define PS_TALES_OF_ABYSS_HLE 0
#define PS_URBAN_CHAOS_HLE 0
#define PS_COLCLIP_HW 0
#define PS_COLCLIP 0
#define PS_BLEND_A 0
#define PS_BLEND_B 0
#define PS_BLEND_C 0
#define PS_BLEND_D 0
#define PS_FIXED_ONE_A 0
#define PS_PABE 0
#define PS_DITHER 0
#define PS_DITHER_ADJUST 0
#define PS_ZCLAMP 0
#define PS_ZFLOOR 0
#define PS_SCANMSK 0
#define PS_AUTOMATIC_LOD 0
#define PS_MANUAL_LOD 0
#define PS_TEX_IS_FB 0
#define PS_NO_COLOR 0
#define PS_NO_COLOR1 0
#define PS_DATE 0
#define PS_TEX_IS_FB 0
#define PS_ROV_COLOR 0
#define PS_ROV_DEPTH 0
#define PS_STENCIL_COUNTER 0
#endif

// The texture is the pass's own depth at this pixel, taken from tile memory (GSDeviceVK::DrawReadsPassDepth).
#ifndef PS_TEX_IS_DS
#define PS_TEX_IS_DS 0
#define PS_ALPHA_ONLY 0
#define PS_PAL_FORMULA 0
#define PS_COUNT_DOWN 0
#endif
#ifndef DEPTH_INPUT_INDEX
#define DEPTH_INPUT_INDEX 0
#endif

#define SW_BLEND (PS_BLEND_A || PS_BLEND_B || PS_BLEND_D)
#define SW_BLEND_NEEDS_RT (SW_BLEND && (PS_BLEND_A == 1 || PS_BLEND_B == 1 || PS_BLEND_C == 1 || PS_BLEND_D == 1))
#define SW_AD_TO_HW (PS_BLEND_C == 1 && PS_A_MASKED)

// The +1024 colour domain (HALF_D1024, 0 = off): from the texture function to the output every colour is held as
// value + 1024. From 1024 to 2047 a 16-bit float steps by exactly 1, so a fused multiply-add rounded toward zero there
// IS the GS's integer floor: the modulate (C * T) >> 7 and the blend Cd + ((Cs - Cd) * A >> 7) lose their trunc, the
// in-tile read becomes one fma (* 255.375 + 1024: within [k, k + 0.62] for the read k / 255), the difference of two
// colours drops the offset by itself, a negative blend lands below 1024 and the clamp takes it to 0 as before, and
// the output's / 255 takes the offset off inside the same fma. Only the plain shape of the heaviest draws: modulate,
// no fog / dither / mask / wrap, blend none or Cd + (Cs - Cd) * As|Af.
#if HCOL_ON && defined(HALF_GS) && HALF_GS && defined(HALF_RTZ) && HALF_RTZ && !(defined(HALF_D1024) && HALF_D1024 == 0) && \
	PS_TFX == 0 && PS_TCC == 1 && PS_FOG == 0 && PS_DITHER == 0 && PS_FBMASK == 0 && PS_DST_FMT == FMT_32 && \
	PS_FBA == 0 && PS_DATE == 0 && PS_SHUFFLE == 0 && PS_AA1 == 0 && !(defined(PS_FIXED_ONE_A) && PS_FIXED_ONE_A) && \
	!(defined(PS_AF_IN_SRC1) && PS_AF_IN_SRC1) && !(defined(PS_BLEND_FACTOR_IN_ALPHA) && PS_BLEND_FACTOR_IN_ALPHA) && \
	(PS_AFAIL == AFAIL_KEEP || AFAIL_KEEPS_DS) && !(defined(PS_QUANTIZE_COLOR) && PS_QUANTIZE_COLOR) && !(defined(PS_SUBSTITUTE_ALPHA) && PS_SUBSTITUTE_ALPHA) && !(defined(PS_ROV_COLOR) && PS_ROV_COLOR) && \
	!(defined(PS_STENCIL_COUNTER) && PS_STENCIL_COUNTER) && !(defined(PS_COLCLIP) && PS_COLCLIP) && !(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW) && !(defined(PS_BLEND_MIX) && PS_BLEND_MIX) && \
	!(defined(PS_BLEND_HW) && PS_BLEND_HW) && !(defined(PS_PABE) && PS_PABE) && !(defined(PS_NO_COLOR) && PS_NO_COLOR) && !SW_AD_TO_HW && \
	(!SW_BLEND || (PS_BLEND_A == 0 && PS_BLEND_B == 1 && PS_BLEND_C != 1 && PS_BLEND_D == 1)) && \
	!(defined(HALF_D1024) && HALF_D1024 == 2 && !SW_BLEND) // 2: blended draws only
	#define GS_D1024 1
#else
	#define GS_D1024 0
#endif
// Blend mix's 0..255 clamp as the output's saturate (exact): clamp(x / 255, 0, 1) is min(max(x, 0), 255) / 255 for
// every x (the blend value and its / 255 are the same operations as before). Saves a min per channel. (Folding the
// / 255 into the blend fma changed its rounding: device 0.1% px of a frame by 1-2, 2026-12-21.)
#if HCOL_ON && SW_BLEND && defined(PS_BLEND_MIX) && PS_BLEND_MIX > 0 && !(defined(PS_BLEND_HW) && PS_BLEND_HW) && \
	PS_BLEND_A != PS_BLEND_B && PS_DITHER == 0 && PS_FBMASK == 0 && PS_DST_FMT != FMT_16 && PS_DATE == 0 && PS_SHUFFLE == 0 && \
	!(defined(PS_COLCLIP) && PS_COLCLIP) && !(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW) && !(defined(PS_QUANTIZE_COLOR) && PS_QUANTIZE_COLOR) && !(defined(PS_SUBSTITUTE_ALPHA) && PS_SUBSTITUTE_ALPHA) && !(defined(PS_ROV_COLOR) && PS_ROV_COLOR) && !(defined(PS_NO_COLOR) && PS_NO_COLOR) && !(defined(PS_STENCIL_COUNTER) && PS_STENCIL_COUNTER) && !(defined(PS_PABE) && PS_PABE) && !(defined(HALF_MIXNORM) && HALF_MIXNORM == 0)
	#define GS_MIXNORM 1
#else
	#define GS_MIXNORM 0
#endif
#if defined(HALF_MIX127) && HALF_MIX127
	#define GS_MIX_BIAS (127.0f / 256.0f)
#else
	#define GS_MIX_BIAS (124.0f / 256.0f)
#endif
// A plain 16-bit shuffle (exact, 2026-12-21): the 16-bit pixel (lo, hi bytes) unpacked to 5-5-5-1, passed through
// unchanged (decal, no blend / fog / test / mask) and packed back gives back lo and the low 7 bits of hi; only bit 15
// is new (the alpha the unpack made from TA / AEM). So the pack is written from the bytes directly: the same values
// to the bit, without the shift-and-mask round trip. The channels the pack does not write keep the unpacked values.
#if PS_SHUFFLE && !PS_READ16_SRC && !PS_SHUFFLE_SAME && !(PS_PROCESS_BA == SHUFFLE_READWRITE && PS_PROCESS_RG == SHUFFLE_READWRITE) && \
	PS_TFX == 1 && PS_TCC == 1 && PS_FOG == 0 && !SW_BLEND && PS_DITHER == 0 && PS_FBMASK == 0 && PS_DST_FMT != FMT_16 && \
	PS_FBA == 0 && PS_DATE == 0 && PS_ATST == PS_ATST_NONE && PS_AA1 == 0 && PS_CHANNEL_FETCH == 0 && \
	!(defined(PS_FIXED_ONE_A) && PS_FIXED_ONE_A) && !(defined(PS_BLEND_HW) && PS_BLEND_HW) && !(defined(PS_BLEND_MIX) && PS_BLEND_MIX) && !(defined(PS_COLCLIP) && PS_COLCLIP) && !(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW) && !(defined(PS_QUANTIZE_COLOR) && PS_QUANTIZE_COLOR) && !(defined(PS_SUBSTITUTE_ALPHA) && PS_SUBSTITUTE_ALPHA) && !(defined(PS_ROV_COLOR) && PS_ROV_COLOR) && !(defined(PS_STENCIL_COUNTER) && PS_STENCIL_COUNTER) && !(defined(PS_AF_IN_SRC1) && PS_AF_IN_SRC1) && !(defined(PS_BLEND_FACTOR_IN_ALPHA) && PS_BLEND_FACTOR_IN_ALPHA) && \
	(!(PS_PROCESS_BA & SHUFFLE_READ) || PS_NO_COLOR1) && !(defined(HALF_SHUF16) && HALF_SHUF16 == 0)
	#define GS_SHUF16 1
#else
	#define GS_SHUF16 0
#endif
// The alpha test as one 16-bit discard: the alpha is whole (+1024), so a >= AREF is a >= ceil(AREF) and a <= AREF is
// a <= floor(AREF); the CPU packs 1024 + those as two 16-bit floats in GsCoord1.w, and "discard if a < t" becomes the
// GPU's own compare-and-discard on 16-bit halves (no widen, no compare, no not).
#if GS_D1024 && PS_AFAIL == AFAIL_KEEP && (PS_ATST == PS_ATST_GEQUAL || PS_ATST == PS_ATST_LEQUAL)
	#define GS_ATST16 1
#else
	#define GS_ATST16 0
#endif
#define AFAIL_NEEDS_RT (PS_AFAIL == AFAIL_ZB_ONLY || PS_AFAIL == AFAIL_RGB_ONLY || PS_AFAIL == AFAIL_RGB_ONLY_SW_Z)
#define AFAIL_NEEDS_DEPTH (PS_AFAIL == AFAIL_FB_ONLY || PS_AFAIL == AFAIL_RGB_ONLY_SW_Z)
#define ZTST_NEEDS_DEPTH (PS_ZTST == ZTST_GEQUAL || PS_ZTST == ZTST_GREATER)
#define AA1_NEEDS_DEPTH (PS_AA1 == PS_AA1_TRIANGLE_SW_Z)

#define PS_FEEDBACK_LOOP_IS_NEEDED_RT (PS_TEX_IS_FB == 1 || AFAIL_NEEDS_RT || PS_FBMASK || SW_BLEND_NEEDS_RT || SW_AD_TO_HW || (PS_DATE >= 5))
#define PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH (AFAIL_NEEDS_DEPTH || ZTST_NEEDS_DEPTH || AA1_NEEDS_DEPTH)
#define ZWRITE (PS_ZCLAMP || PS_ZFLOOR || AFAIL_KEEPS_DS || PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH)

#define PS_RETURN_COLOR_ROV (!PS_NO_COLOR && PS_ROV_COLOR)
#define PS_RETURN_COLOR (!PS_NO_COLOR && !PS_ROV_COLOR)
#define PS_RETURN_DEPTH_ROV (PS_ROV_DEPTH == PS_ROV_DEPTH_READ_WRITE)
#define PS_RETURN_DEPTH (ZWRITE && !PS_ROV_DEPTH)
#define PS_ROV_EARLYDEPTHSTENCIL (PS_ROV_COLOR && !PS_ROV_DEPTH && !ZWRITE)

#define NEEDS_TEX (PS_TFX != 4)

layout(std140, set = 0, binding = 1) uniform cb1
{
	vec3 FogColor;
	// A byte on the 16-bit grid (HalfGridAref): loaded at 16 bits under 16-bit colour, so the alpha test compares 16 to 16.
	HCOL float AREF;
	vec4 WH;
	vec2 TA;
	float MaxDepthPS;
	float Af;
	uvec4 FbMask;
	vec4 HalfTexel;
	vec4 MinMax;
	vec4 LODParams;
	vec4 STRange;
	ivec4 ChannelShuffle;
	vec2 ChannelShuffleOffset;
	vec2 TC_OffsetHack;
	vec2 STScale;
	mat4 DitherMatrix;
	float ScaledScaleFactor;
	float RcpScaleFactor;
	float RtScaleFactor; // the render target's scale; ScaledScaleFactor is the texture's
	float GsAref16; // AREF as a 16-bit float in the low half (GSDeviceVK fills it)
	float LineCovScale;
	uint SubstituteAlphaKeep;
	uint SubstituteAlphaValue;
	uint DitherPhase;
	vec4 NativeTexelGrid;
	vec4 GsCoord0; // GS_COORD16 per-draw constants (GSDevice.h PSConstantBuffer)
	vec4 GsCoord1;
};

layout(location = 0) in VSOutput
{
	vec4 t;
	vec4 ti;
	#if PS_IIP != 0
		vec4 c;
	#else
		flat HCOLV vec4 c;
	#endif
	float inv_cov; // We use the inverse to make it simpler to interpolate.
	flat uint interior; // 1 for triangle interior; 0 for edge;
} vsIn;

// The output at 16 bits with HALF_OUT (default). Measured 2026-12-18 under RTZ (since off by default): a 16-bit
// C / 255 rounded toward zero moved pixels by 1-3 under blending; HALF_OUT 0 keeps it 32-bit.
// Under RTZ the 16-bit C / 255 is rounded down on its way out (device: 45k px of a frame lower by 1-3): 32-bit there.
// Without hardware blending (PS_HALF_OUT_NB) the 16-bit output is fine under RTZ: malisx2 writes every 16-bit value as
// the nearest byte (f16probe 2026-12-18), so a whole C / 255 lands on C; the 1-3 moves came from the blender.
#ifndef PS_HALF_OUT_NB
	#define PS_HALF_OUT_NB 0
#endif
#if HCOL_ON && defined(HALF_OUT) && HALF_OUT && (!(defined(HALF_RTZ) && HALF_RTZ) || PS_HALF_OUT_NB) && \
	!(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW) && PS_DATE != 1 && PS_DATE != 2
	#define HOUT mediump
	#define HOUT_P mediump
#else
	#define HOUT
	// A 32-bit output fed to the blender: the 16-bit whole colour divided at 32 bits, so the blender gets the exact
	// k / 255 (at 16 bits under RTZ it is a hair lower and the blender's rounding goes down on its .5 cases: device
	// fp16ab7 2026-12-18, 10-17k px of a frame lower by 1-2).
	#define HOUT_P highp
#endif
#if PS_RETURN_COLOR
	#if !PS_NO_COLOR1
		layout(location = 0, index = 0) out HOUT vec4 o_col0;
		layout(location = 0, index = 1) out HOUT vec4 o_col1;
	#elif !PS_NO_COLOR
		layout(location = 0) out HOUT vec4 o_col0;
	#endif
#elif PS_RETURN_COLOR_ROV
	vec4 o_col0;
#endif

#if PS_ROV_COLOR
	layout(set = 1, binding = 5, rgba8) uniform restrict coherent image2D RtImageRov;
	vec4 rov_rt_value;
	vec4 sample_from_rt() { return rov_rt_value; }
#endif

#if PS_ROV_DEPTH
	layout(set = 1, binding = 6, r32f) uniform restrict coherent image2D DepthImageRov;
	float rov_depth_value;
	float sample_from_depth() { return rov_depth_value; }
#endif

// The GS scheme (PS_HALF_INT without the 2-read hardware filter): every texel is a byte, so it is read at 16 bits and
// made the integer there (U8_OF4: a 16-bit k / 255 is within 1/8 of k after * 255, which + 0.5 and trunc land on k).
// Shuffles and channel reads keep 32: they take bits out of the value with their own conversions.
#if HCOL_ON && defined(PS_HALF_INT) && PS_HALF_INT && !(PS_LTF && PS_HALF_LTF2) && !PS_SHUFFLE && !PS_CHANNEL && \
	!PS_DEPTH_FMT && !PS_TEX_IS_FB && !(defined(HALF_TEXREAD) && HALF_TEXREAD == 0)
	#define TEXP mediump
#else
	#define TEXP
#endif
#if NEEDS_TEX
layout(set = 1, binding = 0) uniform TEXP sampler2D Texture;
layout(set = 1, binding = 1) uniform sampler2D Palette; // the second texture under PS_PAIR
#if PS_PAIR
HCOL vec4 ps_color_pair(); // ps_color() of the second texture: a copy made by GSDeviceVK::GeneratePairSource
#endif
#endif

#if PS_FEEDBACK_LOOP_IS_NEEDED_RT || PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH
	#if defined(DISABLE_TEXTURE_BARRIER) || defined(HAS_FEEDBACK_LOOP_LAYOUT)
		#if (PS_FEEDBACK_LOOP_IS_NEEDED_RT && !PS_ROV_COLOR)
			layout(set = 1, binding = 2) uniform texture2D RtSampler;
			vec4 sample_from_rt() { return texelFetch(RtSampler, ivec2(gl_FragCoord.xy), 0); }
		#endif
		#if (PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH && !PS_ROV_DEPTH)
			layout(set = 1, binding = 4) uniform texture2D DepthSampler;
			float sample_from_depth() { return texelFetch(DepthSampler, ivec2(gl_FragCoord.xy), 0).r; }
		#endif
	#else
		// The in-tile colour read at 16 bits under 16-bit colour (an 8-bit target: the colclip target is 16-bit and keeps
		// 32). Every user turns it back into the whole byte (U8_OF4 or a compare against a byte boundary), which a
		// 16-bit k / 255 still gives exactly; read at 32 it costs a load twice as wide and a conversion per channel.
		#if HCOL_ON && !(defined(PS_COLCLIP_HW) && PS_COLCLIP_HW) && !(defined(HALF_RTREAD) && HALF_RTREAD == 0)
			#define RTP mediump
		#else
			#define RTP
		#endif
		// Must consider each case separately since the input attachment indices must be consecutive.
		#if (PS_FEEDBACK_LOOP_IS_NEEDED_RT && !PS_ROV_COLOR) && (PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH && !PS_ROV_DEPTH)
			layout(input_attachment_index = 0, set = 1, binding = 2) uniform RTP subpassInput RtSampler;
			layout(input_attachment_index = 1, set = 1, binding = 4) uniform subpassInput DepthSampler;
			#if defined(MEAS_NORTREAD) && MEAS_NORTREAD
			RTP vec4 sample_from_rt() { return vec4(0.5f); } // measuring only (wrong picture): the cost of the in-tile read
			#else
			RTP vec4 sample_from_rt() { return subpassLoad(RtSampler); }
			#endif
			float sample_from_depth() { return subpassLoad(DepthSampler).r; }
		#elif (PS_FEEDBACK_LOOP_IS_NEEDED_RT && !PS_ROV_COLOR)
			layout(input_attachment_index = 0, set = 1, binding = 2) uniform RTP subpassInput RtSampler;
			#if defined(MEAS_NORTREAD) && MEAS_NORTREAD
			RTP vec4 sample_from_rt() { return vec4(0.5f); } // measuring only (wrong picture): the cost of the in-tile read
			#else
			RTP vec4 sample_from_rt() { return subpassLoad(RtSampler); }
			#endif
		#elif (PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH && !PS_ROV_DEPTH)
			layout(input_attachment_index = DEPTH_INPUT_INDEX, set = 1, binding = 4) uniform subpassInput DepthSampler;
			float sample_from_depth() { return subpassLoad(DepthSampler).r; }
		#endif
	#endif
#endif

#if PS_TEX_IS_DS || AFAIL_KEEPS_DS
layout(input_attachment_index = DEPTH_INPUT_INDEX, set = 1, binding = 4) uniform subpassInput DepthSampler;
float sample_from_depth() { return subpassLoad(DepthSampler).r; }
#endif

#if PS_DATE > 0
layout(set = 1, binding = 3) uniform texture2D PrimMinTexture;
#endif

#if ZWRITE && !PS_FEEDBACK_LOOP_IS_NEEDED_DEPTH
// The depth written is never above gl_FragCoord.z, so the depth test may run before the
// shader and again after it. The Z floor, floor(z * 2^32) * 2^-32, is exact in float32:
// both multiplies only change the exponent (z * 2^32 is at most 2^32, and the floored
// value is 0 or at least 1, so neither product leaves the normal range), and floor
// returns a representable integer no greater than its argument. The Z clamp is a min().
// The PS2 depth tests are GEQUAL and GREATER, under which a lower depth never turns a
// failing fragment into a passing one.
layout(depth_less) out float gl_FragDepth;
#endif

#if NEEDS_TEX

#if (PS_AUTOMATIC_LOD != 1) && (PS_MANUAL_LOD == 1)
float manual_lod(float uv_w)
{
	// FIXME add LOD: K - ( LOG2(Q) * (1 << L))
	float K = LODParams.x;
	float L = LODParams.y;
	float bias = LODParams.z;
	float max_lod = LODParams.w;

	float gs_lod = K - log2(abs(uv_w)) * L;
	// FIXME max useful ?
	//return max(min(gs_lod, max_lod) - bias, 0.0f);
	return min(gs_lod, max_lod) - bias;
}
#endif

#if PS_ANISOTROPIC_FILTERING > 1
vec4 sample_c_af(vec2 uv, float uv_w)
{
	// HW sampler will reject bad UVs, match that here.
	uv = (any(isnan(uv)) || any(isinf(uv))) ? vec2(0.0f, 0.0f) : uv;

	// Large floating point values risk NaN/Inf values.
	// Above this value floats lose decimal precision, so seems a resonable limit for UVs.
	uv = clamp(uv, -8388608.0f, 8388608.0f);

	// Below taken from https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm#7.18.11%20LOD%20Calculations
	// And https://registry.khronos.org/OpenGL/extensions/EXT/EXT_texture_filter_anisotropic.txt
	// With guidance from https://pema.dev/2025/05/09/mipmaps-too-much-detail/ 
#if DRIVER_NO_IMAGE_QUERY
	// For drivers that can't use textureSize(): WH.zw is the TEX0 size at this scale, and the bound texture
	// differs from it by the factors sample_c() maps uv with.
	vec2 sz = WH.zw;
	#if PS_ADJS
		sz.x /= STRange.z;
	#else
		sz.x /= STScale.x;
	#endif
	#if PS_ADJT
		sz.y /= STRange.w;
	#else
		sz.y /= STScale.y;
	#endif
#else
	vec2 sz = textureSize(Texture, 0);
#endif
	vec2 dX = dFdx(uv) * sz;
	vec2 dY = dFdy(uv) * sz;

	float length_x = length(dX);
	float length_y = length(dY);

	// Calculate Ellipse Transform
	bool d_zero = length_x < 0.001f || length_y < 0.001f;
	float f = (dX.x * dY.y - dX.y * dY.x);
	bool d_par = f < 0.001f;
	bool d_per = dot(dX, dY) < 0.001f;
	bool d_inf_nan = any(isinf(dX)) || any(isinf(dY)) || any(isnan(dX)) || any(isnan(dY));

	if (!(d_zero || d_par || d_per || d_inf_nan))
	{
		float A = dX.y * dX.y + dY.y * dY.y;
		float B = -2 * (dX.x * dX.y + dY.x * dY.y);
		float C = dX.x * dX.x + dY.x * dY.x;
		float f = (dX.x * dY.y - dY.x * dX.y);
		float F = f * f;

		float p = A - C;
		float q = A + C;
		float t = sqrt(p * p + B * B);

		float signB = sign(B);
		float denom_plus  = t * (q + t);
		float denom_minus = t * (q - t);

		float sqrtA = sqrt(F * (t + p));
		float sqrtB = sqrt(F * (t - p));

		float inv_sqrt_denom_plus  = inversesqrt(denom_plus);
		float inv_sqrt_denom_minus = inversesqrt(denom_minus);

		vec2 new_dX = vec2(
			sqrtA * inv_sqrt_denom_plus,
			sqrtB * inv_sqrt_denom_plus * signB
		);

		vec2 new_dY = vec2(
			sqrtB * inv_sqrt_denom_minus * -signB,
			sqrtA * inv_sqrt_denom_minus
		);

		d_inf_nan = any(isinf(new_dX)) || any(isinf(new_dY)) || any(isnan(new_dX)) || any(isnan(new_dY));
		if (!d_inf_nan)
		{
			dX = new_dX;
			dY = new_dY;
			length_x = length(dX);
			length_y = length(dY);
		}
	}

	// Compute AF values
	bool is_major_x = length_x > length_y;
	float length_major = is_major_x ? length_x : length_y;
	float length_minor = is_major_x ? length_y : length_x;

	float aniso_ratio;
	float length_lod;
	vec2 aniso_line;
	if (length_major <= 1.0f)
	{
		// A zero length_major would result in NaN Lod and break sampling.
		// A small length_major would result in aniso_ratio getting clamped to 1.
		// Perform isotropic filtering instead.
		aniso_ratio = 1.0f;
		length_lod = length_major;
		aniso_line = vec2(0.0f, 0.0f);
	}
	else
	{
		vec2 aniso_line_dir = is_major_x ? dX : dY;

		aniso_ratio = min(length_major / length_minor, PS_ANISOTROPIC_FILTERING);
		length_lod = length_major / aniso_ratio;

		// clamp to top Lod
		if (length_lod < 1.0f)
			aniso_ratio = max(1.0f, aniso_ratio * length_lod);

		aniso_ratio = round(aniso_ratio);

		aniso_line = aniso_line_dir * 0.5f * (1.0f / sz);
	}

#if PS_AUTOMATIC_LOD == 1
	float lod = log2(length_lod);
#elif PS_MANUAL_LOD == 1
	float lod = manual_lod(uv_w);
#else
	float lod = 0.0f; // No Lod
#endif

	vec4 colour;
	if (aniso_ratio == 1.0f)
		colour = textureLod(Texture, uv, lod);
	else
	{
		vec4 num = vec4(0.0f, 0.0f, 0.0f, 0.0f);
		vec2 segment = (2.0f * aniso_line) / aniso_ratio;
		for (int i = 0; i < aniso_ratio; i++)
		{
			vec2 d = -aniso_line + (0.5f + i) * segment;	
			vec2 uv_sample = uv + d;
			vec4 sample_colour = textureLod(Texture, uv_sample, lod);
			num += sample_colour;
		}

		colour = num / aniso_ratio;
	}
	return colour;
}
#endif

TEXP vec4 sample_c(vec2 uv)
{
#if PS_TEX_IS_FB
	return sample_from_rt();
#elif PS_REGION_RECT
	return texelFetch(Texture, ivec2(uv), 0);
#else

#if !PS_ADJS && !PS_ADJT
	uv *= STScale;
#else
	#if PS_ADJS
		uv.x = (uv.x - STRange.x) * STRange.z;
	#else
		uv.x = uv.x * STScale.x;
	#endif
	#if PS_ADJT
		uv.y = (uv.y - STRange.y) * STRange.w;
	#else
		uv.y = uv.y * STScale.y;
	#endif
#endif

#if PS_ANISOTROPIC_FILTERING > 1
	return sample_c_af(uv, vsIn.t.w);
#elif PS_AUTOMATIC_LOD == 1
	return texture(Texture, uv);
#elif PS_MANUAL_LOD == 1
	return textureLod(Texture, uv, manual_lod(vsIn.t.w));
#else
	return textureLod(Texture, uv, 0); // No lod
#endif
#endif
}

// sample_c for a coordinate already times STScale (GS_COORD16 folds it into its per-draw constants).
TEXP vec4 sample_c_scaled(vec2 uv)
{
#if PS_TEX_IS_FB || PS_ADJS || PS_ADJT
	return sample_c(uv / STScale); // not reached: GS_COORD16 is off for these
#elif PS_ANISOTROPIC_FILTERING > 1
	return sample_c_af(uv, vsIn.t.w);
#elif PS_AUTOMATIC_LOD == 1
	return texture(Texture, uv);
#elif PS_MANUAL_LOD == 1
	return textureLod(Texture, uv, manual_lod(vsIn.t.w));
#else
	return textureLod(Texture, uv, 0);
#endif
}

vec4 sample_p(uint idx)
{
	return texelFetch(Palette, ivec2(int(idx), 0), 0);
}

vec4 sample_p_norm(float u)
{
	return sample_p(uint(u * 255.5f));
}

vec4 clamp_wrap_uv(vec4 uv)
{
	vec4 tex_size = WH.xyxy;

	#if PS_WMS == PS_WMT
	{
		#if PS_REGION_RECT == 1 && PS_WMS == 0
		{
			uv = fract(uv);
		}
		#elif PS_REGION_RECT == 1 && PS_WMS == 1
		{
			uv = clamp(uv, vec4(0.0f), vec4(1.0f));
		}
		#elif PS_WMS == 2
		{
			uv = clamp(uv, MinMax.xyxy, MinMax.zwzw);
		}
		#elif PS_WMS == 3
		{
			#if PS_FST == 0
			// wrap negative uv coords to avoid an off by one error that shifted
			// textures. Fixes Xenosaga's hair issue.
			uv = fract(uv);
			#endif
			uv = vec4(gpu_bitwise_and(uvec4(uv * tex_size), floatBitsToUint(MinMax.xyxy)) | floatBitsToUint(MinMax.zwzw)) / tex_size;
		}
		#endif
	}
	#else
	{
		#if PS_REGION_RECT == 1 && PS_WMS == 0
		{
			uv.xz = fract(uv.xz);
		}
		#elif PS_REGION_RECT == 1 && PS_WMS == 1
		{
			uv.xz = clamp(uv.xz, vec2(0.0f), vec2(1.0f));
		}
		#elif PS_WMS == 2
		{
			uv.xz = clamp(uv.xz, MinMax.xx, MinMax.zz);
		}
		#elif PS_WMS == 3
		{
			#if PS_FST == 0
			uv.xz = fract(uv.xz);
			#endif
			uv.xz = vec2(gpu_bitwise_and(uvec2(uv.xz * tex_size.xx), floatBitsToUint(MinMax.xx)) | floatBitsToUint(MinMax.zz)) / tex_size.xx;
		}
		#endif
		#if PS_REGION_RECT == 1 && PS_WMT == 0
		{
			uv.yw = fract(uv.yw);
		}
		#elif PS_REGION_RECT == 1 && PS_WMT == 1
		{
			uv.yw = clamp(uv.yw, vec2(0.0f), vec2(1.0f));
		}
		#elif PS_WMT == 2
		{
			uv.yw = clamp(uv.yw, MinMax.yy, MinMax.ww);
		}
		#elif PS_WMT == 3
		{
			#if PS_FST == 0
			uv.yw = fract(uv.yw);
			#endif
			uv.yw = vec2(gpu_bitwise_and(uvec2(uv.yw * tex_size.yy), floatBitsToUint(MinMax.yy)) | floatBitsToUint(MinMax.ww)) / tex_size.yy;
		}
		#endif
	}
	#endif

	#if PS_REGION_RECT == 1
		// Normalized -> Integer Coordinates.
		uv = clamp(uv * WH.zwzw + STRange.xyxy, STRange.xyxy, STRange.zwzw);
	#endif

	return uv;
}

TEXP mat4 sample_4c(vec4 uv)
{
	TEXP mat4 c;

	c[0] = sample_c(uv.xy);
	c[1] = sample_c(uv.zy);
	c[2] = sample_c(uv.xw);
	c[3] = sample_c(uv.zw);

	return c;
}

uvec4 sample_4_index(vec4 uv)
{
	HCOL vec4 c;

	c.x = sample_c(uv.xy).a;
	c.y = sample_c(uv.zy).a;
	c.z = sample_c(uv.xw).a;
	c.w = sample_c(uv.zw).a;

	// Denormalize value

#if PS_RTA_SRC_CORRECTION && HCOL_ON
	uvec4 i = uvec4(trunc_fma(U8_OF4(c), vec4(0.5029296875f), vec4(0.5045f))); // round(c * 128.25)
#elif PS_RTA_SRC_CORRECTION
	uvec4 i = uvec4(round(c * 128.25f));
#else
	uvec4 i = uvec4(c * 255.5f);
#endif

	#if PS_PAL_FMT == 1
		// 4HL
		return i & 0xFu;
	#elif PS_PAL_FMT == 2
		// 4HH
		return i >> 4u;
	#else
		// 8
		return i;
	#endif
}

mat4 sample_4p(uvec4 u)
{
	mat4 c;

	c[0] = sample_p(u.x);
	c[1] = sample_p(u.y);
	c[2] = sample_p(u.z);
	c[3] = sample_p(u.w);

	return c;
}

uint fetch_raw_depth(ivec2 xy)
{
#if PS_TEX_IS_FB
	vec4 col = sample_from_rt();
#else
	vec4 col = texelFetch(Texture, xy, 0);
#endif
	return uint(col.r * exp2(32.0f));
}

vec4 fetch_raw_color(ivec2 xy)
{
#if PS_TEX_IS_FB
	return sample_from_rt();
#else
	return texelFetch(Texture, xy, 0);
#endif
}

vec4 fetch_c(ivec2 uv)
{
#if PS_TEX_IS_FB
	return sample_from_rt();
#elif PS_TEX_IS_DS
	return vec4(sample_from_depth(), 0.0f, 0.0f, 1.0f);
#else
	return texelFetch(Texture, uv, 0);
#endif
}

//////////////////////////////////////////////////////////////////////
// Depth sampling
//////////////////////////////////////////////////////////////////////

ivec2 clamp_wrap_uv_depth(ivec2 uv)
{
	ivec4 mask = floatBitsToInt(MinMax) << 4;
	#if (PS_WMS == PS_WMT)
	{
		#if (PS_WMS == 2)
		{
			uv = clamp(uv, mask.xy, mask.zw);
		}
		#elif (PS_WMS == 3)
		{
			uv = (uv & mask.xy) | mask.zw;
		}
		#endif
	}
	#else
	{
		#if (PS_WMS == 2)
		{
			uv.x = clamp(uv.x, mask.x, mask.z);
		}
		#elif (PS_WMS == 3)
		{
			uv.x = (uv.x & mask.x) | mask.z;
		}
		#endif
		#if (PS_WMT == 2)
		{
			uv.y = clamp(uv.y, mask.y, mask.w);
		}
		#elif (PS_WMT == 3)
		{
			uv.y = (uv.y & mask.y) | mask.w;
		}
		#endif
	}
	#endif
	return uv;
}

vec4 sample_depth(vec2 st, ivec2 pos)
{
	vec2 uv_f = vec2(clamp_wrap_uv_depth(ivec2(st))) * vec2(ScaledScaleFactor);

	#if PS_REGION_RECT == 1
		uv_f = clamp(uv_f + STRange.xy, STRange.xy, STRange.zw);
	#endif

	ivec2 uv = ivec2(uv_f);
	vec4 t = vec4(0.0f);

	#if (PS_TALES_OF_ABYSS_HLE == 1)
	{
		// Warning: UV can't be used in channel effect
		uint depth = fetch_raw_depth(pos);

		// Convert msb based on the palette
		t = texelFetch(Palette, ivec2((depth >> 8u) & 0xFFu, 0), 0) * 255.0f;
	}
	#elif (PS_URBAN_CHAOS_HLE == 1)
	{
		// Depth buffer is read as a RGB5A1 texture. The game try to extract the green channel.
		// So it will do a first channel trick to extract lsb, value is right-shifted.
		// Then a new channel trick to extract msb which will shifted to the left.
		// OpenGL uses a vec32 format for the depth so it requires a couple of conversion.
		// To be faster both steps (msb&lsb) are done in a single pass.

		// Warning: UV can't be used in channel effect
		uint depth = fetch_raw_depth(pos);

		// Convert lsb based on the palette
		t = texelFetch(Palette, ivec2(depth & 0xFFu, 0), 0) * 255.0f;

		// Msb is easier
		float green = float(((depth >> 8u) & 0xFFu) * 36.0f);
		green = min(green, 255.0f);
		t.g += green;
	}
	#elif (PS_DEPTH_FMT == 1)
	{
		// Based on ps_convert_depth32_rgba8 of convert

		// Convert a vec32 depth texture into a RGBA color texture
		uint d = uint(fetch_c(uv).r * exp2(32.0f));
		t = vec4(uvec4((d & 0xFFu), ((d >> 8) & 0xFFu), ((d >> 16) & 0xFFu), (d >> 24)));
	}
	#elif (PS_DEPTH_FMT == 2)
	{
		// Based on ps_convert_depth16_rgb5a1 of convert

		// Convert a vec32 (only 16 lsb) depth into a RGB5A1 color texture
		uint d = uint(fetch_c(uv).r * exp2(32.0f));
		t = vec4(uvec4((d & 0x1Fu), ((d >> 5) & 0x1Fu), ((d >> 10) & 0x1Fu), (d >> 15) & 0x01u)) * vec4(8.0f, 8.0f, 8.0f, 128.0f);
	}
	#elif (PS_DEPTH_FMT == 3)
	{
		// Convert a RGBA/RGB5A1 color texture into a RGBA/RGB5A1 color texture
		t = fetch_c(uv) * 255.0f;
	}
	#endif

	#if (PS_AEM_FMT == FMT_24)
	{
		t.a = ((PS_AEM == 0) || any(bvec3(t.rgb))) ? 255.0f * TA.x : 0.0f;
	}
	#elif (PS_AEM_FMT == FMT_16)
	{
		t.a = t.a >= 128.0f ? 255.0f * TA.y : ((PS_AEM == 0) || any(bvec3(t.rgb))) ? 255.0f * TA.x : 0.0f;
	}
	#elif PS_PAL_FMT != 0 && !PS_TALES_OF_ABYSS_HLE && !PS_URBAN_CHAOS_HLE
	{
		t = trunc(sample_4p(uvec4(t.aaaa))[0] * 255.0f + 0.05f);
	}
	#endif

	return t;
}

//////////////////////////////////////////////////////////////////////
// Fetch a Single Channel
//////////////////////////////////////////////////////////////////////

vec4 fetch_red(ivec2 xy)
{
	vec4 rt;

	#if (PS_DEPTH_FMT == 1) || (PS_DEPTH_FMT == 2)
		uint depth = (fetch_raw_depth(xy)) & 0xFFu;
		rt = vec4(float(depth) / 255.0f);
	#else
		rt = fetch_raw_color(xy);
	#endif

	return sample_p_norm(rt.r) * 255.0f;
}

vec4 fetch_green(ivec2 xy)
{
	vec4 rt;

	#if (PS_DEPTH_FMT == 1) || (PS_DEPTH_FMT == 2)
		uint depth = (fetch_raw_depth(xy) >> 8u) & 0xFFu;
		rt = vec4(float(depth) / 255.0f);
	#else
		rt = fetch_raw_color(xy);
	#endif

	return sample_p_norm(rt.g) * 255.0f;
}

vec4 fetch_blue(ivec2 xy)
{
	vec4 rt;

	#if (PS_DEPTH_FMT == 1) || (PS_DEPTH_FMT == 2)
		uint depth = (fetch_raw_depth(xy) >> 16u) & 0xFFu;
		rt = vec4(float(depth) / 255.0f);
	#else
		rt = fetch_raw_color(xy);
	#endif

	return sample_p_norm(rt.b) * 255.0f;
}

vec4 fetch_alpha(ivec2 xy)
{
	vec4 rt = fetch_raw_color(xy);
	return sample_p_norm(rt.a) * 255.0f;
}

vec4 fetch_rgb(ivec2 xy)
{
	vec4 rt = fetch_raw_color(xy);
	vec4 c = vec4(sample_p_norm(rt.r).r, sample_p_norm(rt.g).g, sample_p_norm(rt.b).b, 1.0);
	return c * 255.0f;
}

vec4 fetch_gXbY(ivec2 xy)
{
	#if (PS_DEPTH_FMT == 1) || (PS_DEPTH_FMT == 2)
		uint depth = fetch_raw_depth(xy);
		uint bg = (depth >> (8u + uint(ChannelShuffle.w))) & 0xFFu;
		return vec4(bg);
	#else
		ivec4 rt = ivec4(fetch_raw_color(xy) * 255.0);
		int green = (rt.g >> ChannelShuffle.w) & ChannelShuffle.z;
		int blue = (rt.b << ChannelShuffle.y) & ChannelShuffle.x;
		return vec4(float(green | blue));
	#endif
}

#if HCOL_ON
// floor(d * w) at 16 bits for d a whole -255..255 and w a sixteenth: the product rounded, then its residual
// (exact at 16 bits) moves it onto the true floor (checked for every d and w, both roundings: halfint.py).
HCOL vec4 floor_mul(HCOL vec4 d, HCOL float w)
{
	HCOL vec4 r = floor(d * w);
	return r + floor(fma(d, vec4(w), -r));
}
HCOL vec3 floor_mul(HCOL vec3 d, HCOL float w)
{
	HCOL vec3 r = floor(d * w);
	return r + floor(fma(d, vec3(w), -r));
}
// The GS's bilinear step (GSVector4i::lerp16_4): a + ((b - a) * f >> 4), f the 4-bit weight.
HCOL vec4 lerp_gs(HCOL vec4 a, HCOL vec4 b, HCOL float w)
{
#if defined(HALF_RTZ) && HALF_RTZ
	// One rounding toward zero of a value >= 0 never passes below an integer: its floor is exact (rtzlerp.py).
	return floor(fma(b - a, vec4(w), a));
#else
	return a + floor_mul(b - a, w);
#endif
}
#endif

// GS filter polish (2026-12-21), each with its own off switch (HALF_FIX44 / HALF_B1024 = 0).
#if HCOL_ON && PS_HALF_INT && PS_LTF && !(defined(HALF_FIX44) && HALF_FIX44 == 0)
	#define GS_FIX44 1
#else
	#define GS_FIX44 0
#endif
// The GS's fixed-point texel coordinate (12.4): one conversion to an integer x16, then the texel is its high bits and
// the 4-bit weight its low bits, as the GS has them -- no floor / fract / weight cut. 2-read filter only; HALF_FIXPT 0 = off.
#if HCOL_ON && PS_HALF_INT && PS_LTF && PS_HALF_LTF2 && !(defined(HALF_FIXPT) && HALF_FIXPT == 0)
	#define GS_FIXPT 1
#else
	#define GS_FIXPT 0
#endif
// The 2-read filter's rows + 1024 (GS_B1024's row half alone, own switch HALF_ROW1024 1 = on): the row value
// times 255 + 1024 at 32 bits (highp temporaries, so the compiler cannot run the fma at 16 bits), then the
// toward-zero conversion to 16 bits is the floor (step 1 from 1024 to 2047). Saves the 8 floors of the rows.
// The GS's own coordinate (HALF_COORD16, 0 = off): the 2-read filter takes texel and weight from one 12.4 value
// R = floor(16 * (st * size - 0.5)) as the GS does (texel = R >> 4, weight = R & 15), kept as a float. The scaling by
// 16 is exact, so floor(R) is the same number the separate fract/floor of the default path gives, to the bit; it saves
// the per-pixel weight of the other axis and the 16-bit round trip of the old weight.
#if HCOL_ON && PS_HALF_INT && PS_LTF && PS_HALF_LTF2 && !GS_FIXPT && !(defined(HALF_COORD16) && HALF_COORD16 == 0) && \
	!PS_TEX_IS_FB && !PS_ADJS && !PS_ADJT
	#define GS_COORD16 1
#else
	#define GS_COORD16 0
#endif
// One read (the user's chosen compromise, 2026-12-21; no switch back: the exact 2-read form is not playable): the hardware filter takes both weights of the GS
// coordinate (k / 16, exact in its 8-bit weights) in one bilinear read, and one floor follows. The GS floors the rows
// first, then the column: this can come out 1 higher on some pixels. Saves a texture read and the second row's maths.
// Not under a region clamp nor for a 16-bit source, whose draws come from the exact 4-read form.
#if GS_COORD16 && !PS_FST && !PS_REGION_RECT && PS_WMS != 2 && PS_WMT != 2 && PS_AEM_FMT != FMT_16 // (sprites keep the two rows: the picture is closer to the GS's)
	#define GS_LTF1 1
#else
	#define GS_LTF1 0
#endif
#if HCOL_ON && PS_HALF_INT && PS_LTF && PS_HALF_LTF2 && defined(HALF_RTZ) && HALF_RTZ && PS_AEM_FMT == FMT_32 && \
	defined(HALF_ROW1024) && HALF_ROW1024
	#define GS_ROW1024 1
#else
	#define GS_ROW1024 0
#endif
// 24-bit textures too on the 2-read filter (2026-12-21, exact): their alpha is the constant TA0 (+ 1024 there).
#if HCOL_ON && PS_HALF_INT && PS_LTF && defined(HALF_RTZ) && HALF_RTZ && \
	(PS_AEM_FMT == FMT_32 || (PS_AEM_FMT == FMT_24 && PS_AEM == 0 && PS_HALF_LTF2 && !(defined(HALF_B1024_24) && HALF_B1024_24 == 0))) && \
	!(defined(HALF_B1024) && HALF_B1024 == 0)
	#define GS_B1024 1
#else
	#define GS_B1024 0
#endif
HCOL vec4 sample_color(vec2 st)
{
	#if PS_TCOFFSETHACK
	st += TC_OffsetHack.xy;
	#endif

#if HCOL_ON && PS_HALF_INT && PS_PAL_FORMULA
	// Only the alpha is kept and the palette's alpha is a formula of the index, checked for all 256 of them
	// (GSTextureCache::PaletteAlphaFormula): no second read. Halves up to 511.5 are exact at 16 bits.
	HCOL float i = U8_OF(sample_c(clamp_wrap_uv(st.xyxy).xy).a);
	#if PS_RTA_SRC_CORRECTION
	i = trunc_fma(i, 0.5029296875f, 0.5045f); // as in sample_4_index
	#endif
	HCOL float px = STRange.x;
	HCOL float py = STRange.y;
	#if PS_PAL_FORMULA == 1
	return vec4(0.0f, 0.0f, 0.0f, floor(fma(i, px, py)));
	#else
	HCOL float pz = STRange.z;
	return vec4(0.0f, 0.0f, 0.0f, i == px ? pz : py);
	#endif
#elif HCOL_ON && PS_HALF_INT
	// Every texel is a whole 8-bit value (GSRendererHW HalfIntTexels): read at 16 bits and made the integer
	// exactly (U8_OF4), and a bilinear draw is filtered here the way the GS does it, with 4-bit weights and an
	// integer lerp. All at 16 bits, every step exact.
	HCOL mat4 c;
	HCOL vec2 w;
	#if PS_LTF && PS_HALF_LTF2 && PS_AEM_FMT == FMT_16
	HCOL float a16 = 0.0f;
	#endif

	#if PS_LTF == 0 && PS_AEM_FMT == FMT_32 && PS_PAL_FMT == 0 && PS_REGION_RECT == 0 && PS_WMS < 2 && PS_WMT < 2
	{
		c[0] = sample_c(st);
	}
	#else
	{
		vec4 uv;
		#if PS_LTF
		{
			uv = st.xyxy + HalfTexel;
			#if GS_FIXPT || GS_COORD16
				// w is set by the 2-read block below from the fixed-point coordinate.
			#elif GS_FIX44
				// The GS's 4-bit weight at 16 bits for both axes at once: the exact 32-bit fraction, cut toward zero to
				// 16 bits (every 1/16 step is on the 16-bit grid, so the cut never crosses one), then floor(f * 16) / 16.
				HCOL vec2 f = fract(fma(st, WH.zw, vec2(-0.5f)));
				w = floor(min(f, vec2(0.99951171875f)) * 16.0f) * (1.0f / 16.0f);
			#else
			vec2 dd = fract(st * WH.zw - 0.5f); // the same texel-space value the 2-read filter floors (one rounding path)
			#if PS_FST == 0
				dd = clamp(dd, vec2(0.0f), vec2(0.9999999f));
			#endif
			w = floor(dd * 16.0f) * (1.0f / 16.0f); // the GS's 4-bit fraction
			#endif
		}
		#else
			uv = st.xyxy;
		#endif

#if PS_LTF && PS_HALF_LTF2
		// 2 reads: the hardware filter (linear sampler) blends each row's two texels at the 4-bit weight, sampled at
		// the texel centre plus w.x so the row is exact; rows at their centres. a + (b - a) * f / 16 is a sixteenth-step
		// value: its floor (+1/32 against the filter's rounding) is the GS's a + floor((b - a) * f / 16).
		{
			// Texel space once; 1 / size from HalfTexel (0.5 / size) instead of a divide.
			vec2 inv = HalfTexel.zw * 2.0f;
		#if GS_FIXPT
			// q = floor(16 * (st * size - 0.5)): the GS's 12.4 coordinate (the fma is the same one scaled by 16, exactly).
			// Texel = q >> 4, weight = q & 15. The row's sample point (texel + 0.5 + w.x) / size is (q.x + 8) / 16 / size,
			// the same value as before to the bit; the rows sit at their texel centres.
			ivec2 q = ivec2(floor(fma(st, WH.zw * 16.0f, vec2(-8.0f))));
			float x = float(q.x + 8) * (inv.x * (1.0f / 16.0f));
			float y0 = float((q.y & ~15) + 8) * (inv.y * (1.0f / 16.0f));
			w = vec2(0.0f, float(q.y & 15) * (1.0f / 16.0f));
		#elif GS_COORD16
			// Constants from GsCoord0/1, worked out once per draw; the sample points come out already times STScale.
			vec2 R = floor(fma(st, GsCoord0.xy, vec2(-8.0f)));
			// A region clamp of the coordinate is the GS's clamp of each texel: below the first texel both are the first, past
			// the last both are the last, and between them nothing changes. MinMax holds the first and last texel * 16 here.
			#if PS_REGION_RECT
				// A rectangle inside a bigger texture: MinMax has its bounds joined with the clamp's, STRange.xy where it starts.
				R = clamp(R, MinMax.xy, MinMax.zw) + STRange.xy;
			#else
			#if PS_WMS == 2
				R.x = clamp(R.x, MinMax.x, MinMax.z);
			#endif
			#if PS_WMT == 2
				R.y = clamp(R.y, MinMax.y, MinMax.w);
			#endif
			#endif
			float x = fma(R.x, GsCoord0.z, GsCoord0.w);   // (texel + 0.5 + weight) / size = (R.x + 8) / 16 / size
			float ry = R.y * (1.0f / 16.0f);
			float iy = floor(ry);                         // texel row = R.y >> 4
			float y0 = fma(iy, GsCoord1.x, GsCoord1.y);   // its centre
			w = vec2(0.0f, ry - iy);                      // (R.y & 15) / 16, exact
			#if PS_AEM_FMT == FMT_16
			{
				// A 16-bit source without AEM (the only one sent here): a texel's alpha is TA1 or TA0 by its top bit, so the
				// hardware cannot blend it. The four come with one gather at the corner they share, half a texel away from any
				// other choice of them, and are blended as the GS does. The rows below give the colour (nothing, if unused).
				float rx = R.x * (1.0f / 16.0f);
				float ix = floor(rx);
				HCOL vec4 g = textureGather(Texture, vec2(fma(ix, GsCoord0.z * 16.0f, GsCoord0.z * 16.0f), fma(iy, GsCoord1.x, GsCoord1.x)), 3);
				g = mix(vec4(U8_OF(TA.x)), vec4(U8_OF(TA.y)), greaterThanEqual(g, vec4(0.5f)));
				HCOL vec4 rows = lerp_gs(vec4(g.w, g.x, 0.0f, 0.0f), vec4(g.z, g.y, 0.0f, 0.0f), rx - ix);
				a16 = lerp_gs(rows.xxxx, rows.yyyy, w.y).x;
			}
			#endif
		#else
			vec2 p = st * WH.zw - 0.5f;
			vec2 i = floor(p);
			float x = (i.x + 0.5f + float(w.x)) * inv.x;
			float y0 = (i.y + 0.5f) * inv.y;
		#endif
		#if GS_COORD16
			#define LTF2_SAMPLE(p) sample_c_scaled(p)
			#define LTF2_STEP GsCoord1.x
		#else
			#define LTF2_SAMPLE(p) sample_c(p)
			#define LTF2_STEP inv.y
		#endif
		#if GS_LTF1
			// Both axes at the GS weight: (R + 8) / 16 / size, the bilinear read does the rest.
			float y1 = fma(R.y, NativeTexelGrid.w, GsCoord1.y); // w = GsCoord1.x / 16, from the CPU
			vec4 r0 = LTF2_SAMPLE(vec2(x, y1));
			vec4 r1 = r0;
		#else
			vec4 r0 = LTF2_SAMPLE(vec2(x, y0));
		#endif
		#if GS_LTF1
		#else
			// Always both rows. Skipping the second one where its weight is 0 (every 1:1 sprite) took a branch and a
			// register copy, 11 instructions of 77 for a particle, which is scaled and never skips.
			vec4 r1 = LTF2_SAMPLE(vec2(x, y0 + LTF2_STEP));
		#endif
		#if GS_ROW1024
			highp vec4 h0 = fma(r0, vec4(255.0f), vec4(1024.0f + 1.0f / 32.0f));
			highp vec4 h1 = fma(r1, vec4(255.0f), vec4(1024.0f + 1.0f / 32.0f));
			c[0] = h0;
			c[2] = h1;
		#elif GS_B1024
			// Row value + 1024 at 32 bits, then cut toward zero to 16 bits: from 1024 to 2047 the 16-bit step is 1, so
			// the cut is the floor (the +1/32 as before covers the filter's own rounding).
			c[0] = fma(r0, vec4(255.0f), vec4(1024.0f + 1.0f / 32.0f));
			c[2] = fma(r1, vec4(255.0f), vec4(1024.0f + 1.0f / 32.0f));
		#else
			c[0] = floor(fma(r0, vec4(255.0f), vec4(1.0f / 32.0f)));
			c[2] = floor(fma(r1, vec4(255.0f), vec4(1.0f / 32.0f)));
		#endif
		#if PS_AEM_FMT == FMT_24
			// 24-bit texture, AEM off (the only one sent here): every texel's alpha is TA0, so is the lerp's.
		#if GS_B1024
			c[0].a = GS_TA0_BYTE + 1024.0f; // the rows' domain
		#else
			c[0].a = GS_TA0_BYTE;
		#endif
			c[2].a = c[0].a;
		#endif
		}
#else
		uv = clamp_wrap_uv(uv);
#if PS_PAL_FMT != 0
		c = sample_4p(sample_4_index(uv));
#else
		c = sample_4c(uv);
#endif
#endif
	}
	#endif

	#if PS_LTF && PS_HALF_LTF2
		const uint taps = 0u; // already whole
	#elif PS_LTF
		const uint taps = 4u;
	#else
		const uint taps = 1u;
	#endif
	#if PS_AEM_FMT == FMT_16
		// Once, not in every texel's branch: with them ready the choice is a select.
		HCOL float ta0 = U8_OF(TA.x);
		HCOL float ta1 = U8_OF(TA.y);
	#endif
	for (uint i = 0; i < taps; i++)
	{
	#if PS_AEM_FMT == FMT_16
		// Asked of the value as read (k / 255), so a draw that keeps alpha alone never makes the colour whole. Not black in
		// 5 bits: some channel has a bit of 0xF8, i.e. the largest is 8 or more.
		bool top_bit = c[i].a >= 0.5f;
		bool lit = PS_AEM == 0 || max(max(c[i].r, c[i].g), c[i].b) >= (7.5f / 255.0f);
	#endif
	#if GS_B1024
		// byte + 1024 in one toward-zero fma: c * 255.375 lies in [k, k + 0.62] for the read k / 255 (even 1 ulp off),
		// and from 1024 to 2047 a 16-bit float steps by 1, so the rounding itself floors to k + 1024.
		c[i] = fma(c[i], vec4(255.375f), vec4(1024.0f));
	#else
		c[i] = U8_OF4(c[i]);
	#endif
		#if (PS_AEM_FMT == FMT_24)
			c[i].a = (PS_AEM == 0 || any(notEqual(c[i].rgb, vec3(0.0f)))) ? U8_OF(TA.x) : 0.0f;
		#elif (PS_AEM_FMT == FMT_16)
			c[i].a = mix(mix(0.0f, ta0, lit), ta1, top_bit);
		#endif
	}

	#if PS_LTF && PS_HALF_LTF2 && (GS_B1024 || GS_ROW1024)
		// precise: otherwise the compiler folds the - 1024 into the fma's addend (fma(d, w, c - 1024)), the sum leaves
		// the 1024..2047 range where a 16-bit step is 1, and the toward-zero rounding no longer floors (ltfprobe).
	#if GS_LTF1
		precise HCOL vec4 t = c[0] - 1024.0f; // the one read's floor
	#else
		precise HCOL vec4 t = fma(c[2] - c[0], vec4(w.y), c[0]) - 1024.0f; // on the integer grid: the GS's floor
	#endif
	#elif PS_LTF && PS_HALF_LTF2 && defined(HALF_RTZ) && HALF_RTZ
		// a + floor((b - a) * f / 16) in one rounding: the exact value is >= 0 and toward-zero rounding never passes
		// below an integer, so its floor is the GS's (exact for every a, b, f).
		HCOL vec4 t = floor(fma(c[2] - c[0], vec4(w.y), c[0]));
	#elif PS_LTF && PS_HALF_LTF2
		HCOL vec4 t = lerp_gs(c[0], c[2], w.y);
	#elif PS_LTF && GS_B1024
		// a + (b - a) * f / 16 in [1024, 1279]: the toward-zero fma lands on the integer grid, i.e. it is the GS's floor.
		precise HCOL vec4 t0 = fma(c[1] - c[0], vec4(w.x), c[0]);
		precise HCOL vec4 t1 = fma(c[3] - c[2], vec4(w.x), c[2]);
		precise HCOL vec4 t = fma(t1 - t0, vec4(w.y), t0) - 1024.0f; // precise: see the 2-read form
	#elif PS_LTF
		HCOL vec4 t = lerp_gs(lerp_gs(c[0], c[1], w.x), lerp_gs(c[2], c[3], w.x), w.y);
	#else
		HCOL vec4 t = c[0];
	#endif
	#if PS_LTF && PS_HALF_LTF2 && PS_AEM_FMT == FMT_16
		t.a = a16;
	#endif
	#if PS_AEM_FMT == FMT_32 && PS_PAL_FMT == 0 && PS_RTA_SRC_CORRECTION
		t.a = trunc_fma(t.a, 0.50390625f, 0.0525f); // trunc(a * 128.5 / 255 + 0.05), exact (halfint.py)
	#endif
	#if PS_REPLACEMENT_ALPHA_SNAP
		if (abs(t.a - 128.0f) <= 8.0f)
			t.a = 128.0f;
	#endif
	return t;
#else

	// The texel and its filter at 32 bits, as the original: a filtered texel is fractional, and its
	// integer, trunc(t * 255 + 0.05), needs the 32-bit value (16 bits keep 1/8 of a step near 255).
	// The integer (0..255) is what is narrowed, exactly, on the return.
	vec4 t;
	mat4 c;
	vec2 dd;

	#if PS_LTF == 0 && PS_AEM_FMT == FMT_32 && PS_PAL_FMT == 0 && PS_REGION_RECT == 0 && PS_WMS < 2 && PS_WMT < 2
	{
		c[0] = sample_c(st);
	}
	#else
	{
		vec4 uv;

		#if PS_LTF
		{
			uv = st.xyxy + HalfTexel;
			dd = fract(uv.xy * WH.zw);

			#if PS_FST == 0
			{
				dd = clamp(dd, vec2(0.0f), vec2(0.9999999f));
			}
			#endif
		}
		#else
		{
			uv = st.xyxy;
		}
		#endif

		uv = clamp_wrap_uv(uv);

#if PS_PAL_FMT != 0
			c = sample_4p(sample_4_index(uv));
#else
			c = sample_4c(uv);
#endif
	}
	#endif

	for (uint i = 0; i < 4; i++)
	{
		#if (PS_AEM_FMT == FMT_24)
			c[i].a = (PS_AEM == 0 || any(bvec3(c[i].rgb))) ? TA.x : 0.0f;
		#elif (PS_AEM_FMT == FMT_16)
			c[i].a = (c[i].a >= 0.5) ? TA.y : ((PS_AEM == 0 || any(bvec3(gpu_bitwise_and(ivec3(c[i].rgb * 255.0f), ivec3(0xF8))))) ? TA.x : 0.0f);
		#endif
	}

	#if PS_LTF
	{
		t = mix(mix(c[0], c[1], dd.x), mix(c[2], c[3], dd.x), dd.y);
	}
	#else
	{
		t = c[0];
	}
	#endif
#if PS_AEM_FMT == FMT_32 && PS_PAL_FMT == 0 && PS_RTA_SRC_CORRECTION
	t.a = t.a * (128.5f / 255.0f);
#endif
	t = trunc(t * 255.0f + 0.05f);
#if PS_REPLACEMENT_ALPHA_SNAP
	// A pack texture's opaque alpha, which ASTC moves off 0x80 (GSReplacementAlphaSnap.h).
	if (abs(t.a - 128.0f) <= 8.0f)
		t.a = 128.0f;
#endif
	return t;
#endif
}

#endif // NEEDS_TEX


#if PS_IIP != 0 && !(HCOL_ON && HALF_GS)
	#define CVTX // the Gouraud colour: 32-bit
#else
	#define CVTX HCOL
#endif
HCOL vec4 tfx(HCOL vec4 T, CVTX vec4 C)
{
#if GS_D1024
	// (C * T) >> 7, + 1024: the fma's toward-zero rounding at 1024..2047 is the floor (C / 128 is exact).
	precise HCOL vec4 FxT1024 = fma(C * (1.0f / 128.0f), T, vec4(1024.0f));
	return min(FxT1024, vec4(1024.0f + 255.0f));
#endif
	HCOL vec4 C_out;
#if HCOL_ON && PS_IIP != 0 && !HALF_GS
	HCOL vec4 FxT = trunc((C * T) / 128.0f); // fractional C: at 32 bits, as the original; the result is whole
#elif HCOL_ON
	HCOL vec4 FxT = trunc_fma(C * (1.0f / 128.0f), T, vec4(0.0f));
#else
	vec4 FxT = trunc((C * T) / 128.0f);
#endif

#if (PS_TFX == 0)
	C_out = FxT;
#elif (PS_TFX == 1)
	C_out = T;
#elif (PS_TFX == 2)
	C_out.rgb = FxT.rgb + C.a;
	C_out.a = T.a + C.a;
#elif (PS_TFX == 3)
	C_out.rgb = FxT.rgb + C.a;
	C_out.a = T.a;
#else
	C_out = C;
#endif

#if (PS_TCC == 0)
	C_out.a = C.a;
#endif

#if (PS_TFX == 0) || (PS_TFX == 2) || (PS_TFX == 3)
	// Clamp only when it is useful
	C_out = min(C_out, 255.0f);
#endif

	return C_out;
}

bool atst(HCOL vec4 C)
{
#if GS_D1024
	float a = C.a;
	float aref = GsCoord1.z; // AREF + 1024 at 32 bits (fractional AREF kept): the offset costs nothing
#elif HCOL_ON
	// At 16 bits; the CPU put AREF on the 16-bit grid (GSHWDrawConfig::HalfGridAref), so every outcome is the 32-bit one.
	HCOL float a = C.a;
	HCOL float aref = AREF;
#else
	float a = C.a;
	float aref = AREF;
#endif

#if PS_ATST == PS_ATST_LEQUAL

	return (a <= aref);

#elif PS_ATST == PS_ATST_GEQUAL

	return (a >= aref);

#elif PS_ATST == PS_ATST_EQUAL

	return (abs(a - aref) <= 0.5f);

#elif PS_ATST == PS_ATST_NOTEQUAL

	return (abs(a - aref) >= 0.5f);

#else

	return true;

#endif
}

// The alpha test's fail, written as the direct compare (the colour is never NaN): "discard if a < aref" lets the
// compiler fuse the compare into the GPU's compare-and-discard; !atst() kept a not between them.
bool atst_fail(HCOL vec4 C)
{
#if GS_D1024
	float a = C.a;
	float aref = GsCoord1.z; // AREF + 1024 at 32 bits (fractional AREF kept): the offset costs nothing
#elif HCOL_ON && (PS_ATST == PS_ATST_LEQUAL || PS_ATST == PS_ATST_GEQUAL) && !(defined(HALF_AREF16) && HALF_AREF16 == 0)
	// AREF is on the 16-bit grid (HalfGridAref) and comes as a 16-bit float: both sides 16-bit, so the compare and
	// discard is one GPU instruction (the 32-bit uniform made it widen + compare). Same outcome, exact.
	HCOL float a = C.a;
	HCOL float aref = unpackHalf2x16(floatBitsToUint(GsAref16)).x;
#elif HCOL_ON
	// At 16 bits; the CPU put AREF on the 16-bit grid (GSHWDrawConfig::HalfGridAref), so every outcome is the 32-bit one.
	HCOL float a = C.a;
	HCOL float aref = AREF;
#else
	float a = C.a;
	float aref = AREF;
#endif

#if PS_ATST == PS_ATST_LEQUAL

	return (a > aref);

#elif PS_ATST == PS_ATST_GEQUAL

	return (a < aref);

#elif PS_ATST == PS_ATST_EQUAL

	return (abs(a - aref) > 0.5f);

#elif PS_ATST == PS_ATST_NOTEQUAL

	return (abs(a - aref) < 0.5f);

#else

	return false;

#endif
}

HCOL vec4 fog(HCOL vec4 c, float f)
{
	#if PS_FOG && HCOL_ON && HALF_GS
		// The GS's fog: F floored, Cf + floor((Cv - Cf) * F / 256), at 16 bits (exact: halffog.py).
		HCOL float F = trunc(f * 255.0f) * (1.0f / 256.0f);
		HCOL vec3 Cf = FogColor;
	#if defined(HALF_RTZ) && HALF_RTZ
		c.rgb = floor(fma(c.rgb - Cf, vec3(F), Cf)); // >= 0, one toward-zero rounding: exact (as lerp_gs)
	#else
		c.rgb = Cf + floor_mul(c.rgb - Cf, F);
	#endif
	#elif PS_FOG
		// At 32 bits, as the original: the fog factor is interpolated (fractional), and its mix needs the 32-bit
		// value to truncate where the original does. The result is whole and goes back to 16 bits exactly.
		vec3 cf = c.rgb;
		c.rgb = trunc(mix(FogColor, cf, (f * 255.0f) / 256.0f));
	#endif

	return c;
}

HCOL vec4 ps_color()
{
#if PS_FST == 0
	vec2 st = vsIn.t.xy / vsIn.t.w;
	vec2 st_int = vsIn.ti.zw / vsIn.t.w;
#else
	vec2 st = vsIn.ti.xy;
	vec2 st_int = vsIn.ti.zw;
#endif

#if PS_SPRITE_RAMP
	// Past the sprite's first column/row on a ramping axis, a sixteenth of a texel low (sprite_ramp_mark).
	// ST is the TEX0-normalised coordinate (TextureScale = 1/16 / WH.xy), ST_int the raw 12.4 one.
	{
		vec2 ramp = vec2(greaterThan(vsIn.t.xy, vec2(0.0f)));
		st -= ramp / (16.0f * WH.xy);
		st_int -= ramp;
	}
#endif

#if PS_NATIVE_TEXEL_GRID
	// A sprite that MINIFIES a GS-memory texture under a nearest sampler reads the texel its NATIVE
	// pixel read, not the one this device pixel's own sample point lands on. The console samples a
	// sprite once per pixel, so at two source texels per native pixel it never displays the texels
	// in between, and at 2x those unreachable texels land on every second device column. See
	// GSNativeTexelGridPolicy.h for the whole rule.
	//
	// NativeTexelGrid.xy is the source step per NATIVE pixel in these same coordinates -- zero on
	// an axis that does not minify, which makes that axis' term vanish -- and .z is the scale. The
	// convention is the integer pixel index, not the fragment centre: a device pixel samples where
	// native coordinate pixel/scale samples, and its owner native pixel sampled at the floor of
	// that. Hence floor the coordinate first, and divide rather than multiply by a reciprocal,
	// which can land a hair under an integer where the divide is exact.
	vec2 native_here = floor(gl_FragCoord.xy) / NativeTexelGrid.z;
	st += NativeTexelGrid.xy * (floor(native_here) - native_here);
#endif

#if PS_SPRITE_EDGE_CLAMP
	// No device pixel of a snapped sprite samples past what its last native pixel sampled
	// (vsIn.t.xy, per sprite). The limit is on the far side, which is above the coordinate
	// where it grows with the screen axis and below it where it shrinks.
	{
		vec2 limit = vsIn.t.xy;
		st.x = (dFdx(vsIn.ti.x) >= 0.0f) ? min(st.x, limit.x) : max(st.x, limit.x);
		st.y = (dFdy(vsIn.ti.y) >= 0.0f) ? min(st.y, limit.y) : max(st.y, limit.y);
	}
#endif

#if !NEEDS_TEX
	HCOL vec4 T = vec4(0.0f);
#elif PS_CHANNEL_FETCH == 1
	HCOL vec4 T = fetch_red(ivec2(gl_FragCoord.xy + ChannelShuffleOffset));
#elif PS_CHANNEL_FETCH == 2
	HCOL vec4 T = fetch_green(ivec2(gl_FragCoord.xy + ChannelShuffleOffset));
#elif PS_CHANNEL_FETCH == 3
	HCOL vec4 T = fetch_blue(ivec2(gl_FragCoord.xy + ChannelShuffleOffset));
#elif PS_CHANNEL_FETCH == 4
	HCOL vec4 T = fetch_alpha(ivec2(gl_FragCoord.xy + ChannelShuffleOffset));
#elif PS_CHANNEL_FETCH == 5
	HCOL vec4 T = fetch_rgb(ivec2(gl_FragCoord.xy + ChannelShuffleOffset));
#elif PS_CHANNEL_FETCH == 6
	HCOL vec4 T = fetch_gXbY(ivec2(gl_FragCoord.xy + ChannelShuffleOffset));
#elif PS_DEPTH_FMT > 0
	vec4 T = sample_depth(st_int, ivec2(gl_FragCoord.xy));
#else
	HCOL vec4 T = sample_color(st);
#endif

	#if GS_SHUF16
	{
		uvec4 d = uvec4(T);
		#if (PS_PROCESS_BA & SHUFFLE_READ)
			const uint lo = d.b, hi = d.a;
		#else
			const uint lo = d.r, hi = d.g;
		#endif
		// The unpack's alpha, as the original computes it (AEM: any of the 15 colour bits).
		HCOL float a = ((hi >= 128u) ? TA.y : ((PS_AEM == 0 || ((lo | (hi << 8)) & 0x7FFFu) != 0u) ? TA.x : 0.0f)) * 255.0f;
		uint a7 = uint(a) & 0x80u;
		#if (PS_PROCESS_BA & SHUFFLE_READ)
			// Packed into b, a; r, g keep the unpacked values.
			T.r = float((lo << 3) & 0xF8u);
			T.g = float(((lo >> 2) & 0x38u) | ((hi << 6) & 0xC0u));
			T.b = float(lo);
			T.a = float((hi & 0x7Fu) | a7);
		#else
			// Packed into r, g; b, a keep the unpacked values.
			T.r = float(lo);
			T.g = float((hi & 0x7Fu) | a7);
			T.b = float((hi << 1) & 0xF8u);
			T.a = a;
		#endif
	}
	#elif PS_SHUFFLE && !PS_READ16_SRC && !PS_SHUFFLE_SAME && !(PS_PROCESS_BA == SHUFFLE_READWRITE && PS_PROCESS_RG == SHUFFLE_READWRITE)
		uvec4 denorm_c_before = uvec4(T);
		#if (PS_PROCESS_BA & SHUFFLE_READ)
			T.r = float((denorm_c_before.b << 3) & 0xF8u);
			T.g = float(((denorm_c_before.b >> 2) & 0x38u) | ((denorm_c_before.a << 6) & 0xC0u));
			T.b = float((denorm_c_before.a << 1) & 0xF8u);
			T.a = float(denorm_c_before.a & 0x80u);
		#else
			T.r = float((denorm_c_before.r << 3) & 0xF8u);
			T.g = float(((denorm_c_before.r >> 2) & 0x38u) | ((denorm_c_before.g << 6) & 0xC0u));
			T.b = float((denorm_c_before.g << 1) & 0xF8u);
			T.a = float(denorm_c_before.g & 0x80u);
		#endif

		T.a = ((T.a >= 127.5f) ? TA.y : ((PS_AEM == 0 || any(bvec3(gpu_bitwise_and(ivec3(T.rgb), ivec3(0xF8))))) ? TA.x : 0.0f)) * 255.0f;
	#endif

#if HCOL_ON && HALF_GS && PS_IIP != 0
	#if !(defined(HALF_GOUR16) && HALF_GOUR16 == 0) && defined(HALF_RTZ) && HALF_RTZ
	// Cut to 16 bits toward zero first (paired): 0..2047 are on the 16-bit grid, so the cut never passes an
	// integer and trunc(max(c, 0)) is the same; max and trunc then run on pairs. HALF_GOUR16 0: the 32-bit form.
	HCOL vec4 cg = vsIn.c;
	HCOL vec4 C = tfx(T, trunc(max(cg, vec4(0.0f)))); // the GS stores the Gouraud colour per pixel as a byte
	#else
	HCOL vec4 C = tfx(T, trunc(max(vsIn.c, vec4(0.0f)))); // the GS stores the Gouraud colour per pixel as a byte
	#endif
#else
	HCOL vec4 C = tfx(T, vsIn.c);
#endif

	C = fog(C, vsIn.t.z);

	return C;
}

// The masked-write road turns the colour into integers before merging the destination in, and it
// does that on all four channels, not only the masked ones. So a draw carrying an FBMSK writes a
// truncated colour where the same draw without one leaves it fractional and lets the output stage
// round to nearest. PS_QUANTIZE_COLOR runs the same step for a draw whose mask was dropped as a
// no-op, so losing the mask does not also change the rounding. One definition, so the two roads
// cannot drift apart.
uvec4 quantize_color(vec4 C)
{
	return uvec4(C);
}

// PS_SUBSTITUTE_ALPHA: the alpha framebuffer mask this draw carried held back bits the render
// target is known to hold at a fixed value on every pixel, so the merge's answer on those bits is
// that value whatever the shader computed. Writing it directly is the same byte the masked road
// would have produced, out of one AND and one OR against constants, with no destination read.
void ps_fbmask(inout vec4 C)
{
	#if PS_FBMASK
	#if HCOL_ON
		HCOL vec4 RT = sample_from_rt();
		RT = U8_OF4(RT);
		#if PS_RTA_CORRECTION
		RT.a = trunc_fma(RT.a, 0.501953125f, 0.5f); // round(a * 128)
		#endif
	#else
		float multi_rgb = PS_COLCLIP_HW != 0 ? 65535.0f : 255.0f;
		float multi_a = PS_RTA_CORRECTION != 0 ? 128.0f : 255.0f;
		vec4 RT = sample_from_rt();
		RT.rgb = trunc(RT.rgb * multi_rgb + 0.1f);
		RT.a = round(RT.a * multi_a);
	#endif
		C = vec4(gpu_bitwise_and(quantize_color(C), ~FbMask) | gpu_bitwise_and(uvec4(RT), FbMask));
	#elif PS_QUANTIZE_COLOR || PS_SUBSTITUTE_ALPHA
		uvec4 Cq = quantize_color(C);
		#if PS_SUBSTITUTE_ALPHA
			Cq.a = (Cq.a & SubstituteAlphaKeep) | SubstituteAlphaValue;
		#endif
		C = vec4(Cq);
	#endif
}

void ps_dither(inout HCOLB vec3 C, float As)
{
	#if PS_DITHER > 0 && PS_DITHER < 3
		ivec2 fpos;

		#if PS_DITHER == 2
			fpos = ivec2(gl_FragCoord.xy);
		#else
			// The dither matrix indexes by NATIVE pixel, so reduce the device pixel to the one
			// that owns it on both axes -- same fix and same reasoning as the SCANMSK test below:
			// floor before dividing, because gl_FragCoord is coord + 0.5, and a true divide by S
			// (the RENDER TARGET's scale: the texture's, in ScaledScaleFactor, is 1 for a texture read
			// from GS memory) rather than a reciprocal multiply, which can land a hair under an integer
			// where the divide is exact.
			// DitherPhase then rotates the matrix under that index. At a fractional S some native
			// pixels own one more device pixel than their neighbours, so their matrix entry covers
			// more of the screen than the others; the phase decides which entries those are, and
			// the CPU picks the quietest. It is zero at every whole S, where no cell is wider.
			const float dither_scale = RtScaleFactor;
			fpos = ivec2(floor(gl_FragCoord.xy) / dither_scale)
			     + ivec2(DitherPhase & 3u, (DitherPhase >> 2) & 3u);
		#endif

		float value = gpu_matrix_element(DitherMatrix, fpos.y & 3, fpos.x & 3);

		// The idea here is we add on the dither amount adjusted by the alpha before it goes to the hw blend
		// so after the alpha blend the resulting value should be the same as (Cs - Cd) * As + Cd + Dither.
		#if PS_DITHER_ADJUST
			#if PS_BLEND_C == 2
				float Alpha = Af;
			#else
				float Alpha = As;
			#endif

			value *= Alpha > 0.0f ? min(1.0f / Alpha, 1.0f) : 1.0f;
		#endif

		#if PS_ROUND_INV
			C -= value;
		#else
			C += value;
		#endif
	#endif
}

void ps_color_clamp_wrap(inout HCOLB vec3 C)
{
	// When dithering the bottom 3 bits become meaningless and cause lines in the picture
	// so we need to limit the color depth on dithered items
#if SW_BLEND || (PS_DITHER > 0 && PS_DITHER < 3) || PS_FBMASK || PS_QUANTIZE_COLOR || PS_SUBSTITUTE_ALPHA

#if PS_DST_FMT == FMT_16 && PS_BLEND_MIX == 0 && PS_ROUND_INV
	C += 7.0f; // Need to round up, not down since the shader will invert
#endif

	// Correct the Color value based on the output format
#if GS_MIXNORM
	// No clamp here: the output's saturate does it (GS_MIXNORM).
#elif GS_D1024
	// No clamp here: the output's saturate does it for free (a negative blend sits below 1024 -> 0, above 1279 -> 255).
#elif PS_COLCLIP == 0 && PS_COLCLIP_HW == 0
	// Standard Clamp
	C = clamp(C, vec3(0.0f), vec3(255.0f));
#endif

	// FIXME rouding of negative float?
	// compiler uses trunc but it might need floor

	// Warning: normally blending equation is mult(A, B) = A * B >> 7. GPU have the full accuracy
	// GS: Color = 1, Alpha = 255 => output 1
	// GPU: Color = 1/255, Alpha = 255/255 * 255/128 => output 1.9921875
#if PS_DST_FMT == FMT_16 && PS_DITHER != 3 && (PS_BLEND_MIX == 0 || PS_DITHER > 0)
	// In 16 bits format, only 5 bits of colors are used. It impacts shadows computation of Castlevania
	#if HCOL_ON && PS_COLCLIP == 0
	C = 8.0f * floor(C * 0.125f); // C clamped to 0..255 above: the same as & 0xF8, without leaving 16-bit floats
	#else
	C = vec3(gpu_bitwise_and(ivec3(C), ivec3(0xF8)));
	#endif
#elif PS_COLCLIP == 1 || PS_COLCLIP_HW == 1
	C = vec3(gpu_bitwise_and(ivec3(C), ivec3(0xFF)));
#endif

#elif PS_DST_FMT == FMT_16 && PS_DITHER != 3 && PS_BLEND_MIX == 0 && PS_BLEND_HW == 0
	C = vec3(gpu_bitwise_and(ivec3(C), ivec3(0xF8)));
#endif
}

void ps_blend(inout HCOLB vec4 Color, inout HCOLB vec4 As_rgba)
{
	float As = As_rgba.a;

	#if GS_D1024 && SW_BLEND
	{
		// Cd + ((Cs - Cd) * A >> 7) in the +1024 domain: Cs - Cd1024 + 1024 is Cs - Cd, and the toward-zero fma floors.
		precise HCOLB vec3 Cd1024 = fma(sample_from_rt().rgb, vec3(255.375f), vec3(1024.0f));
		#if PS_BLEND_C == 2
			HCOLB float A = Af;
		#else
			HCOLB float A = As_rgba.a;
		#endif
		precise HCOLB vec3 r = fma(Color.rgb - Cd1024, vec3(A), Cd1024);
		Color.rgb = r;
		return;
	}
	#endif

	#if SW_BLEND

		// PABE
		#if PS_PABE
			// As_rgba needed for accumulation blend to manipulate Cd
			// No blending so early exit
			if (As < 1.0f)
			{
				As_rgba.rgb = vec3(0.0f);
				return;
			}

			As_rgba.rgb = vec3(1.0f);
		#endif

		#if SW_BLEND_NEEDS_RT
		#if HCOL_ON
			HCOLB vec4 RT = sample_from_rt();
			RT = U8_OF4(RT);
			#if PS_RTA_CORRECTION
			RT.a = trunc_fma(RT.a, 0.501953125f, 0.1015f); // trunc(a * 128 + 0.1)
			#endif
		#else
			vec4 RT = sample_from_rt();
			#if PS_COLCLIP_HW
				float color_multi = 65535.0f;
			#else
				float color_multi = 255.0f;
			#endif
			#if PS_RTA_CORRECTION
				float alpha_multi = 128.0f;
			#else
				float alpha_multi = 255.0f;
			#endif
			RT.rgb = trunc(RT.rgb * color_multi + 0.1f);
			RT.a = trunc(RT.a * alpha_multi + 0.1f);
		#endif
		#else
			// Not used, but we define it to make the selection below simpler.
			vec4 RT = vec4(0.0f);
		#endif

		#if PS_SHUFFLE && SW_BLEND_NEEDS_RT
			uvec4 denorm_rt = uvec4(RT);
			#if (PS_PROCESS_BA & SHUFFLE_WRITE)
				RT.r = float((denorm_rt.b << 3) & 0xF8u);
				RT.g = float(((denorm_rt.b >> 2) & 0x38u) | ((denorm_rt.a << 6) & 0xC0u));
				RT.b = float((denorm_rt.a << 1) & 0xF8u);
				RT.a = float(denorm_rt.a & 0x80u);
			#else
				RT.r = float((denorm_rt.r << 3) & 0xF8u);
				RT.g = float(((denorm_rt.r >> 2) & 0x38u) | ((denorm_rt.g << 6) & 0xC0u));
				RT.b = float((denorm_rt.g << 1) & 0xF8u);
				RT.a = float(denorm_rt.g & 0x80u);
			#endif
		#endif

		HCOLB float Ad = RT.a / 128.0f;
		HCOLB vec3 Cd = RT.rgb;
		HCOLB vec3 Cs = Color.rgb;

		#if PS_BLEND_A == 0
			HCOLB vec3 A = Cs;
		#elif PS_BLEND_A == 1
			HCOLB vec3 A = Cd;
		#else
			HCOLB vec3 A = vec3(0.0f);
		#endif

		#if PS_BLEND_B == 0
			HCOLB vec3 B = Cs;
		#elif PS_BLEND_B == 1
			HCOLB vec3 B = Cd;
		#else
			HCOLB vec3 B = vec3(0.0f);
		#endif

		#if PS_BLEND_C == 0
			HCOLB float C = As;
		#elif PS_BLEND_C == 1
			HCOLB float C = Ad;
		#else
			HCOLB float C = Af;
		#endif

		#if PS_BLEND_D == 0
			HCOLB vec3 D = Cs;
		#elif PS_BLEND_D == 1
			HCOLB vec3 D = Cd;
		#else
			HCOLB vec3 D = vec3(0.0f);
		#endif

		// As/Af clamp alpha for Blend mix
		// We shouldn't clamp blend mix with blend hw 1 as we want alpha higher
		HCOLB float C_clamped = C;
		#if PS_BLEND_MIX > 0 && PS_BLEND_HW != 1 && PS_BLEND_HW != 2
			C_clamped = min(C_clamped, 1.0f);
		#endif

		#if PS_BLEND_MIX == 2 && PS_BLEND_A == 2 && PS_BLEND_B == 2
			// A fade: the blender multiplies Cd and takes this off, its rounding becomes the GS's floor.
			Color.rgb = vec3(127.0f/256.0f);
		#elif PS_BLEND_A == PS_BLEND_B
			Color.rgb = D;
		// In blend_mix, HW adds on some alpha factor * dst.
		// Truncating here wouldn't quite get the right result because it prevents the <1 bit here from combining with a <1 bit in dst to form a ≥1 amount that pushes over the truncation.
		// Instead, apply an offset to convert HW's round to a floor.
		// Since alpha is in 1/128 increments, subtracting (0.5 - 0.5/128 == 127/256) would get us what we want if GPUs blended in full precision.
		// But they don't.  Details here: https://github.com/PCSX2/pcsx2/pull/6809#issuecomment-1211473399
		// Based on the scripts at the above link, the ideal choice for Intel GPUs is 126/256, AMD 120/256.  Nvidia is a lost cause.
		// 124/256 seems like a reasonable compromise, providing the correct answer 99.3% of the time on Intel (vs 99.6% for 126/256), and 97% of the time on AMD (vs 97.4% for 120/256).
		// Mali-G52 (gsblend probe 2026-12-21): its blender is exact, so 127/256 (1/2 - 1/256) turns its round into the
		// GS's floor on every input of one sign (0 of 8.4M wrong). HALF_MIX127 0: PCSX2's 124/256.
		#elif PS_BLEND_MIX == 2 && defined(HALF_MIX127) && HALF_MIX127
			Color.rgb = ((A - B) * C_clamped + D) + (127.0f/256.0f);
		#elif PS_BLEND_MIX == 1 && defined(HALF_MIX127) && HALF_MIX127
			Color.rgb = ((A - B) * C_clamped + D) - (127.0f/256.0f);
		#elif PS_BLEND_MIX == 2
			Color.rgb = ((A - B) * C_clamped + D) + (124.0f/256.0f);
		#elif PS_BLEND_MIX == 1
			Color.rgb = ((A - B) * C_clamped + D) - (124.0f/256.0f);
		#else
		#if PS_COLCLIP == 1
			Color.rgb = trunc((vec3(A) - vec3(B)) * float(C) + vec3(D)); // wrap keeps negative sums: 32-bit trunc
		#else
			Color.rgb = trunc_fma(A - B, vec3(C), D);
		#endif
		#endif

		#if PS_BLEND_HW == 1
			// As or Af
			As_rgba.rgb = vec3(C);
			// Subtract 1 for alpha to compensate for the changed equation,
			// if c.rgb > 255.0f then we further need to adjust alpha accordingly,
			// we pick the lowest overflow from all colors because it's the safest,
			// we divide by 255 the color because we don't know Cd value,
			// changed alpha should only be done for hw blend.
			vec3 alpha_compensate = max(vec3(1.0f), Color.rgb / vec3(255.0f));
			As_rgba.rgb -= alpha_compensate;
		#elif PS_BLEND_HW == 2
			// Since we can't do Cd*(Aalpha + 1) - Cs*Alpha in hw blend
			// what we can do is adjust the Cs value that will be
			// subtracted, this way we can get a better result in hw blend.
			// Result is still wrong but less wrong than before.
			float division_alpha = 1.0f + C;
			Color.rgb /= vec3(division_alpha);
		#elif PS_BLEND_HW == 3
			// As, Ad or Af clamped.
			As_rgba.rgb = vec3(C_clamped);
			// Cs*(Alpha + 1) might overflow, if it does then adjust alpha value
			// that is sent on second output to compensate.
			vec3 overflow_check = (Color.rgb - vec3(255.0f)) / 255.0f;
			vec3 alpha_compensate = max(vec3(0.0f), overflow_check);
			As_rgba.rgb -= alpha_compensate;
		#endif

	#else

		#if PS_BLEND_C == 2
			HCOLB vec3 Alpha = vec3(Af);
		#else
			HCOLB vec3 Alpha = vec3(As);
		#endif

		#if PS_BLEND_HW == 1
			// Needed for Cd * (As/Ad/F + 1) blending modes
			Color.rgb = vec3(255.0f);
		#elif PS_BLEND_HW == 2
			// Cd*As,Cd*Ad or Cd*F

			Color.rgb = max(vec3(0.0f), (Alpha - vec3(1.0f)));
			Color.rgb *= vec3(255.0f);
		#elif PS_BLEND_HW == 3 && PS_RTA_CORRECTION == 0
			// Needed for Cs*Ad, Cs*Ad + Cd, Cd - Cs*Ad
			// Multiply Color.rgb by (255/128) to compensate for wrong Ad/255 value when rgb are below 128.
			// When any color channel is higher than 128 then adjust the compensation automatically
			// to give us more accurate colors, otherwise they will be wrong.
			// The higher the value (>128) the lower the compensation will be.
			float max_color = max(max(Color.r, Color.g), Color.b);
			float color_compensate = 255.0f / max(128.0f, max_color);
			Color.rgb *= vec3(color_compensate);
		#elif PS_BLEND_HW == 4
			// Needed for Cd * (1 - Ad) and Cd*(1 + Alpha).

			As_rgba.rgb = Alpha * vec3(128.0f / 255.0f);
			Color.rgb = vec3(127.5f);
		#elif PS_BLEND_HW == 5
			// Needed for Cs*Alpha + Cd*(1 - Alpha).
			Alpha *= vec3(128.0f / 255.0f);
			As_rgba.rgb = (Alpha - vec3(0.5f));
			Color.rgb = (Color.rgb * Alpha);
		#elif PS_BLEND_HW == 6
			// Needed for Cd*Alpha + Cs*(1 - Alpha).
			Alpha *= vec3(128.0f / 255.0f);
			As_rgba.rgb = Alpha;
			Color.rgb *= (Alpha - vec3(0.5f));
		#endif
	#endif
}

#if PS_ROV_COLOR || PS_ROV_DEPTH
layout(pixel_interlock_ordered) in;
#endif

#if PS_ROV_EARLYDEPTHSTENCIL
layout(early_fragment_tests) in;
#endif

#if PS_ROV_COLOR || PS_ROV_DEPTH
	#define DISCARD { rov_discard_color = true; rov_discard_depth = true; }
	#define DISCARD_COLOR rov_discard_color = true
	#define DISCARD_DEPTH rov_discard_depth = true
#else
	#define DISCARD discard
	#define DISCARD_COLOR o_col0 = sample_from_rt()
	#define DISCARD_DEPTH input_z = sample_from_depth()
#endif

void main()
{
	float input_z = gl_FragCoord.z;

	// Must floor before depth testing.
#if PS_ZFLOOR
	input_z = floor(input_z * exp2(32.0f)) * exp2(-32.0f);
#endif

#if PS_ROV_COLOR || PS_ROV_DEPTH
	beginInvocationInterlockARB();
#endif

#if PS_ROV_COLOR
	rov_rt_value = imageLoad(RtImageRov, ivec2(gl_FragCoord.xy));
#endif

#if PS_ROV_DEPTH
	rov_depth_value = imageLoad(DepthImageRov, ivec2(gl_FragCoord.xy)).r;
#endif

#if PS_ROV_COLOR || PS_ROV_DEPTH
	bool rov_discard_color = gl_HelperInvocation;
	bool rov_discard_depth = gl_HelperInvocation;
#endif

#if PS_ZTST == ZTST_GEQUAL
	if (input_z < sample_from_depth())
		DISCARD;
#elif PS_ZTST == ZTST_GREATER
	if (input_z <= sample_from_depth())
		DISCARD;
#endif

#if PS_SCANMSK & 2
	// fail depth test on prohibited lines. SCANMSK masks NATIVE scanlines, so reduce the device row
	// to the line that owns it -- floor(row / S) -- before the parity test. Two traps, both silent:
	// gl_FragCoord.y is row + 0.5, and at a fractional scale that half puts some rows in the line
	// above their owner; and a multiply by RcpScaleFactor can land a hair under an integer where
	// row / S is exactly integral. S is RtScaleFactor, the render target's
	// scale: ScaledScaleFactor is the texture's, which is 1 for a texture read from GS memory.
	// (The dither path above uses the same floor-then-divide fix.)
	const float scanmsk_scale = RtScaleFactor;
	if ((int(floor(gl_FragCoord.y) / scanmsk_scale) & 1) == (PS_SCANMSK & 1))
		DISCARD;
#endif
#if PS_DATE >= 5

#if PS_WRITE_RG == 1
	// Pseudo 16 bits access.
	float rt_a = sample_from_rt().g;
#else
	float rt_a = sample_from_rt().a;
#endif

#if (PS_DATE & 3) == 1
	// DATM == 0: Pixel with alpha equal to 1 will failed
	#if PS_RTA_CORRECTION
		bool bad = (254.5f / 255.0f) < rt_a;
	#else
		bool bad = (127.5f / 255.0f) < rt_a;
	#endif
#elif (PS_DATE & 3) == 2
	// DATM == 1: Pixel with alpha equal to 0 will failed
	#if PS_RTA_CORRECTION
		bool bad = rt_a < (254.5f / 255.0f);
	#else
		bool bad = rt_a < (127.5f / 255.0f);
	#endif
#endif

	if (bad) {
		DISCARD;
	}

#endif		// PS_DATE >= 5

#if PS_DATE == 3
	int stencil_ceil = int(texelFetch(PrimMinTexture, ivec2(gl_FragCoord.xy), 0).r);
	// Note gl_PrimitiveID == stencil_ceil will be the primitive that will update
	// the bad alpha value so we must keep it.

	if (gl_PrimitiveID > stencil_ceil) {
		DISCARD;
	}
#endif

	HCOLB vec4 C = ps_color();

#if PS_PAIR
	// Two draws in one (GSPairDraw.cpp): whole 0..255 numbers both, clamped as the blend unit clamps.
	{
		HCOLB vec3 second = ps_color_pair().rgb;
	#if PS_PAIR == 1
		C.rgb = max(C.rgb - second, vec3(0.0f));
	#else
		C.rgb = min(C.rgb + second, vec3(255.0f));
	#endif
	}
#endif

#if PS_AA1
	#if PS_AA1 == PS_AA1_LINE
		// Blur only outer part of the line by scaling coverage.
		float cov = clamp(LineCovScale * (1.0f - abs(vsIn.inv_cov)), 0.0f, 1.0f);
	#else
		float cov = clamp(1.0f - abs(vsIn.inv_cov), 0.0f, 1.0f);
	#endif
	#if PS_ABE
		if (floor(C.a) == 128.0f) // The coverage is only used if the fragment alpha is 128.
			C.a = 128.0f * cov;
	#else
		C.a = 128.0f * cov;
	#endif
#elif PS_FIXED_ONE_A
	// AA (Fixed one) will output a coverage of 1.0 as alpha
	C.a = 128.0f;
#endif

#if GS_ATST16
	{
		mediump vec2 thr = unpackHalf2x16(floatBitsToUint(GsCoord1.w));
	#if PS_ATST == PS_ATST_GEQUAL
		if (C.a < thr.x)
			DISCARD;
	#else
		if (C.a > thr.y)
			DISCARD;
	#endif
	}
	bool atst_pass = true;
#elif PS_ATST != PS_ATST_NONE && PS_AFAIL == AFAIL_KEEP
	if (atst_fail(C))
		DISCARD;
	bool atst_pass = true;
#else
	bool atst_pass = atst(C);
#endif

#if PS_ATST != PS_ATST_NONE && PS_AFAIL == AFAIL_KEEP
	if (!atst_pass) {
		DISCARD;
	}
#endif

#if PS_AF_IN_SRC1
	// This driver ignores the blend constant, so the fixed blend factor rides the second output
	// instead. Af is AFIX/128, the same number vkCmdSetBlendConstants would have carried, and the
	// blend unit multiplies by it the same way either road. Only set when nothing else claims the
	// second output -- see GSBlendConstantPolicy.h.
	HCOLB vec4 alpha_blend = vec4(Af);
#elif SW_AD_TO_HW
	#if HCOL_ON
		HCOL vec4 RT = sample_from_rt();
		RT = U8_OF4(RT);
		#if PS_RTA_CORRECTION
		RT.a = trunc_fma(RT.a, 0.501953125f, 0.1015f); // trunc(a * 128 + 0.1)
		#endif
	#elif PS_RTA_CORRECTION
		vec4 RT = trunc(sample_from_rt() * 128.0f + 0.1f);
	#else
		vec4 RT = trunc(sample_from_rt() * 255.0f + 0.1f);
	#endif

	HCOLB vec4 alpha_blend = vec4(RT.a / 128.0f);
#elif GS_D1024
	HCOLB vec4 alpha_blend = vec4(fma(C.a, 1.0f / 128.0f, -8.0f)); // (a - 1024) / 128, exact
#else
	HCOLB vec4 alpha_blend = vec4(C.a / 128.0f);
#endif

	// Correct the ALPHA value based on the output format
#if (PS_DST_FMT == FMT_16)
	float A_one = 128.0f; // alpha output will be 0x80
	C.a = (PS_FBA != 0) ? A_one : step(128.0f, C.a) * A_one;
#elif (PS_DST_FMT == FMT_32) && (PS_FBA != 0)
	if(C.a < 128.0f) C.a += 128.0f;
#endif

	// Get first primitive that will write a failling alpha value
#if PS_DATE == 1

	// DATM == 0
	// Pixel with alpha equal to 1 will failed (128-255)
	o_col0 = (C.a > 127.5f) ? vec4(gl_PrimitiveID) : vec4(0x7FFFFFFF);

#elif PS_DATE == 2

	// DATM == 1
	// Pixel with alpha equal to 0 will failed (0-127)
	o_col0 = (C.a < 127.5f) ? vec4(gl_PrimitiveID) : vec4(0x7FFFFFFF);

#else
	ps_blend(C, alpha_blend);
	#if PS_COUNT_DOWN
		C.rgb = 256.0f - C.rgb;
	#endif

	#if PS_SHUFFLE
		#if GS_SHUF16
			// packed in ps_color already
		#elif !PS_READ16_SRC && !PS_SHUFFLE_SAME && !(PS_PROCESS_BA == SHUFFLE_READWRITE && PS_PROCESS_RG == SHUFFLE_READWRITE)
			uvec4 denorm_c_after = uvec4(C);
			#if (PS_PROCESS_BA & SHUFFLE_READ)
				C.b = float(((denorm_c_after.r >> 3) & 0x1Fu) | ((denorm_c_after.g << 2) & 0xE0u));
				C.a = float(((denorm_c_after.g >> 6) & 0x3u) | ((denorm_c_after.b >> 1) & 0x7Cu) | (denorm_c_after.a & 0x80u));
			#else
				C.r = float(((denorm_c_after.r >> 3) & 0x1Fu) | ((denorm_c_after.g << 2) & 0xE0u));
				C.g = float(((denorm_c_after.g >> 6) & 0x3u) | ((denorm_c_after.b >> 1) & 0x7Cu) | (denorm_c_after.a & 0x80u));
			#endif
		#endif

		// Special case for 32bit input and 16bit output, shuffle used by The Godfather
		#if PS_SHUFFLE_SAME
			#if (PS_PROCESS_BA & SHUFFLE_READ)
				uvec4 denorm_c = uvec4(C);
				C = vec4(float((denorm_c.b & 0x7Fu) | (denorm_c.a & 0x80u)));
			#else
				C.ga = C.rg;
			#endif
		// Copy of a 16bit source in to this target
		#elif PS_READ16_SRC
			uvec4 denorm_c = uvec4(C);
			uvec2 denorm_TA = uvec2(vec2(TA.xy) * 255.0f + 0.5f);
			C.rb = vec2(float((denorm_c.r >> 3) | (((denorm_c.g >> 3) & 0x7u) << 5)));
			C.ga = vec2(float((denorm_c.g >> 6) | ((denorm_c.b >> 3) << 2) | (denorm_TA.x & 0x80u)));
		// Write RB part. Mask will take care of the correct destination
		#elif PS_SHUFFLE_ACROSS
			#if(PS_PROCESS_BA == SHUFFLE_READWRITE && PS_PROCESS_RG == SHUFFLE_READWRITE)
				C.br = C.rb;
				C.ag = C.ga;
			#elif(PS_PROCESS_BA & SHUFFLE_READ)
				C.rb = C.bb;
				C.ga = C.aa;
			#else
				C.rb = C.rr;
				C.ga = C.gg;
			#endif // PS_PROCESS_BA
		#endif // PS_SHUFFLE_ACROSS
	#endif // PS_SHUFFLE

	ps_dither(C.rgb, alpha_blend.a);

	// Color clamp/wrap needs to be done after sw blending and dithering
	ps_color_clamp_wrap(C.rgb);

	ps_fbmask(C);

	#if (PS_AFAIL == AFAIL_RGB_ONLY_DSB || PS_AFAIL == AFAIL_RGB_ONLY_TILE_Z) && !PS_NO_COLOR1
		// Use alpha blend factor to determine whether to update A.
		alpha_blend.a = float(atst_pass);
	#endif

	// Output color scaling
	#if !PS_NO_COLOR && HCOL_ON
		HOUT_P vec4 Cout = C;
	#else
		#define Cout C
	#endif
	#if !PS_NO_COLOR
		#if PS_BLEND_FACTOR_IN_ALPHA
			// No dual-source blend unit here. Nothing is keeping this pass's alpha, so hand the
			// blend factor to fixed-function SRC_ALPHA through it instead of a second output.
			o_col0.a = alpha_blend.a;
		#elif PS_RTA_CORRECTION && GS_D1024
			o_col0.a = fma(Cout.a, (1.0f / 128.0f), -8.0f); // (a - 1024) / 128, exact
		#elif PS_RTA_CORRECTION
			o_col0.a = Cout.a / 128.0f;
		#elif GS_D1024
			o_col0.a = fma(Cout.a, (1.0f / 255.0f), -1024.0f * (1.0f / 255.0f)); // (a - 1024) / 255: one rounding, as a / 255
		#else
			o_col0.a = Cout.a / 255.0f;
		#endif
		#if PS_COLCLIP_HW == 1
			o_col0.rgb = vec3(C.rgb / 65535.0f);
		#elif GS_MIXNORM
			o_col0.rgb = clamp(Cout.rgb / 255.0f, 0.0f, 1.0f); // the saturate is the 0..255 clamp
		#elif GS_D1024
			o_col0.rgb = clamp(fma(Cout.rgb, vec3(1.0f / 255.0f), vec3(-1024.0f * (1.0f / 255.0f))), 0.0f, 1.0f); // saturate
		#else
			o_col0.rgb = Cout.rgb / 255.0f;
		#endif
		#if PS_ALPHA_ONLY
			// The colour mask throws the colour away: a constant lets the compiler drop its whole filter and blend.
			o_col0.rgb = vec3(0.0f);
		#endif
		#if !PS_NO_COLOR1
			o_col1 = alpha_blend;
		#endif

		#if PS_STENCIL_COUNTER && !PS_NO_COLOR1
			// Alpha stencil counter (GSFastStencilShadow.h): new A = (Ad * Av) >> 7 with a flat Av of
			// 127 or 130. The blend unit computes Ad * o_col0.a + Ad * o_col1.a (source DST_ALPHA,
			// destination SRC1_ALPHA). The factors are whole 8-bit values because a fixed-point blend
			// unit keeps 8 bits: up is Ad * (1 + 3/255), down is Ad * 252/255, and 128 or 129 leave Ad
			// alone. RGB is kept by its blend factors.
			o_col0 = vec4(0.0f, 0.0f, 0.0f, (vsIn.c.a > 129.5f) ? (3.0f / 255.0f) : 0.0f);
			o_col1 = vec4((vsIn.c.a < 127.5f) ? (252.0f / 255.0f) : 1.0f);
		#endif

		// Alpha test with feedback
		#if PS_AFAIL == AFAIL_FB_ONLY
			if (!atst_pass)
				DISCARD_DEPTH;
		#elif PS_AFAIL == AFAIL_ZB_ONLY
			if (!atst_pass)
				DISCARD_COLOR;
		#elif (PS_AFAIL == AFAIL_RGB_ONLY || PS_AFAIL == AFAIL_RGB_ONLY_SW_Z)
			if (!atst_pass)
			{
				o_col0.a = sample_from_rt().a; // discard alpha
			#if PS_AFAIL == AFAIL_RGB_ONLY_SW_Z
				DISCARD_DEPTH;
			#endif
			}
		#endif
	#endif

	#if PS_ZCLAMP
		input_z = min(input_z, MaxDepthPS);
	#endif
	
	#if AFAIL_KEEPS_DS
	{
		// Only drawn with the GEQUAL test: what the pixel had is not above what it brings (after the floor and the
		// clamp that has to be asked again), so the promise of a lower depth holds and the hardware's test passes.
		float old_z = sample_from_depth();
		#if PS_ZFLOOR || PS_ZCLAMP
		if (input_z < old_z)
			DISCARD;
		#endif
		if (!atst_pass)
			input_z = old_z;
	}
	#endif

	#if PS_AA1 == PS_AA1_TRIANGLE_SW_Z
		if (!bool(vsIn.interior))
			DISCARD_DEPTH; // No depth update for triangle edges.
	#endif
	
	// Writing back color (result already written to o_col0 for non-ROV)
	#if PS_RETURN_COLOR_ROV
		if (!rov_discard_color)
			imageStore(RtImageRov, ivec2(gl_FragCoord.xy), o_col0);
	#endif
	
	// Writing back depth
	#if PS_RETURN_DEPTH
		gl_FragDepth = input_z;
	#elif PS_RETURN_DEPTH_ROV
		if (!rov_discard_depth)
			imageStore(DepthImageRov, ivec2(gl_FragCoord.xy), vec4(input_z, 0, 0, 1.0f));
	#endif

	#if PS_ROV_COLOR || PS_ROV_DEPTH
		endInvocationInterlockARB();
	#endif
#endif // PS_DATE
}

#endif
