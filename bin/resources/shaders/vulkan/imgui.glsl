// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Half-precision colour (tfx.glsl HCOL, the same option): the colour at 16 bits, the texture position 32-bit.
#if defined(HALF_COLOR) && HALF_COLOR >= 2
	#define HCOL mediump
#else
	#define HCOL
#endif

#ifdef VERTEX_SHADER

layout(location = 0) in vec2 Position;
layout(location = 1) in vec2 UV;
layout(location = 2) in vec4 Color;

layout(push_constant) uniform PushConstants
{
	vec2 uScale;
	vec2 uTranslate;
};

layout(location = 0) out vec2 Frag_UV;
layout(location = 1) out HCOL vec4 Frag_Color;

void vs_main()
{
	Frag_UV = UV;
	Frag_Color = Color;
	gl_Position = vec4(Position * uScale + uTranslate, 0.0f, 1.0f);
}

#endif

#ifdef FRAGMENT_SHADER

layout(binding = 0) uniform sampler2D Texture;

layout(location = 0) in vec2 Frag_UV;
layout(location = 1) in HCOL vec4 Frag_Color;

layout(location = 0) out HCOL vec4 Out_Color;

void ps_main()
{
	HCOL vec4 t = texture(Texture, Frag_UV.st);
	Out_Color = Frag_Color * t;
}

#endif
