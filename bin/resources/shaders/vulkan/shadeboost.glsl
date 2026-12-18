// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

//#version 420 // Keep it for editor detection

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec2 a_tex;

layout(location = 0) out vec2 v_tex;

void main()
{
	gl_Position = vec4(a_pos.x, -a_pos.y, a_pos.z, a_pos.w);
	v_tex = a_tex;
}

#endif

/*
** Contrast, saturation, brightness
** Code of this function is from TGM's shader pack
** http://irrlicht.sourceforge.net/phpBB2/viewtopic.php?t=21057
** TGM's author comment about the license (included in the previous link)
** "do with it, what you want! its total free!
** (but would be nice, if you say that you used my shaders  :wink: ) but not necessary"
*/

#ifdef FRAGMENT_SHADER

// Half-precision colour (tfx.glsl HCOL, the same option): colour at 16 bits; positions stay 32-bit.
#if defined(HALF_COLOR) && HALF_COLOR >= 2
	#define HCOL mediump
#else
	#define HCOL
#endif

layout(push_constant) uniform cb0
{
	vec4 params;
};

layout(set = 0, binding = 0) uniform sampler2D samp0;
layout(location = 0) in vec2 v_tex;
layout(location = 0) out HCOL vec4 o_col0;

// For all settings: 1.0 = 100% 0.5=50% 1.5 = 150%
HCOL vec4 ContrastSaturationBrightness(HCOL vec4 color)
{
    HCOL float brt = params.x;
    HCOL float con = params.y;
    HCOL float sat = params.z;
    HCOL float gam = params.w;

    // Increase or decrease these values to adjust r, g and b color channels separately
    const float AvgLumR = 0.5;
    const float AvgLumG = 0.5;
    const float AvgLumB = 0.5;

    const HCOL vec3 LumCoeff = vec3(0.2125, 0.7154, 0.0721);

    HCOL vec3 AvgLumin = vec3(AvgLumR, AvgLumG, AvgLumB);
    HCOL vec3 brtColor = color.rgb * brt;
    HCOL float dot_intensity = dot(brtColor, LumCoeff);
    HCOL vec3 intensity = vec3(dot_intensity, dot_intensity, dot_intensity);
    HCOL vec3 satColor = mix(intensity, brtColor, sat);
    HCOL vec3 conColor = mix(AvgLumin, satColor, con);

    HCOL vec3 csb = conColor;
    // Gamma 1 (the default) is no change: skip the pow, three log/exp pairs at 32 bits on Bifrost even for halves.
    if (gam != 1.0)
    {
        HCOL float inv_gam = 1.0 / gam;
        csb = pow(csb, vec3(inv_gam));
    }
    color.rgb = csb;
    return color;
}


void main()
{
    HCOL vec4 c = texture(samp0, v_tex);
    o_col0 = ContrastSaturationBrightness(c);
}


#endif
