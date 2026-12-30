// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Common/GSDevice.h"

#include <array>
#include <atomic>
#include <vector>

/// Since the process started: alpha layers drawn within the draw before, draws held for one that did not come ("alay=").
extern std::atomic<u64> g_alpha_layers[2];

/// A surface drawn once more only to set the target's alpha:
///
///   X  the piece       opaque, or blended without looking at alpha; depth tested GEQUAL
///   C  A <- a constant the same triangles again, no texture, colour not written
///
/// (The GS cannot give a draw's texture and its stored alpha two different alphas.) A GPU can: X writes C's alpha
/// instead of its own, and C is not drawn.
///
/// Exact because
///   - C has X's positions, indices, scissor, transform and depth state. If the depth is written, X leaves the greatest
///     depth of its fragments and of what was there, and C passes at the pixels where that is one of its own depths,
///     which are the pixels where X passed. If it is not, both meet the same depths. So C writes where X wrote;
///   - C's alpha is one number for the whole draw, so it does not matter which of its fragments is the last;
///   - X's own alpha is lost under C's, and nothing in X's blending reads it: no factor is an alpha of the target or
///     the first output's.
///
/// Nothing says in advance that a C follows: once one went by, draws with its X's shader wait for the next draw, until
/// several in a row waited for nothing.
class GSAlphaLayer
{
public:
	static constexpr u32 MAX_MISSES = 8;

	bool IsHolding() const { return m_open; }
	bool References(const GSTexture* tex) const
	{
		return m_open && tex && (tex == m_x.rt || tex == m_x.ds || tex == m_x.tex || tex == m_x.pal);
	}
	/// The held draw becomes both layers if this is its alpha layer.
	bool Join(const GSHWDrawConfig& c);
	/// Whether the draw should wait for the next one. Learns from the draws that go by.
	bool Expects(const GSHWDrawConfig& c);
	void Hold(const GSHWDrawConfig& c);
	/// Hands the held draw to `draw`.
	template <typename F>
	void Emit(F&& draw)
	{
		if (!m_open)
			return;
		m_open = false;
		Point();
		draw(m_x);
	}
	void Drop() { m_open = false; }

private:
	struct Shape
	{
		GSHWDrawConfig::PSSelector ps;
		u32 misses = 0;
		bool used = false;
	};

	static bool CanBeFirst(const GSHWDrawConfig& c);
	static bool IsAlphaOnly(const GSHWDrawConfig& c);
	static bool SameSurface(const GSHWDrawConfig& x, const GSHWDrawConfig& c);
	Shape* ShapeOf(const GSHWDrawConfig::PSSelector& ps);
	void Point();

	GSHWDrawConfig m_x;
	std::vector<GSVertex> m_verts;
	std::vector<u16> m_indices;
	bool m_open = false;
	bool m_joined = false;

	std::array<Shape, 8> m_shapes;
	u32 m_shape_next = 0;
	/// The draw before, if a layer could follow it.
	GSHWDrawConfig::PSSelector m_last_ps;
	u64 m_last_first = 0, m_last_end = 0;
	u32 m_last_nverts = 0, m_last_nindices = 0;
};
