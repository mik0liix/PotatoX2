// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Common/GSDevice.h"

#include <array>
#include <atomic>
#include <vector>

/// Since the process started: pairs held, draws they became, first draws that went out without a second ("twin=").
extern std::atomic<u64> g_twin_draws[3];

/// Twin targets. The GS writes one colour buffer per draw, so a game that wants two values per pixel (a colour and a
/// mask, a light and a normal) draws every piece of the scene twice, into two buffers over one depth buffer:
///
///   A  T1 <- piece     depth tested and written
///   B  T2 <- piece     the same vertices again, opaque
///   A' T1 <- the next piece, B' T2 <- the next piece, ...
///
/// Every switch of target is a render pass of its own, and on a tiling GPU a pass reads its tiles from memory and
/// writes them back. Here the pieces are held and drawn as all the A's, then all the B's: two passes, and pieces of one
/// state become one draw.
///
/// Exact because
///   - T1 is written by A's alone and T2 by B's alone, each in the game's order, and nothing drawn here samples T1, T2
///     or the depth buffer, so only the depth a B is tested against changes: the depth after every A of the run instead
///     of the depth after its own A;
///   - a B has its A's positions, depth, scissor and transform, and no pixel of an A is dropped after the depth test, so
///     after A the depth D at a pixel is at least the depth of each of the piece's fragments there. B (GEQUAL) then
///     passes exactly for its fragments at D, and a depth written by it is the D that is there already;
///   - depth only grows inside a run (every A tests GREATER or GEQUAL). Take the last B fragment that passed in the
///     game's order. No later A passed at this pixel, or its B would have passed too; so the depth it met is the final
///     one, and it passes here as well. Every later B fragment failed against that same depth, and fails here;
///   - the B's of a run write the same channels without blending, so the last fragment that passes is what remains.
///
/// An A whose B does not come would cover the earlier B's where the game left them visible. It is therefore not drawn
/// with the run: the A's before it, the B's, then this A, which is the game's order.
///
/// Nothing says in advance that a B follows, so it is learned: once a pair went by, draws into its first target over its
/// depth buffer wait for a second one, until several in a row waited for nothing.
///
/// The class only queues. GSDevice asks it about every draw before anything else holds one (GSDevice::TwinTargetsTake),
/// and FlushDeferredDraws() emits it, so whatever looks at a texture a held draw uses finds it drawn.
class GSTwinTargets
{
public:
	/// 16-bit indices.
	static constexpr u32 MAX_RECORD_VERTICES = 60000;
	/// Draws held on one side at most, and vertices held in all.
	static constexpr u32 MAX_RECORDS = 1024;
	static constexpr u32 MAX_VERTICES = 131072;
	/// A target pair is forgotten after this many first draws in a row without a second.
	static constexpr u32 MAX_MISSES = 8;

	enum class Answer
	{
		NotMine,  ///< Not a draw to hold: nothing is held here.
		Held,     ///< Taken.
		Opens,    ///< Would start a run: call Open() with it once everything deferred elsewhere was emitted.
		EndsRun,  ///< Does not continue the open run: emit it, then ask again.
	};

	/// Why a run ended, for DEBUG_ARMSX2_TWINSTAT.
	enum Why : u32
	{
		Outside,         ///< something else asked for the held draws
		SecondState,     ///< the draw after a first cannot be a second (blending, depth test, barriers, ...)
		SecondTarget,    ///< it goes to another target than the run's seconds, or to one a held draw uses
		SecondReads,     ///< it samples the first target
		SecondMask,      ///< it writes other channels than the seconds before
		SecondPending,   ///< its target has a clear or an invalidation pending
		SecondSurface,   ///< another size, scissor, transform or position shader than its first
		SecondVertices,  ///< other vertices or indices
		FirstTarget,     ///< the draw after a pair goes to other targets than the run's firsts
		FirstState,      ///< it cannot be a first
		FirstReads,      ///< it samples the second target
		Full,
		WhyCount
	};

	Answer Offer(const GSHWDrawConfig& config);
	void Open(const GSHWDrawConfig& config);

	bool IsOpen() const { return m_open; }
	bool References(const GSTexture* tex) const;

	/// Hands the held draws to `draw` in the order above and closes the run. The configurations point into this class.
	template <typename F>
	void Emit(F&& draw)
	{
		if (!m_open)
			return;
		m_open = false;
		CountEnd();
		if (m_waiting)
			SplitLast();
		for (Side& side : m_sides)
		{
			for (Record& r : side.records)
			{
				if (r.nindices == 0)
					continue;
				r.config.verts = side.verts.data() + r.vertex;
				r.config.nverts = r.nverts;
				r.config.indices = side.indices.data() + r.index;
				r.config.nindices = r.nindices;
				draw(r.config);
				g_twin_draws[1].fetch_add(1, std::memory_order_relaxed);
			}
		}
		if (m_waiting)
		{
			m_last.verts = m_last_verts.data();
			m_last.nverts = static_cast<u32>(m_last_verts.size());
			m_last.indices = m_last_indices.data();
			m_last.nindices = static_cast<u32>(m_last_indices.size());
			draw(m_last);
			g_twin_draws[2].fetch_add(1, std::memory_order_relaxed);
			Missed();
		}
		g_twin_draws[0].fetch_add(m_pairs, std::memory_order_relaxed);
		Drop();
	}

	/// Forgets what is held without drawing it.
	void Drop();

	/// The conditions, public for the tests.
	static bool CanBeFirst(const GSHWDrawConfig& c);
	static bool CanBeSecond(const GSHWDrawConfig& c);
	/// Whether b (a second) puts its fragments where a (a first) did, at the same depth.
	static bool SameSurface(const GSHWDrawConfig& a, const GSHWDrawConfig& b);
	/// Whether two draws of one side may be one draw, scissors and vertices aside.
	static bool SameState(const GSHWDrawConfig& a, const GSHWDrawConfig& b);
	/// Whether the scissor takes nothing from the draw but what lies outside the target.
	static bool ScissorIsIdle(const GSHWDrawConfig& c);

private:
	struct Record
	{
		GSHWDrawConfig config; ///< verts and indices are set in Emit()
		u32 vertex, nverts;    ///< in the side's vectors
		u32 index, nindices;
		bool idle_scissor;     ///< of every draw in it
	};
	struct Side
	{
		std::vector<Record> records;
		std::vector<GSVertex> verts;
		std::vector<u16> indices; ///< relative to the record's first vertex
	};
	/// Where pairs were seen: the first draw's target and depth buffer.
	struct Place
	{
		const GSTexture* rt = nullptr;
		const GSTexture* ds = nullptr;
		u32 misses = 0;
	};
	/// What the last record of the first side was before the last first draw joined it.
	struct Undo
	{
		bool joined;
		u32 nverts, nindices;
		GSVector4i scissor, drawarea;
		bool idle_scissor;
	};

	static bool Plain(const GSHWDrawConfig& c);
	Place* Find(const GSHWDrawConfig& c);
	void Missed();
	bool HasRoom(const GSHWDrawConfig& c) const;
	bool Append(Side& side, const GSHWDrawConfig& c);
	void AddFirst(const GSHWDrawConfig& c);
	void SplitLast();
	bool MatchesWaiting(const GSHWDrawConfig& c) const;
	/// Whether the draw continues the open run: WhyCount, or what is against it.
	Why Against(const GSHWDrawConfig& c) const;
	void CountEnd();

	Why m_why = Outside; ///< why the open run is about to end
	bool m_open = false;
	bool m_waiting = false; ///< the last first draw has no second yet
	u32 m_pairs = 0;
	std::array<Side, 2> m_sides;
	GSTexture* m_rt2 = nullptr; ///< the second target (nullptr: no second came yet)
	Undo m_undo{};
	GSHWDrawConfig m_last; ///< the last first draw, as it came
	std::vector<GSVertex> m_last_verts;
	std::vector<u16> m_last_indices;

	std::array<Place, 4> m_places{};
	u32 m_place_next = 0;
	/// The draw before this one, if it could be a first: only compared, never followed.
	const GSTexture* m_prev_rt = nullptr;
	const GSTexture* m_prev_ds = nullptr;
	u32 m_prev_nverts = 0, m_prev_nindices = 0;
};
