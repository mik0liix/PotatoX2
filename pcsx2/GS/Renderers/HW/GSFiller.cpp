// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/HW/GSFiller.h"

#include "common/HostSys.h"
#include "common/Threading.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace GSFiller
{
	std::atomic<int> g_at{0};

	namespace
	{
		// The picture the motion is measured on: small enough that a block is worth 32 of the PS2's pixels.
		constexpr int W = 128, H = 112, B = 8, R = 12, NEAR = 3;
		using Small = std::array<u8, W * H>;

		struct Point
		{
			float x, y, u, v; // here in the later picture, there in the earlier; -0.5..0.5
		};

		u32 Sad(const u8* a, const u8* b)
		{
#if defined(__aarch64__) || defined(_M_ARM64)
			uint16x8_t s = vdupq_n_u16(0);
			for (int i = 0; i < B; i++)
				s = vabal_u8(s, vld1_u8(a + i * W), vld1_u8(b + i * W));
			return vaddvq_u16(s);
#else
			u32 s = 0;
			for (int i = 0; i < B; i++)
				for (int j = 0; j < B; j++)
					s += std::abs(a[i * W + j] - b[i * W + j]);
			return s;
#endif
		}

		using Motion = std::array<double, 8>; // u = (0 x + 1 y + 2) / (6 x + 7 y + 1), v = (3 x + 4 y + 5) / the same

		/// `near`: the motion before this one, looked for close to it; none: everywhere, for every second block.
		void Match(const Small& was, const Small& is, const Motion* near, std::vector<Point>& out)
		{
			out.clear();
			for (int y = 4; y + B <= H - 4; y += B)
			{
				for (int x = 4 + (near ? 0 : (y / B & 1) * B); x + B <= W - 4; x += near ? B : 2 * B)
				{
					const u8* const block = &is[y * W + x];
					u32 sum = 0, detail = 0;
					for (int i = 0; i < B; i++)
						for (int j = 0; j < B; j++)
							sum += block[i * W + j];
					const int mean = static_cast<int>(sum / (B * B));
					for (int i = 0; i < B; i++)
						for (int j = 0; j < B; j++)
							detail += std::abs(block[i * W + j] - mean);
					if (detail < 4 * B * B)
						continue; // nothing to hold on to
					u32 cost[2 * R + 1][2 * R + 1];
					const float cx = static_cast<float>(x + B / 2) / W - 0.5f, cy = static_cast<float>(y + B / 2) / H - 0.5f;
					int y0 = std::max(-R, -y), y1 = std::min(R, H - B - y), x0 = std::max(-R, -x), x1 = std::min(R, W - B - x);
					if (near)
					{
						const Motion& m = *near;
						const double d = m[6] * cx + m[7] * cy + 1.0;
						const int gx = static_cast<int>(std::lround(((m[0] * cx + m[1] * cy + m[2]) / d - cx) * W));
						const int gy = static_cast<int>(std::lround(((m[3] * cx + m[4] * cy + m[5]) / d - cy) * H));
						x0 = std::max(x0, gx - NEAR), x1 = std::min(x1, gx + NEAR), y0 = std::max(y0, gy - NEAR), y1 = std::min(y1, gy + NEAR);
						if (x1 - x0 < 2 || y1 - y0 < 2)
							continue;
					}
					u32 best = ~0u;
					int bx = x0, by = y0;
					for (int dy = y0; dy <= y1; dy++)
					{
						for (int dx = x0; dx <= x1; dx++)
						{
							const u32 c = Sad(block, &was[(y + dy) * W + x + dx]);
							cost[dy + R][dx + R] = c;
							// Of equals the shortest way.
							if (c < best || (c == best && std::abs(dx) + std::abs(dy) < std::abs(bx) + std::abs(by)))
								best = c, bx = dx, by = dy;
						}
					}
					if (best * 2 > detail || bx == x0 || bx == x1 || by == y0 || by == y1)
						continue;
					const auto between = [best](u32 l, u32 r) {
						const float q = static_cast<float>(l) - 2.0f * static_cast<float>(best) + static_cast<float>(r);
						return q <= 0.0f ? 0.0f : std::clamp(0.5f * (static_cast<float>(l) - static_cast<float>(r)) / q, -0.5f, 0.5f);
					};
					const float fx = static_cast<float>(bx) + between(cost[by + R][bx + R - 1], cost[by + R][bx + R + 1]);
					const float fy = static_cast<float>(by) + between(cost[by + R - 1][bx + R], cost[by + R + 1][bx + R]);
					out.push_back({cx, cy, cx + fx / W, cy + fy / H});
				}
			}
		}

		bool Solve(double m[8][9], Motion& out)
		{
			for (int c = 0; c < 8; c++)
			{
				int p = c;
				for (int r = c + 1; r < 8; r++)
					if (std::abs(m[r][c]) > std::abs(m[p][c]))
						p = r;
				if (std::abs(m[p][c]) < 1e-12)
					return false;
				std::swap_ranges(m[c], m[c] + 9, m[p]);
				for (int r = 0; r < 8; r++)
				{
					if (r == c)
						continue;
					const double f = m[r][c] / m[c][c];
					for (int k = c; k < 9; k++)
						m[r][k] -= f * m[c][k];
				}
			}
			for (int c = 0; c < 8; c++)
				out[c] = m[c][8] / m[c][c];
			return true;
		}

		void Rows(const Point& p, double a[2][9])
		{
			const double x = p.x, y = p.y, u = p.u, v = p.v;
			const double r0[9] = {x, y, 1, 0, 0, 0, -u * x, -u * y, u}, r1[9] = {0, 0, 0, x, y, 1, -v * x, -v * y, v};
			std::memcpy(a[0], r0, sizeof(r0));
			std::memcpy(a[1], r1, sizeof(r1));
		}

		bool Agrees(const Motion& m, const Point& p)
		{
			const double d = m[6] * p.x + m[7] * p.y + 1.0;
			if (d < 0.2)
				return false;
			const double ex = ((m[0] * p.x + m[1] * p.y + m[2]) / d - p.u) * W, ey = ((m[3] * p.x + m[4] * p.y + m[5]) / d - p.v) * H;
			return ex * ex + ey * ey < 0.75 * 0.75;
		}

		/// The motion most of the points agree on, and how many do.
		float Fit(const std::vector<Point>& points, Motion& out)
		{
			const size_t n = points.size();
			size_t most = 0;
			u32 seed = 12345;
			for (int round = 0; round < 60; round++)
			{
				double m[8][9];
				for (int i = 0; i < 4; i++)
				{
					seed = seed * 1664525u + 1013904223u;
					Rows(points[(seed >> 8) % n], &m[i * 2]);
				}
				Motion t;
				if (!Solve(m, t))
					continue;
				const size_t count = std::count_if(points.begin(), points.end(), [&t](const Point& p) { return Agrees(t, p); });
				if (count > most)
					most = count, out = t;
			}
			if (most < 12)
				return 0.0f;
			for (int round = 0; round < 3; round++)
			{
				double m[8][9] = {};
				for (const Point& p : points)
				{
					if (!Agrees(out, p))
						continue;
					double a[2][9];
					Rows(p, a);
					for (const auto& r : a)
						for (int i = 0; i < 8; i++)
							for (int j = 0; j < 9; j++)
								m[i][j] += r[i] * r[j];
				}
				Motion t;
				if (!Solve(m, t))
					break;
				const size_t count = std::count_if(points.begin(), points.end(), [&t](const Point& p) { return Agrees(t, p); });
				if (count < most)
					break;
				most = count, out = t;
			}
			return static_cast<float>(most) / static_cast<float>(n);
		}

		/// Where the corners went, a vsync.
		using Corners = std::array<std::array<double, 2>, 4>;
		constexpr double kCorner[4][2] = {{-0.5, -0.5}, {0.5, -0.5}, {-0.5, 0.5}, {0.5, 0.5}};
		Corners Went(const Motion& m, int step)
		{
			Corners c;
			for (int i = 0; i < 4; i++)
			{
				const double x = kCorner[i][0], y = kCorner[i][1], d = (m[6] * x + m[7] * y + 1.0) * step;
				c[i] = {(m[0] * x + m[1] * y + m[2]) / d - x / step, (m[3] * x + m[4] * y + m[5]) / d - y / step};
			}
			return c;
		}

		/// What the last two motions agree on: a blow shakes the picture up in one and down in the next, and carried on that is
		/// the wrong way each time. Opposite ways: none; else the later, at most twice the one before.
		bool Agreed(const Corners& now, const Corners& before, int step, Motion& out)
		{
			double m[8][9];
			for (int i = 0; i < 4; i++)
			{
				double to[2];
				for (int k = 0; k < 2; k++)
				{
					const double a = now[i][k], b = before[i][k];
					to[k] = kCorner[i][k] + (a * b <= 0.0 ? 0.0 : std::copysign(std::min(std::abs(a), 2.0 * std::abs(b)), a)) * step;
				}
				const double x = kCorner[i][0], y = kCorner[i][1];
				const double rows[2][9] = {{x, y, 1, 0, 0, 0, -to[0] * x, -to[0] * y, to[0]}, {0, 0, 0, x, y, 1, -to[1] * x, -to[1] * y, to[1]}};
				std::memcpy(m[i * 2], rows, sizeof(rows));
			}
			return Solve(m, out);
		}

		// The measuring thread
		std::thread s_thread;
		std::mutex s_mutex;
		std::condition_variable s_cv;
		bool s_quit = false, s_work = false;
		Small s_was, s_is;
		u32 s_job = 0, s_done = 0; // numbers of the later picture
		int s_job_step = 2, s_done_step = 2; // vsyncs between the two
		bool s_good = false;
		Motion s_motion;

		void Measure()
		{
			Threading::SetNameOfCurrentThread("Filler motion");
			std::vector<Point> points;
			Motion last = {};
			bool known = false;
			Corners before = {};
			u32 before_job = 0; // whose motion that is
			std::unique_lock lock(s_mutex);
			for (;;)
			{
				s_cv.wait(lock, [] { return s_quit || s_work; });
				if (s_quit)
					return;
				s_work = false;
				const u32 job = s_job;
				const int step = s_job_step;
				const Small was = s_was, is = s_is;
				lock.unlock();
				Motion motion = {};
				float share = 0.0f;
				if (known)
				{
					Match(was, is, &last, points);
					share = points.size() >= 20 ? Fit(points, motion) : 0.0f;
				}
				if (share < 0.7f)
				{
					Match(was, is, nullptr, points);
					share = points.size() >= 20 ? Fit(points, motion) : 0.0f;
				}
				known = share >= 0.7f;
				last = motion;
				bool agreed = false;
				if (known)
				{
					const Corners now = Went(motion, step);
					agreed = before_job != 0 && before_job + 1 == job && Agreed(now, before, step, motion);
					before = now;
					before_job = job;
				}
				lock.lock();
				s_done = job;
				s_done_step = step;
				s_motion = motion;
				s_good = agreed;
			}
		}

		// The GS thread's side. Two sheets: the scene of the next picture is drawn while the last one is still on the screen.
		// The left half of a sheet is the world without the status bar, the right half the finished picture.
		struct Sheet
		{
			GSTexture* tex = nullptr;
			bool good = false; // nothing was drawn over the whole picture after the world was taken
			u32 number = 0;
			u32 block = 0; // where the game drew it
		};
		// A game draws a frame in one place and copies it to where the display reads, often only at the start of the next frame:
		// a vsync in between shows the frame before. So a world waits until its own frame is copied.
		Sheet s_sheet[3];
		int s_taken = -1; // drawn, not copied to the display yet
		int s_finished = -1; // the last one copied
		int s_shown = -1; // on the screen
		bool s_new_finished = false; // since the last picture
		u32 s_worlds = 0; // number of the last one taken
		u32 s_frame = 8, s_took_in = 0; // scenes, and the one it was taken in
		u32 s_took_at = 0; // vsync
		u32 s_draws = 0, s_draws_before = 0; // of this frame, and of the one before
		u32 s_cleared_in = 0; // the last scene after which the depth was cleared once more
		bool s_done_scene = false; // that clear was seen, the world is not taken yet
		GSVector2i s_size = {};
		GSTexture* s_half = nullptr;
		GSTexture* s_small = nullptr;
		struct Read
		{
			std::unique_ptr<GSDownloadTexture> tex;
			u32 picture = 0; // 0: free
			int step = 0;
		};
		Read s_reads[3]; // the GPU may be more than a picture behind
		Small s_last;
		u32 s_last_picture = 0;
		u32 s_picture = 0; // on the screen

		// Where in the frame the status bar begins: at the last change from the scene to small textured draws without depth.
		// The number of such changes is learned from the frame before.
		int s_changes = 0, s_learned = 0;
		bool s_scene = true;

		int s_repeats = 0;
		u32 s_vsync = 0, s_shown_at = 0;
		bool s_live = false; // the last picture has a sheet
		GSVector4 s_uv, s_rect;
		bool s_filled = false; // this gap has its filler
		const GSTexture* s_took_from = nullptr; // only compared

		void Finish()
		{
			s_finished = std::exchange(s_taken, -1);
			s_took_from = nullptr;
			s_new_finished = s_finished >= 0;
		}

		void Drop()
		{
			for (Sheet& s : s_sheet)
			{
				if (s.tex)
					g_gs_device->Recycle(s.tex);
				s = {};
			}
			if (s_half)
				g_gs_device->Recycle(s_half);
			if (s_small)
				g_gs_device->Recycle(s_small);
			s_half = s_small = nullptr;
			for (Read& r : s_reads)
				r = {};
			s_size = {};
			s_last_picture = 0;
			s_live = s_new_finished = false;
			s_taken = s_finished = s_shown = -1;
			s_took_from = nullptr;
		}

		bool Make(const GSVector2i& size)
		{
			if (s_size.x == size.x && s_size.y == size.y && s_small)
				return true;
			Drop();
			for (Sheet& s : s_sheet)
				s.tex = g_gs_device->CreateRenderTarget(size.x * 2, size.y, GSTexture::Format::Color, true, true);
			s_half = g_gs_device->CreateRenderTarget(W * 2, H * 2, GSTexture::Format::Color, true, true);
			s_small = g_gs_device->CreateRenderTarget(W, H, GSTexture::Format::Color, true, true);
			bool reads = true;
			for (Read& r : s_reads)
				reads &= !!(r.tex = g_gs_device->CreateDownloadTexture(W, H, GSTexture::Format::Color));
			if (!s_sheet[0].tex || !s_sheet[1].tex || !s_sheet[2].tex || !s_half || !s_small || !reads)
			{
				Drop();
				return false;
			}
			s_size = size;
			if (!s_thread.joinable())
			{
				s_quit = false;
				s_thread = std::thread(Measure);
			}
			return true;
		}

		/// A small picture has arrived: to the measuring thread with the one before.
		void Take(Read& r)
		{
			if (!r.tex->Map(GSVector4i(0, 0, W, H)))
				return;
			Small now;
			for (int y = 0; y < H; y++)
			{
				const u8* const row = r.tex->GetMapPointer() + static_cast<size_t>(y) * r.tex->GetMapPitch();
				for (int x = 0; x < W; x++)
					now[y * W + x] = static_cast<u8>((row[x * 4] * 5u + row[x * 4 + 1] * 9u + row[x * 4 + 2] * 2u) >> 4);
			}
			r.tex->Unmap();
			if (s_last_picture != 0 && s_last_picture + 1 == r.picture)
			{
				std::unique_lock lock(s_mutex);
				s_was = s_last;
				s_is = now;
				s_job = r.picture;
				s_job_step = r.step;
				s_work = true;
				s_cv.notify_one();
			}
			s_last = now;
			s_last_picture = r.picture;
		}

		void Collect()
		{
			for (;;)
			{
				Read* first = nullptr;
				for (Read& r : s_reads)
					if (r.picture != 0 && (!first || r.picture < first->picture))
						first = &r;
				if (!first)
					return;
				if (!first->tex->Poll())
				{
					g_gs_device->NoteFinishedWork();
					if (!first->tex->Poll())
						return;
				}
				Take(*first);
				first->picture = 0;
			}
		}
	} // namespace

	namespace
	{
		/// The world is complete in `rt`: a copy of it, and a small one for its motion.
		void TakeWorld(GSTexture* rt, u32 block)
		{
			if (s_size.x == 0 || rt->GetWidth() < s_size.x || rt->GetHeight() < s_size.y)
				return;
			const bool again = s_taken >= 0 && s_took_in == s_frame;
			if (s_taken < 0)
			{
				s_taken = 0;
				while (s_taken == s_shown || s_taken == s_finished)
					s_taken++;
			}
			Sheet& to = s_sheet[s_taken];
			const float w = static_cast<float>(s_size.x), h = static_cast<float>(s_size.y);
			g_gs_device->StretchRectAuto(rt, GSVector4(0.0f, 0.0f, w / rt->GetWidth(), h / rt->GetHeight()), to.tex, GSVector4(0.0f, 0.0f, w, h), Filter::Nearest);
			to.good = true;
			to.block = block;
			s_took_from = rt;
			s_took_in = s_frame;
			if (again)
				return;
			to.number = ++s_worlds;
			// Its motion is wanted as early as can be: the display may still show the frame before.
			const int step = std::clamp(static_cast<int>(s_vsync - s_took_at), 1, 6);
			s_took_at = s_vsync;
			const auto free = std::find_if(std::begin(s_reads), std::end(s_reads), [](const Read& r) { return r.picture == 0; });
			if (free == std::end(s_reads))
				return;
			g_gs_device->StretchRectAuto(to.tex, GSVector4(0.0f, 0.0f, 0.5f, 1.0f), s_half, GSVector4(0.0f, 0.0f, W * 2.0f, H * 2.0f), Filter::Biln);
			g_gs_device->StretchRectAuto(s_half, s_small, Filter::Biln);
			free->tex->CopyFromTexture(GSVector4i(0, 0, W, H), s_small, GSVector4i(0, 0, W, H), 0, true);
			free->picture = to.number;
			free->step = step;
		}
	} // namespace

	void SeeDraw(Draw kind, GSTexture* rt, const GSTexture* from, u32 block)
	{
		if (kind == Draw::SceneStart)
		{
			// Only frames that had a scene teach: a movie or a menu has none.
			s_learned = s_changes;
			s_changes = 0;
			s_scene = true;
			s_draws_before = std::exchange(s_draws, 0);
			s_done_scene = false;
			s_frame++;
			// The vsync of a gap follows its picture at once when the GS is behind, so what the GPU has finished is looked for
			// here and at the status bar too: the motion of the picture before is then known by the time it is needed.
			if (s_size.x != 0)
				Collect();
			return;
		}
		// Many games clear the depth once more when the scene is done, and draw the status bar on that: the exact place. Early in
		// a frame it is another thing, a sky behind the scene.
		if (kind == Draw::DepthClear && s_cleared_in != s_frame && s_draws * 2 > s_draws_before && s_draws > 8)
		{
			s_done_scene = true;
			s_cleared_in = s_frame;
		}
		if (!rt)
			return;
		if (std::exchange(s_done_scene, false))
		{
			if (s_size.x != 0)
				Collect();
			TakeWorld(rt, block);
		}
		s_draws++;
		if (kind == Draw::DepthClear)
			return;
		if (kind != Draw::Overlay)
		{
			s_scene = true;
			if (kind == Draw::Whole && s_took_from)
			{
				if (from == s_took_from && rt != from)
					Finish(); // the finished frame goes to where the display reads
				else if (rt == s_took_from && s_taken >= 0)
					s_sheet[s_taken].good = false; // an effect over the whole picture after the world was taken: that is no longer the world
			}
			return;
		}
		// Without such a clear: the last change from the scene to small draws without depth, counted in the frame before.
		if (!std::exchange(s_scene, false))
			return;
		s_changes++;
		if (s_size.x != 0)
			Collect();
		if (s_changes < s_learned || s_frame - s_cleared_in <= 3) // (a shadow map cleared on its own counts as a scene too)
			return;
		TakeWorld(rt, block);
	}

	void NewPicture(GSTexture* picture, const GSVector4& src_uv, const GSVector4& draw_rect, const std::array<u32, 2>& blocks)
	{
		s_vsync++;
		s_shown_at = s_vsync;
		s_repeats = 0;
		s_filled = false;
		s_live = false;
		s_uv = src_uv;
		s_rect = draw_rect;
		if (!picture || !Make(picture->GetSize()))
			return;
		Collect();
		// A game that has the display read where it draws, two places in turn: its frame is finished once that place is shown.
		// (within a row of pages: fields and scrolling start a few lines further on)
		if (s_taken >= 0 && std::any_of(blocks.begin(), blocks.end(), [](u32 b) { return b != ~0u && std::abs(static_cast<s64>(b) - s_sheet[s_taken].block) < 256; }))
			Finish();
		if (!std::exchange(s_new_finished, false) || !s_sheet[s_finished].good)
			return;
		s_shown = s_finished;
		Sheet& s = s_sheet[s_shown];
		s_picture = s.number;
		const float w = static_cast<float>(s_size.x), h = static_cast<float>(s_size.y);
		g_gs_device->StretchRectAuto(picture, GSVector4(0.0f, 0.0f, 1.0f, 1.0f), s.tex, GSVector4(w, 0.0f, w * 2.0f, h), Filter::Nearest);
		s_live = true;
	}

	bool Repeat()
	{
		s_vsync++;
		if (!s_live)
			return false;
		Collect();
		// One for a gap, at the first chance from the n-th vsync on.
		if (++s_repeats < g_at.load(std::memory_order_relaxed) || s_filled)
			return false;
		std::unique_lock lock(s_mutex);
		// The motion up to the picture before will do: it changes little in one.
		if (s_done == 0 || s_done + 1 < s_picture || !s_good)
			return false;
		// Where the world stands still the picture on the screen is the filler.
		const Motion& m = s_motion;
		double most = 0.0;
		for (const double x : {-0.5, 0.5})
		{
			for (const double y : {-0.5, 0.5})
			{
				const double d = m[6] * x + m[7] * y + 1.0;
				most = std::max({most, std::abs((m[0] * x + m[1] * y + m[2]) / d - x), std::abs((m[3] * x + m[4] * y + m[5]) / d - y)});
			}
		}
		if (most * 512.0 < 1.5)
			return false;
		// Last, it may wait a little for the picture before to be handed over (not with the motion thread shut out).
		lock.unlock();
		if (!g_gs_device->CanPresentNow())
			return false;
		s_filled = true;
		return true;
	}

	void Show()
	{
		Motion m;
		int step;
		{
			std::unique_lock lock(s_mutex);
			m = s_motion;
			step = s_done_step;
		}
		float f[8];
		std::copy(m.begin(), m.end(), f);
		// As far as the world moved in the vsyncs since the picture came, never further than it did between the last two, and
		// of that 70%: the motion is a guess, mostly a picture old, and going too far is seen more than not far enough (recorded
		// GoW2, 19 gaps: pixels plainly wrong 13.1% without a filler, 10.7% all the way, 8.7% at 70%).
		const float part = 0.7f * std::min(1.0f, static_cast<float>(s_vsync - s_shown_at) / static_cast<float>(step));
		g_gs_device->PresentFiller(s_sheet[s_shown].tex, s_uv, s_rect, f, part);
	}

	bool HoldsAnything()
	{
		return s_size.x != 0;
	}

	void Release()
	{
		if (s_thread.joinable())
		{
			{
				std::unique_lock lock(s_mutex);
				s_quit = true;
				s_cv.notify_one();
			}
			s_thread.join();
			s_work = false;
			s_done = 0;
			s_good = false;
		}
		if (g_gs_device)
			Drop();
	}
} // namespace GSFiller
