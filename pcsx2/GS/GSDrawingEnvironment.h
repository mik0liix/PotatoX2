// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include <bit>
#include <cstddef>
#include <cstring>
#if defined(_M_ARM64) || defined(__aarch64__)
#include <arm_neon.h>
#endif

class alignas(32) GSDrawingEnvironment
{
public:
	GIFRegPRIM       PRIM;
	GIFRegPRMODE     PRMODE;
	GIFRegPRMODECONT PRMODECONT;
	GIFRegTEXCLUT    TEXCLUT;
	GIFRegSCANMSK    SCANMSK;
	GIFRegTEXA       TEXA;
	GIFRegFOGCOL     FOGCOL;
	GIFRegDIMX       DIMX;
	GIFRegDTHE       DTHE;
	GIFRegCOLCLAMP   COLCLAMP;
	GIFRegPABE       PABE;
	GIFRegBITBLTBUF  BITBLTBUF;
	GIFRegTRXDIR     TRXDIR;
	GIFRegTRXPOS     TRXPOS;
	GIFRegTRXREG     TRXREG;
	GSDrawingContext CTXT[2];

	void Reset();

	void Dump(const std::string& filename) const;
};

// Copies a whole drawing environment as straight-line vector loads and stores. The pipelined split copies two of these
// per draw on each side of the ring; at 768 bytes the compiler calls the C library's copy, which spends about two and a
// half times the instructions per byte that an inline copy of a known size does.
static_assert(sizeof(GSDrawingEnvironment) % 64 == 0 && sizeof(GSDrawingEnvironment) / 64 <= 16,
	"the draw record's environment delta works in 64-byte blocks and a 16-bit mask");

__forceinline_odr void CopyDrawingEnvironment(GSDrawingEnvironment& dst, const GSDrawingEnvironment& src)
{
#if defined(__clang__)
	__builtin_memcpy_inline(&dst, &src, sizeof(GSDrawingEnvironment));
#else
	std::memcpy(&dst, &src, sizeof(GSDrawingEnvironment));
#endif
}

// Which 64-byte blocks of the front's two environments may have been written since they were last sent to the back. The
// record compares these blocks alone; an unmarked block is known to equal what was sent. A mark too many costs one
// comparison, a mark too few would lose a register, so every write to the front's m_env and m_prev_env marks.
class GSEnvironmentMarks
{
public:
	static constexpr u32 AllBlocks = (1u << (sizeof(GSDrawingEnvironment) / 64)) - 1;
	static constexpr u32 ContextStride = sizeof(GSDrawingContext) / 64;

	// The block of a byte of the environment, and of a byte of one of its two contexts.
	static constexpr u32 Block(size_t offset) { return 1u << (offset / 64); }
	static constexpr u32 ContextBlock(u32 ctx, size_t offset) { return Block(128 + ctx * sizeof(GSDrawingContext) + offset); }
	static constexpr u32 WholeContext(u32 ctx) { return ((1u << ContextStride) - 1) << (2 + ctx * ContextStride); }

	// m_env was written. The transfer registers are apart: a snapshot does not take them.
	__fi void Env(u32 blocks) { m_env |= blocks | (blocks << 16); }
	__fi void EnvTransferRegs() { m_env |= Block(88); }
	__fi void Prev(u32 blocks) { m_prev |= blocks; }
	__fi void All()
	{
		m_env = AllBlocks | (AllBlocks << 16);
		m_prev = AllBlocks;
	}

	// m_env was copied into m_prev_env by SnapshotDrawingEnvironment: what was written to m_env since the last time is
	// now written to m_prev_env. The other context's second block is copied in part (its registers, not its scissor),
	// so its mark stays for a later snapshot of that context.
	__fi void Snapshot(u32 ctx, bool both)
	{
		u32 taken = 3u | WholeContext(ctx);
		u32 whole = taken;
		if (both)
		{
			whole |= ContextBlock(ctx ^ 1, 0);
			taken |= ContextBlock(ctx ^ 1, 0) | ContextBlock(ctx ^ 1, 64);
		}
		m_prev |= (m_env >> 16) & taken;
		m_env &= ~(whole << 16);
	}

	// A record was built: the back holds both.
	__fi void Sent()
	{
		m_env &= ~0xffffu;
		m_prev = 0;
	}

	__fi u32 EnvUnsent() const { return m_env & 0xffffu; }
	__fi u32 PrevUnsent() const { return m_prev; }

private:
	u32 m_env = AllBlocks | (AllBlocks << 16); // low half: written since sent; high half: since taken into m_prev_env
	u32 m_prev = AllBlocks;
};

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winvalid-offsetof" // GSOffset has a base with members; the layout is asserted
#endif
static_assert(offsetof(GSDrawingEnvironment, BITBLTBUF) == 88 && offsetof(GSDrawingEnvironment, TRXREG) < 128 &&
	offsetof(GSDrawingEnvironment, CTXT) == 128 && sizeof(GSDrawingContext) % 64 == 0 &&
	offsetof(GSDrawingContext, scissor) == 96, "GSEnvironmentMarks and SnapshotDrawingEnvironment know the layout");
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

// The draw's environment, taken at its first primitive: the registers, and context `ctx` whole. `both`: the other
// context's registers too, without its scissor and offsets.
__forceinline_odr void SnapshotDrawingEnvironment(GSDrawingEnvironment& prev, const GSDrawingEnvironment& env, u32 ctx, bool both)
{
	std::memcpy(&prev, &env, 88);
	std::memcpy(&prev.CTXT[ctx], &env.CTXT[ctx], 96);
	if (both)
		std::memcpy(&prev.CTXT[ctx ^ 1], &env.CTXT[ctx ^ 1], 96);
	std::memcpy(&prev.CTXT[ctx].offset, &env.CTXT[ctx].offset, sizeof(env.CTXT[ctx].offset));
	std::memcpy(&prev.CTXT[ctx].scissor, &env.CTXT[ctx].scissor, sizeof(env.CTXT[ctx].scissor));
}

// The draw record's environment delta, producer side. Compares `live` with `sent` (what the consumer holds) in 64-byte
// blocks; each block that differs is written to the same offset of `dst` (the record) and into `sent`. Returns the
// mask of blocks written. `look`: the blocks to compare; the caller knows the others to be equal.
__forceinline_odr u32 DeltaDrawingEnvironment(GSDrawingEnvironment& dst, const GSDrawingEnvironment& live, GSDrawingEnvironment& sent,
	u32 look = GSEnvironmentMarks::AllBlocks)
{
	const u8* l = reinterpret_cast<const u8*>(&live);
	u8* s = reinterpret_cast<u8*>(&sent);
	u8* d = reinterpret_cast<u8*>(&dst);
	u32 mask = 0;
	for (; look != 0; look &= look - 1)
	{
		const u32 b = static_cast<u32>(std::countr_zero(look));
		const u32 o = b * 64;
#if defined(_M_ARM64) || defined(__aarch64__)
		const uint32x4_t l0 = vld1q_u32(reinterpret_cast<const u32*>(l + o));
		const uint32x4_t l1 = vld1q_u32(reinterpret_cast<const u32*>(l + o + 16));
		const uint32x4_t l2 = vld1q_u32(reinterpret_cast<const u32*>(l + o + 32));
		const uint32x4_t l3 = vld1q_u32(reinterpret_cast<const u32*>(l + o + 48));
		const uint32x4_t x = vorrq_u32(
			vorrq_u32(veorq_u32(l0, vld1q_u32(reinterpret_cast<const u32*>(s + o))), veorq_u32(l1, vld1q_u32(reinterpret_cast<const u32*>(s + o + 16)))),
			vorrq_u32(veorq_u32(l2, vld1q_u32(reinterpret_cast<const u32*>(s + o + 32))), veorq_u32(l3, vld1q_u32(reinterpret_cast<const u32*>(s + o + 48)))));
		if (vmaxvq_u32(x) == 0)
			continue;
		vst1q_u32(reinterpret_cast<u32*>(d + o), l0);
		vst1q_u32(reinterpret_cast<u32*>(d + o + 16), l1);
		vst1q_u32(reinterpret_cast<u32*>(d + o + 32), l2);
		vst1q_u32(reinterpret_cast<u32*>(d + o + 48), l3);
		vst1q_u32(reinterpret_cast<u32*>(s + o), l0);
		vst1q_u32(reinterpret_cast<u32*>(s + o + 16), l1);
		vst1q_u32(reinterpret_cast<u32*>(s + o + 32), l2);
		vst1q_u32(reinterpret_cast<u32*>(s + o + 48), l3);
#else
		if (std::memcmp(l + o, s + o, 64) == 0)
			continue;
		std::memcpy(d + o, l + o, 64);
		std::memcpy(s + o, l + o, 64);
#endif
		mask |= 1u << b;
	}
	return mask;
}

// Consumer side: applies the record's blocks to `held` (what the producer's `sent` holds), so `held` equals the
// producer's live environment at the time of the record.
__forceinline_odr void ApplyDrawingEnvironmentDelta(GSDrawingEnvironment& held, const GSDrawingEnvironment& rec, u32 mask)
{
	u8* h = reinterpret_cast<u8*>(&held);
	const u8* r = reinterpret_cast<const u8*>(&rec);
	while (mask != 0)
	{
		const u32 o = static_cast<u32>(std::countr_zero(mask)) * 64;
		mask &= mask - 1;
#if defined(__clang__)
		__builtin_memcpy_inline(h + o, r + o, 64);
#else
		std::memcpy(h + o, r + o, 64);
#endif
	}
}
