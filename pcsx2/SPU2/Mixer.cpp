// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Host/AudioStream.h"
#include "common/ARCADE.h"
#include "SPU2/Debug.h"
#include "SPU2/defs.h"
#include "SPU2/spu2.h"
#include "SPU2/interpolate_table.h"

#include "common/Assertions.h"

#include <type_traits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// LOOP/END sets the ENDX bit and sets NAX to LSA, and the voice is muted if LOOP is not set
// LOOP seems to only have any effect on the block with LOOP/END set, where it prevents muting the voice
// (the documented requirement that every block in a loop has the LOOP bit set is nonsense according to tests)
// LOOP/START sets LSA to NAX unless LSA was written manually since sound generation started
// (see LoopMode, the method by which this is achieved on the real SPU2 is unknown)

#if MULTI_ISA_COMPILE_ONCE
// decoded pcm data, used to cache the decoded data so that it needn't be decoded
// multiple times.  Cache chunks are decoded when the mixer requests the blocks, and
// invalided when DMA transfers and memory writes are performed.
PcmCacheEntry pcm_cache_data[pcm_BlockCount];

int g_counter_cache_hits = 0;
int g_counter_cache_misses = 0;
int g_counter_cache_ignores = 0;
#endif

MULTI_ISA_UNSHARED_START

static const s32 tbl_XA_Factor[16][2] =
	{
		{0, 0},
		{60, 0},
		{115, -52},
		{98, -55},
		{122, -60}};

static void __forceinline XA_decode_block(s16* buffer, const s16* block, s32& prev1, s32& prev2)
{
	const s32 header = *block;
	const s32 shift = (header & 0xF) + 16;
	const int id = header >> 4 & 0xF;
	if (id > 4 && SPU2::MsgToConsole())
		SPU2::ConLog("* SPU2: Unknown ADPCM coefficients table id %d\n", id);
	const s32 pred1 = tbl_XA_Factor[id][0];
	const s32 pred2 = tbl_XA_Factor[id][1];

	const s8* blockbytes = (s8*)&block[1];
	const s8* blockend = &blockbytes[13];

	for (; blockbytes <= blockend; ++blockbytes)
	{
		s32 data = ((*blockbytes) << 28) & 0xF0000000;
		s32 pcm = (data >> shift) + (((pred1 * prev1) + (pred2 * prev2) + 32) >> 6);

		pcm = std::clamp<s32>(pcm, -0x8000, 0x7fff);
		*(buffer++) = pcm;

		data = ((*blockbytes) << 24) & 0xF0000000;
		s32 pcm2 = (data >> shift) + (((pred1 * pcm) + (pred2 * prev1) + 32) >> 6);

		pcm2 = std::clamp<s32>(pcm2, -0x8000, 0x7fff);
		*(buffer++) = pcm2;

		prev2 = pcm;
		prev1 = pcm2;
	}
}

// The address each core raises its SPU2 IRQ on, for the mix in progress: IRQA while the core's IRQ is enabled, and an address
// no voice position can have while it is not. IRQA and IRQEnable are guest registers and nothing inside spu2Mix writes them
// (SetIrqCall sets a bit of Spdif.Info and raises an IOP interrupt flag), so reading them once per mix serves every voice and
// turns the enable test and the address compare into one compare per core.
struct IrqWatch
{
	u32 a[2];

	IrqWatch()
		: a{Cores[0].IRQEnable ? Cores[0].IRQA : 0xFFFFFFFFu, Cores[1].IRQEnable ? Cores[1].IRQA : 0xFFFFFFFFu}
	{
	}

	// Both cores signal IRQ when an address is read, regardless of which core's voice reads it.
	__forceinline void Check(u32 addr) const
	{
		if (addr == a[0])
			SetIrqCall(0);
		if (addr == a[1])
			SetIrqCall(1);
	}
};

// In a block of samples (spu2MixBlock) no IRQ is enabled.
struct NoIrqWatch
{
	__forceinline void Check(u32) const {}
};

static void __forceinline IncrementNextA(V_Core& thiscore, uint voiceidx, const IrqWatch& irq)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Important!  Both cores signal IRQ when an address is read, regardless of
	// which core actually reads the address.
	irq.Check(vc.NextA);

	vc.NextA++;
	vc.NextA &= 0xFFFFF;
}

static __forceinline void GetNextDataBuffered(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.SBuffer == nullptr)
	{
		const int cacheIdx = (vc.NextA & 0xFFFF8) / pcm_WordsPerBlock;
		PcmCacheEntry& cacheLine = pcm_cache_data[cacheIdx];
		vc.SBuffer = cacheLine.Sampledata;

		if (cacheLine.Validated && vc.Prev1 == cacheLine.Prev1 && vc.Prev2 == cacheLine.Prev2)
		{
			// Cached block!  Read from the cache directly.
			// Make sure to propagate the prev1/prev2 ADPCM:

			vc.Prev1 = vc.SBuffer[27];
			vc.Prev2 = vc.SBuffer[26];

			//ConLog( "* SPU2: Cache Hit! NextA=0x%x, cacheIdx=0x%x\n", vc.NextA, cacheIdx );

			if (IsDevBuild)
				g_counter_cache_hits++;
		}
		else
		{
			// Only flag the cache if it's a non-dynamic memory range.
			if (vc.NextA >= SPU2_DYN_MEMLINE)
			{
				cacheLine.Validated = true;
				cacheLine.Prev1 = vc.Prev1;
				cacheLine.Prev2 = vc.Prev2;
			}

			if (IsDevBuild)
			{
				if (vc.NextA < SPU2_DYN_MEMLINE)
					g_counter_cache_ignores++;
				else
					g_counter_cache_misses++;
			}


			s16* memptr = GetMemPtr(vc.NextA & 0xFFFF8);
			XA_decode_block(vc.SBuffer, memptr, vc.Prev1, vc.Prev2);
		}
	}

	// Get the sample index for NextA, we have to subtract 1 to ignore the loop header
	int sampleIdx = ((vc.NextA % pcm_WordsPerBlock) - 1) * 4;
	for (int i = 0; i < 4; i++)
	{
		vc.DecodeFifo[(vc.DecPosWrite + i) % 32] = vc.SBuffer[sampleIdx + i];
	}
}

/////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////
//                                                                                     //

static __forceinline s32 ApplyVolume(s32 data, s32 volume)
{
	return (volume * data) >> 15;
}

#if defined(__aarch64__)
// NEON helper: lanewise `(volume * data) >> 15` on s32x2. Bit-exact with the
// scalar code's `mul w*, w*` + `asr 15` — narrow the s64 product to s32 first
// (matching scalar's implicit s32 truncation) then arithmetic-shift right 15.
static __forceinline int32x2_t ApplyVolumeStereoNEON(int32x2_t data, int32x2_t volume)
{
	const int64x2_t prod = vmull_s32(data, volume);
	const int32x2_t lo32 = vmovn_s64(prod);
	return vshr_n_s32(lo32, 15);
}
#endif

static __forceinline StereoOut32 ApplyVolume(const StereoOut32& data, const V_VolumeLR& volume)
{
#if defined(__aarch64__)
	const int32x2_t d = vld1_s32(&data.Left);
	const int32x2_t v = vld1_s32(&volume.Left);
	StereoOut32 out;
	vst1_s32(&out.Left, ApplyVolumeStereoNEON(d, v));
	return out;
#else
	return StereoOut32(
		ApplyVolume(data.Left, volume.Left),
		ApplyVolume(data.Right, volume.Right));
#endif
}

static __forceinline StereoOut32 ApplyVolume(const StereoOut32& data, const V_VolumeSlideLR& volume)
{
#if defined(__aarch64__)
	// V_VolumeSlide is 12 bytes; .Value is the s32 at offset 8 (Reg_VOL u16 + pad,
	// then u32 Counter, then s32 Value). Build {Left.Value, Right.Value} via two
	// scalar loads — cheaper than a gather, no aliasing constraints.
	static_assert(sizeof(V_VolumeSlide) == 12, "V_VolumeSlide layout assumed by NEON ApplyVolume");
	const int32x2_t d = vld1_s32(&data.Left);
	const int32x2_t v = { volume.Left.Value, volume.Right.Value };
	StereoOut32 out;
	vst1_s32(&out.Left, ApplyVolumeStereoNEON(d, v));
	return out;
#else
	return StereoOut32(
		ApplyVolume(data.Left, volume.Left.Value),
		ApplyVolume(data.Right, volume.Right.Value));
#endif
}

static __forceinline void UpdateBlockHeader(V_Core& thiscore, uint voiceidx, const IrqWatch& irq)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	irq.Check(vc.NextA & 0xFFFF8);

	s16* memptr = GetMemPtr(vc.NextA & 0xFFFF8);
	vc.LoopFlags = *memptr >> 8; // grab loop flags from the upper byte.

	if ((vc.LoopFlags & XAFLAG_LOOP_START) && !vc.LoopMode)
	{
		vc.LoopStartA = vc.NextA & 0xFFFF8;
	}
}

static __forceinline void DecodeSamples(uint coreidx, uint voiceidx, const IrqWatch& irq)
{
	V_Core& thiscore(Cores[coreidx]);
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Update the block header on every audio frame
	UpdateBlockHeader(thiscore, voiceidx, irq);

	// When a voice is started at 0 pitch, NAX quickly advances to SSA + 5
	// So that would mean the decode buffer holds around 12 samples
	if (((int)(vc.DecPosWrite - vc.DecPosRead)) > 12) {
		// Sufficient data buffered
		return;
	}

	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		GetNextDataBuffered(thiscore, voiceidx);
	}

	vc.DecPosWrite += 4;

	IncrementNextA(thiscore, voiceidx, irq);
	if ((vc.NextA & 7) == 0)
	{
		if (vc.LoopFlags & XAFLAG_LOOP_END)
		{
			thiscore.Regs.ENDX |= (1 << voiceidx);
			vc.NextA = vc.LoopStartA;
			if (!(vc.LoopFlags & XAFLAG_LOOP))
			{
				vc.Stop();

				if (IsDevBuild)
				{
					if (SPU2::MsgVoiceOff())
						SPU2::ConLog("* SPU2: Voice Off by EndPoint: %d \n", voiceidx);
				}
			}
		}

		IncrementNextA(thiscore, voiceidx, irq);
		vc.SBuffer = nullptr;
	}
}

static void __forceinline UpdatePitch(uint coreidx, uint voiceidx)
{
	V_Voice& vc(Cores[coreidx].Voices[voiceidx]);
	s32 pitch;

	// [Air] : re-ordered comparisons: Modulated is much more likely to be zero than voice,
	//   and so the way it was before it's have to check both voice and modulated values
	//   most of the time.  Now it'll just check Modulated and short-circuit past the voice
	//   check (not that it amounts to much, but eh every little bit helps).
	if ((vc.Modulated == 0) || (voiceidx == 0))
		pitch = vc.Pitch;
	else
		pitch = std::clamp((vc.Pitch * (32768 + Cores[coreidx].Voices[voiceidx - 1].OutX)) >> 15, 0, 0x3fff);

	pitch = std::min(pitch, 0x3FFF);
	vc.SP += pitch;
}

static __forceinline void CalculateADSR(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.ADSR.Phase == V_ADSR::PHASE_STOPPED)
	{
		vc.ADSR.Value = 0;
		return;
	}

	if (!vc.ADSR.Calculate(thiscore.Index | (voiceidx << 1)))
	{
		if (IsDevBuild)
		{
			if (SPU2::MsgVoiceOff())
				SPU2::ConLog("* SPU2: Voice Off by ADSR: %d \n", voiceidx);
		}
		vc.Stop();
	}

	pxAssume(vc.ADSR.Value >= 0); // ADSR should never be negative...
}

static __forceinline void ConsumeSamples(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	int consumed = vc.SP >> 12;
	vc.SP &= 0xfff;
	vc.DecPosRead += consumed;
}

static __forceinline s32 GetVoiceValues(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	int phase = (vc.SP & 0x0ff0) >> 4;

#if defined(__aarch64__)
	// Four taps, each shifted down before they are summed, as in the scalar code below. The four FIFO entries are
	// contiguous unless the position is within three of the end of the 32-entry ring.
	const u32 pos = vc.DecPosRead & 31;
	int32x4_t samples;
	if (pos <= 28) [[likely]]
	{
		samples = vld1q_s32(&vc.DecodeFifo[pos]);
	}
	else
	{
		samples = vdupq_n_s32(vc.DecodeFifo[pos]);
		samples = vsetq_lane_s32(vc.DecodeFifo[(pos + 1) & 31], samples, 1);
		samples = vsetq_lane_s32(vc.DecodeFifo[(pos + 2) & 31], samples, 2);
		samples = vsetq_lane_s32(vc.DecodeFifo[(pos + 3) & 31], samples, 3);
	}
	const int32x4_t coefs = vmovl_s16(vld1_s16(interpTable[phase].data()));
	return vaddvq_s32(vshrq_n_s32(vmulq_s32(coefs, samples), 15));
#else
	s32 out = 0;
	out += (interpTable[phase][0] * vc.DecodeFifo[(vc.DecPosRead + 0) % 32]) >> 15;
	out += (interpTable[phase][1] * vc.DecodeFifo[(vc.DecPosRead + 1) % 32]) >> 15;
	out += (interpTable[phase][2] * vc.DecodeFifo[(vc.DecPosRead + 2) % 32]) >> 15;
	out += (interpTable[phase][3] * vc.DecodeFifo[(vc.DecPosRead + 3) % 32]) >> 15;

	return out;
#endif
}

// This is Dr. Hell's noise algorithm as implemented in pcsxr
// Supposedly this is 100% accurate
static __forceinline void UpdateNoise(V_Core& thiscore)
{
	static const uint8_t noise_add[64] = {
		1, 0, 0, 1, 0, 1, 1, 0,
		1, 0, 0, 1, 0, 1, 1, 0,
		1, 0, 0, 1, 0, 1, 1, 0,
		1, 0, 0, 1, 0, 1, 1, 0,
		0, 1, 1, 0, 1, 0, 0, 1,
		0, 1, 1, 0, 1, 0, 0, 1,
		0, 1, 1, 0, 1, 0, 0, 1,
		0, 1, 1, 0, 1, 0, 0, 1};

	static const uint16_t noise_freq_add[5] = {
		0, 84, 140, 180, 210};


	u32 level = 0x8000 >> (thiscore.NoiseClk >> 2);
	level <<= 16;

	thiscore.NoiseCnt += 0x10000;

	thiscore.NoiseCnt += noise_freq_add[thiscore.NoiseClk & 3];
	if ((thiscore.NoiseCnt & 0xffff) >= noise_freq_add[4])
	{
		thiscore.NoiseCnt += 0x10000;
		thiscore.NoiseCnt -= noise_freq_add[thiscore.NoiseClk & 3];
	}

	if (thiscore.NoiseCnt >= level)
	{
		while (thiscore.NoiseCnt >= level)
			thiscore.NoiseCnt -= level;

		thiscore.NoiseOut = (thiscore.NoiseOut << 1) | noise_add[(thiscore.NoiseOut >> 10) & 63];
	}
}

static __forceinline s32 GetNoiseValues(V_Core& thiscore)
{
	return (s16)thiscore.NoiseOut;
}

/////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////
//                                                                                     //

// writes a signed value to the SPU2 ram
// Performs no cache invalidation -- use only for dynamic memory ranges
// of the SPU2 (between 0x0000 and SPU2_DYN_MEMLINE)
template <typename Irq>
static __forceinline void spu2M_WriteFast(u32 addr, s16 value, const Irq& irq)
{
	// Fixes some of the oldest hangs in pcsx2's history! :p
	irq.Check(addr);
// throw an assertion if the memory range is invalid:
#ifndef DEBUG_FAST
	pxAssume(addr < SPU2_DYN_MEMLINE);
#endif
	_spu2mem[addr] = value;
}


// Mixes one voice for one output sample. Returns false when the voice is not playing, which contributes nothing to the sum;
// otherwise the voice's stereo output is stored in voiceOut.
static __forceinline bool MixVoice(uint coreidx, uint voiceidx, const IrqWatch& irq, StereoOut32& voiceOut)
{
	V_Core& thiscore(Cores[coreidx]);
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Most games don't use much volume slide effects.  So only call the UpdateVolume
	// methods when needed by checking the flag outside the method here...
	// (Note: Ys 6 : Ark of Nephistm uses these effects)

	vc.Volume.Update();

	DecodeSamples(coreidx, voiceidx, irq);

	bool playing = false;
	s32 Value = 0;

	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		playing = true;
		if (vc.Noise)
			Value = GetNoiseValues(thiscore);
		else
			Value = GetVoiceValues(thiscore, voiceidx);

		// Update and Apply ADSR  (applies to normal and noise sources)

		CalculateADSR(thiscore, voiceidx);
		Value = ApplyVolume(Value, vc.ADSR.Value);
		vc.OutX = Value;

		if (IsDevBuild)
			DebugCores[coreidx].Voices[voiceidx].displayPeak = std::max(DebugCores[coreidx].Voices[voiceidx].displayPeak, (s32)vc.OutX);

		voiceOut = ApplyVolume(StereoOut32(Value, Value), vc.Volume);
	}

	// SPU2 Note: The spu2 continues to process voices for eternity, always, so we
	// have to run through all the motions of updating the voice regardless of it's
	// audible status.  Otherwise IRQs might not trigger and emulation might fail.

	UpdatePitch(coreidx, voiceidx);

	ConsumeSamples(thiscore, voiceidx);

	// Write-back of raw voice data (post ADSR applied)
	if (voiceidx == 1)
		spu2M_WriteFast(((0 == coreidx) ? 0x400 : 0xc00) + OutPos, Value, irq);
	else if (voiceidx == 3)
		spu2M_WriteFast(((0 == coreidx) ? 0x600 : 0xe00) + OutPos, Value, irq);

	return playing;
}

static __forceinline void MixCoreVoices(VoiceMixSet& dest, const uint coreidx, const IrqWatch& irq)
{
	V_Core& thiscore(Cores[coreidx]);

#if defined(__aarch64__)
	// dest is {Dry.L, Dry.R, Wet.L, Wet.R} = 4 contiguous s32, and each V_VoiceGates entry is the same
	// {DryL, DryR, WetL, WetR}. The two halves are summed in two s32x2 registers, which the loop can keep in the
	// callee-saved halves of v8-v15 across the calls it makes (SetIrqCall), instead of spilling a 128-bit accumulator
	// after every voice. A voice that is not playing adds (0 & gate) = 0, so it is skipped.
	// Bit-identical to the scalar version below.
	int32x2_t dry = vld1_s32(&dest.Dry.Left);
	int32x2_t wet = vld1_s32(&dest.Wet.Left);
	for (uint voiceidx = 0; voiceidx < V_Core::NumVoices; ++voiceidx)
	{
		StereoOut32 VVal;
		if (!MixVoice(coreidx, voiceidx, irq, VVal))
			continue;
		const int32x2_t lr = vld1_s32(&VVal.Left);
		const V_VoiceGates& gate = thiscore.VoiceGates[voiceidx];
		dry = vadd_s32(dry, vand_s32(lr, vld1_s32(&gate.DryL)));
		wet = vadd_s32(wet, vand_s32(lr, vld1_s32(&gate.WetL)));
	}
	vst1_s32(&dest.Dry.Left, dry);
	vst1_s32(&dest.Wet.Left, wet);
#else
	for (uint voiceidx = 0; voiceidx < V_Core::NumVoices; ++voiceidx)
	{
		StereoOut32 VVal;
		if (!MixVoice(coreidx, voiceidx, irq, VVal))
			continue;

		// Note: Results from MixVoice are ranged at 16 bits.

		dest.Dry.Left += VVal.Left & thiscore.VoiceGates[voiceidx].DryL;
		dest.Dry.Right += VVal.Right & thiscore.VoiceGates[voiceidx].DryR;
		dest.Wet.Left += VVal.Left & thiscore.VoiceGates[voiceidx].WetL;
		dest.Wet.Right += VVal.Right & thiscore.VoiceGates[voiceidx].WetR;
	}
#endif
}

template <typename Irq>
static __forceinline StereoOut32 MixCore(const uint coreidx, const VoiceMixSet& inVoices, const StereoOut32& Input, const StereoOut32& Ext, const Irq& irq)
{
	V_Core& thiscore(Cores[coreidx]);

	thiscore.MasterVol.Update();
	UpdateNoise(thiscore);

	// Saturate final result to standard 16 bit range.
	const VoiceMixSet Voices(clamp_mix(inVoices.Dry), clamp_mix(inVoices.Wet));

	// Write Mixed results To Output Area
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1000 : 0x1800) + OutPos, Voices.Dry.Left, irq);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1200 : 0x1A00) + OutPos, Voices.Dry.Right, irq);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1400 : 0x1C00) + OutPos, Voices.Wet.Left, irq);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1600 : 0x1E00) + OutPos, Voices.Wet.Right, irq);

	// Write mixed results to logfile (if enabled)

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_DryVoiceMix, Voices.Dry);
	WaveDump::WriteCore(thiscore.Index, CoreSrc_WetVoiceMix, Voices.Wet);
#endif

	// Mix in the Input data

	StereoOut32 TD(
		Input.Left & thiscore.DryGate.InpL,
		Input.Right & thiscore.DryGate.InpR);

	// Mix in the Voice data
	TD.Left += Voices.Dry.Left & thiscore.DryGate.SndL;
	TD.Right += Voices.Dry.Right & thiscore.DryGate.SndR;

	// Mix in the External (nothing/core0) data
	TD.Left += Ext.Left & thiscore.DryGate.ExtL;
	TD.Right += Ext.Right & thiscore.DryGate.ExtR;

	// ----------------------------------------------------------------------------
	//    Reverberation Effects Processing
	// ----------------------------------------------------------------------------
	// SPU2 has an FxEnable bit which seems to disable all reverb processing *and*
	// output, but does *not* disable the advancing buffers.  IRQs are not triggered
	// and reverb is rendered silent.
	//
	// Technically we should advance the buffers even when fx are disabled.  However
	// there are two things that make this very unlikely to matter:
	//
	//  1. Any SPU2 app wanting to avoid noise or pops needs to clear the reverb buffers
	//     when adjusting settings anyway; so the read/write positions in the reverb
	//     buffer after FxEnabled is set back to 1 doesn't really matter.
	//
	//  2. Writes to ESA (and possibly EEA) reset the buffer pointers to 0.
	//
	// On the other hand, updating the buffer is cheap and easy, so might as well. ;)

	StereoOut32 TW;

	// Mix Input, Voice, and External data:

	TW.Left = Input.Left & thiscore.WetGate.InpL;
	TW.Right = Input.Right & thiscore.WetGate.InpR;

	TW.Left += Voices.Wet.Left & thiscore.WetGate.SndL;
	TW.Right += Voices.Wet.Right & thiscore.WetGate.SndR;
	TW.Left += Ext.Left & thiscore.WetGate.ExtL;
	TW.Right += Ext.Right & thiscore.WetGate.ExtR;

	// Lightweight audio mode (low-end Android CPU lever): keep wet-routed voices
	// audible but skip the considerably heavier SPU2 reverb pipeline (the
	// ReverbDownsample/Upsample FIR resamplers + comb/all-pass network in
	// DoReverb). Trades all echo/spatial reverb for CPU; off by default.
	if (EmuConfig.SPU2.LightweightMode)
		return TD + TW;

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_PreReverb, TW);
#endif

	StereoOut32 RV = thiscore.DoReverb(TW);

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_PostReverb, RV);
#endif

	// Mix Dry + Wet
	// (master volume is applied later to the result of both outputs added together).
	return TD + ApplyVolume(RV, thiscore.FxVol);
}

// One output sample. With `ready` the voices are mixed already (spu2MixBlock) and ready[core] is their sum.
template <typename Irq>
static __forceinline void MixSample(const VoiceMixSet* ready)
{
	// Note: Playmode 4 is SPDIF, which overrides other inputs.
	// An arcade board's SPDIF (Time Crisis 4's EXSOUND board) consumes core 0's input at the HiFi rate,
	// two samples per read, and has no transmitter we emulate: its raw ADMA input is mixed directly,
	// bypassing InpVol (PCSX2x6). A console's SPDIF stays silent here.
	const bool arcade_spdif = Arcade::IsActive() && (PlayMode & 4);
	StereoOut32 RawInput0;
	if (arcade_spdif)
	{
		const StereoOut32 hifi = Cores[0].ReadInput_HiFi();
		RawInput0.Left = static_cast<s16>(hifi.Left & 0xFFFF);
		RawInput0.Right = static_cast<s16>(hifi.Left >> 16);
	}
	else
	{
		RawInput0 = Cores[0].ReadInput();
	}
	StereoOut32 InputData[2] =
		{
			// SPDIF is on Core 0:
			// Fixme:
			// 1. We do not have an AC3 decoder for the bitstream.
			// 2. Games usually provide a normal ADMA stream as well and want to see it getting read!
			/*(PlayMode&4) ? StereoOut32::Empty : */ ApplyVolume(RawInput0, Cores[0].InpVol),

			// CDDA is on Core 1:
			(PlayMode & 8) ? StereoOut32::Empty : ApplyVolume(Cores[1].ReadInput(), Cores[1].InpVol)};

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(0, CoreSrc_Input, InputData[0]);
	WaveDump::WriteCore(1, CoreSrc_Input, InputData[1]);
#endif

	// Todo: Replace me with memzero initializer!
	VoiceMixSet VoiceData[2] = {{StereoOut32(), StereoOut32()}, {StereoOut32(), StereoOut32()}}; // mixed voice data for each core.

	const Irq irq;
	if constexpr (std::is_same_v<Irq, NoIrqWatch>)
	{
		VoiceData[0] = ready[0];
		VoiceData[1] = ready[1];
	}
	else
	{
		MixCoreVoices(VoiceData[0], 0, irq);
		MixCoreVoices(VoiceData[1], 1, irq);
	}

	StereoOut32 Ext(MixCore(0, VoiceData[0], InputData[0], StereoOut32::Empty, irq));

	if (arcade_spdif)
	{
		Ext.Left += RawInput0.Left;
		Ext.Right += RawInput0.Right;
	}

	if ((!Arcade::IsActive() && (PlayMode & 4)) || (Cores[0].Mute != 0))
		Ext = StereoOut32::Empty;
	else
	{
		Ext = ApplyVolume(clamp_mix(Ext), Cores[0].MasterVol);
	}

	// Commit Core 0 output to ram before mixing Core 1:
	spu2M_WriteFast(0x800 + OutPos, Ext.Left, irq);
	spu2M_WriteFast(0xA00 + OutPos, Ext.Right, irq);

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(0, CoreSrc_External, Ext);
#endif

	Ext = ApplyVolume(Ext, Cores[1].ExtVol);
	StereoOut32 Out(MixCore(1, VoiceData[1], InputData[1], Ext, irq));

	if (PlayMode & 8)
	{
		// Experimental CDDA support
		// The CDDA overrides all other mixer output.  It's a direct feed!

		Out = Cores[1].ReadInput_HiFi();
		//WaveLog::WriteCore( 1, "CDDA-32", OutL, OutR );
	}
	else
	{
		Out = ApplyVolume(clamp_mix(Out), Cores[1].MasterVol);
	}

#ifdef PCSX2_DEVBUILD
	// Log final output to wavefile.
	WaveDump::WriteCore(1, CoreSrc_External, Out);
#endif

	// Optional stereo L<->R swap for devices forced into reverse-landscape (flipped
	// speakers). Applied to the final mixed sample, so it covers every output path.
	if (SPU2::IsSwapChannels())
	{
		const s32 tmp = Out.Left;
		Out.Left = Out.Right;
		Out.Right = tmp;
	}

	spu2Output(Out);

	g_spu2_given_at++;
	// Update AutoDMA output positioning
	OutPos++;
	if (OutPos >= 0x200)
		OutPos = 0;

	if constexpr (IsDevBuild)
	{
		// used to throttle the output rate of cache stat reports
		static int p_cachestat_counter = 0;

		p_cachestat_counter++;
		if (p_cachestat_counter > (48000 * 10))
		{
			p_cachestat_counter = 0;
			if (SPU2::MsgCache())
			{
				SPU2::ConLog(" * SPU2 > CacheStats > Hits: %d  Misses: %d  Ignores: %d\n",
					g_counter_cache_hits,
					g_counter_cache_misses,
					g_counter_cache_ignores);
			}

			g_counter_cache_hits =
				g_counter_cache_misses =
					g_counter_cache_ignores = 0;
		}
	}
}

void spu2Mix()
{
	MixSample<IrqWatch>(nullptr);
}

#if defined(__aarch64__)
// --------------------------------------------------------------------------------------
//  Several samples at once
// --------------------------------------------------------------------------------------
// spu2Mix goes through all 48 voices for one sample, then again for the next: every voice's state is loaded, moved one
// sample on and stored, 800 times a frame. When TimeUpdate has several samples to make, the voices can be taken one after
// another instead, each through all the samples with its state in registers, and the rest of the sample (the inputs, the
// capture areas, the reverb, the volumes) done afterwards, a sample at a time and by the same code.
//
// The result is the same as long as nothing a voice reads is written by the rest of the mix in between:
//   * no SPU2 IRQ is enabled, so the addresses the voices pass raise nothing;
//   * the ADPCM the voices can reach in the block is not in the range the mixer writes its captures to, nor in an effects
//     area in use (BlockIsSelfContained, which looks at the furthest a voice can get);
//   * the noise generator's values are worked out ahead;
//   * a voice modulated by the one before it gets that voice's output for each sample.
// One thing can differ: the decoded-block cache keeps one copy of a block for all voices, so when two voices play the same
// block with a different ADPCM history, which of the two copies the other one hears depends on the order of the voices.

static constexpr u32 BLOCK_SAMPLES = 32;

static bool BlockIsSelfContained(u32 samples)
{
	if (Cores[0].IRQEnable || Cores[1].IRQEnable)
		return false;

	// The effects areas as RevbGetIndexer makes them. Empty while the core's effects are not written back.
	u32 fx_start[2] = {0, 0}, fx_end[2] = {0, 0};
	for (int c = 0; c < 2; c++)
	{
		const V_Core& core = Cores[c];
		if (core.EffectsStartA >= core.EffectsEndA)
			continue;
		const u32 start = core.EffectsStartA & 0x3f'ffff;
		const u32 end = ((core.EffectsEndA & 0x3f'ffff) | 0xffff) + 1;
		if (start < static_cast<u32>(SPU2_DYN_MEMLINE) || end > 0x100000 || start >= end)
			return false;
		if (core.FxEnable)
		{
			fx_start[c] = start;
			fx_end[c] = end;
		}
	}

	// A voice reads at most one word of its stream a sample, and steps over a header every seven.
	const u32 span = samples * 2 + pcm_WordsPerBlock * 2;
	const auto clear = [&](u32 addr) {
		const u32 from = addr & 0xFFFF8;
		const u32 to = from + span;
		return from >= static_cast<u32>(SPU2_DYN_MEMLINE) && to <= 0x100000 &&
			   (to <= fx_start[0] || from >= fx_end[0]) && (to <= fx_start[1] || from >= fx_end[1]);
	};
	for (const V_Core& core : Cores)
	{
		for (const V_Voice& vc : core.Voices)
		{
			if (!clear(vc.NextA) || !clear(vc.LoopStartA))
				return false;
		}
	}
	return true;
}

// Where a voice is in its stream, in registers. The same steps as DecodeSamples and ConsumeSamples.
struct BlockCursor
{
	u32 next, read, write;
	s32 sp;
	bool header; // the block header at `next` has not been looked at yet

	explicit __forceinline BlockCursor(const V_Voice& vc)
		: next(vc.NextA)
		, read(vc.DecPosRead)
		, write(vc.DecPosWrite)
		, sp(vc.SP)
		, header(true)
	{
	}

	__forceinline void Store(V_Voice& vc) const
	{
		vc.NextA = next;
		vc.DecPosRead = read;
		vc.DecPosWrite = write;
		vc.SP = sp;
	}

	// The header is looked at on every sample, but it says the same until the voice gets to the next block.
	__forceinline void Header(V_Voice& vc)
	{
		if (!header)
			return;
		header = false;
		vc.LoopFlags = _spu2mem[next & 0xFFFF8] >> 8;
		if ((vc.LoopFlags & XAFLAG_LOOP_START) && !vc.LoopMode)
			vc.LoopStartA = next & 0xFFFF8;
	}

	__forceinline bool Buffered() const { return static_cast<int>(write - read) > 12; }

	// One word further.
	__forceinline void Step(V_Core& core, V_Voice& vc, uint voiceidx)
	{
		write += 4;
		next = (next + 1) & 0xFFFFF;
		if ((next & 7) != 0)
			return;
		if (vc.LoopFlags & XAFLAG_LOOP_END)
		{
			core.Regs.ENDX |= (1 << voiceidx);
			next = vc.LoopStartA;
			if (!(vc.LoopFlags & XAFLAG_LOOP))
				vc.Stop();
		}
		next = (next + 1) & 0xFFFFF;
		vc.SBuffer = nullptr;
		header = true;
	}

	__forceinline void Consume(s32 pitch)
	{
		sp += pitch;
		read += sp >> 12;
		sp &= 0xfff;
	}
};

// One voice through a block. `sum` is {DryL, DryR, WetL, WetR} for each sample; `noise` the noise generator's values if the
// voice uses them; `mod` the voice before it, sample by sample, if it modulates this one; `out_x` takes this voice's own
// output if the next one needs it.
static void MixVoiceBlock(uint coreidx, uint voiceidx, u32 samples, s32 (*RESTRICT sum)[4], const s32* RESTRICT noise,
	const s32* RESTRICT mod, s32* RESTRICT out_x)
{
	V_Core& core = Cores[coreidx];
	V_Voice& vc = core.Voices[voiceidx];
	BlockCursor cur(vc);

	const bool slides = vc.Volume.Left.Enable || vc.Volume.Right.Enable;
	const s32 fixed_pitch = std::min<s32>(vc.Pitch, 0x3FFF);
	const auto pitch = [&](u32 k) __attribute__((always_inline))
	{
		if (!mod) [[likely]]
			return fixed_pitch;
		return std::min(std::clamp((vc.Pitch * (32768 + mod[k])) >> 15, 0, 0x3fff), 0x3FFF);
	};
	// Voices 1 and 3 leave their output in SPU2 RAM.
	s16* const capture = (voiceidx == 1 || voiceidx == 3) ?
		&_spu2mem[(coreidx ? 0xc00 : 0x400) + (voiceidx == 3 ? 0x200 : 0)] : nullptr;
	const u32 outpos = OutPos;

	u32 k = 0;
	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		const int32x4_t gate = vld1q_s32(&core.VoiceGates[voiceidx].DryL);
		int32x2_t volume = {vc.Volume.Left.Value, vc.Volume.Right.Value};

		// The envelope between two steps: the level stands still and the counter goes up by the same amount. `level_holds`
		// says that the last full calculation, at this level and in this phase, changed neither the phase nor its mind, so
		// another one before the counter runs over would do the same.
		u32 counter = vc.ADSR.Counter;
		u32 counter_inc = 0;
		s32 level = 0;
		bool level_holds = false;

		for (; k < samples; k++)
		{
			if (slides) [[unlikely]]
			{
				vc.Volume.Update();
				volume = {vc.Volume.Left.Value, vc.Volume.Right.Value};
			}

			cur.Header(vc);
			if (!cur.Buffered())
			{
				if (vc.SBuffer == nullptr || (cur.write & 31) > 28) [[unlikely]]
				{
					vc.NextA = cur.next;
					vc.DecPosWrite = cur.write;
					GetNextDataBuffered(core, voiceidx);
				}
				else
				{
					const int sample = static_cast<int>((cur.next % pcm_WordsPerBlock) - 1) * 4;
					vst1q_s32(&vc.DecodeFifo[cur.write & 31], vmovl_s16(vld1_s16(&vc.SBuffer[sample])));
				}
				cur.Step(core, vc, voiceidx);
				if (vc.ADSR.Phase == V_ADSR::PHASE_STOPPED) [[unlikely]]
				{
					// The stream ended on this sample, which the voice no longer sounds in: finish it here, and from the next
					// one on the voice only moves along. Stop() has set the level.
					if (out_x)
						out_x[k] = vc.OutX;
					if (capture)
						capture[(outpos + k) & 0x1ff] = 0;
					cur.Consume(pitch(k));
					k++;
					break;
				}
			}

			s32 value;
			if (noise) [[unlikely]]
			{
				value = noise[k];
			}
			else
			{
				const u32 pos = cur.read & 31;
				int32x4_t taps;
				if (pos <= 28) [[likely]]
				{
					taps = vld1q_s32(&vc.DecodeFifo[pos]);
				}
				else
				{
					taps = vdupq_n_s32(vc.DecodeFifo[pos]);
					taps = vsetq_lane_s32(vc.DecodeFifo[(pos + 1) & 31], taps, 1);
					taps = vsetq_lane_s32(vc.DecodeFifo[(pos + 2) & 31], taps, 2);
					taps = vsetq_lane_s32(vc.DecodeFifo[(pos + 3) & 31], taps, 3);
				}
				const int32x4_t coefs = vmovl_s16(vld1_s16(interpTable[(cur.sp & 0x0ff0) >> 4].data()));
				value = vaddvq_s32(vshrq_n_s32(vmulq_s32(coefs, taps), 15));
			}

			bool stopped = false;
			if (level_holds && counter + counter_inc < 0x8000) [[likely]]
			{
				counter += counter_inc;
			}
			else
			{
				const u8 phase = vc.ADSR.Phase;
				vc.ADSR.Counter = counter;
				if (!vc.ADSR.Calculate(core.Index | (voiceidx << 1)))
				{
					vc.Stop();
					stopped = true;
				}
				counter = vc.ADSR.Counter;
				level = vc.ADSR.Value;
				level_holds = !stopped && vc.ADSR.Phase == phase;
				if (level_holds)
				{
					const V_ADSR::CachedADSR& p = vc.ADSR.CachedPhases[phase];
					counter_inc = 0x8000 >> std::max(0, p.Shift - 11);
					if (p.Exp && !p.Decr && level > 0x6000)
						counter_inc >>= 2;
					counter_inc = std::max<u32>(1, counter_inc);
				}
			}

			value = ApplyVolume(value, level);
			vc.OutX = value;
			if (out_x)
				out_x[k] = value;
			if (capture)
				capture[(outpos + k) & 0x1ff] = static_cast<s16>(value);

			const int32x2_t lr = vshr_n_s32(vmul_n_s32(volume, value), 15);
			vst1q_s32(sum[k], vaddq_s32(vld1q_s32(sum[k]), vandq_s32(vcombine_s32(lr, lr), gate)));

			cur.Consume(pitch(k));
			if (stopped) [[unlikely]]
			{
				k++;
				break;
			}
		}
		vc.ADSR.Counter = counter;
	}

	// The SPU2 keeps moving a voice that is not playing along its stream: where it is, and the end and loop flags it passes,
	// are there for the game to see.
	if (k < samples)
	{
		const s32 held = vc.OutX;
		const bool still = !mod && fixed_pitch == 0;
		if (out_x)
			std::fill(out_x + k, out_x + samples, held);
		if (capture)
		{
			for (u32 i = k; i < samples; i++)
				capture[(outpos + i) & 0x1ff] = 0;
		}
		for (; k < samples; k++)
		{
			if (slides) [[unlikely]]
				vc.Volume.Update();
			cur.Header(vc);
			if (!cur.Buffered())
				cur.Step(core, vc, voiceidx);
			else if (still && !slides && cur.sp < 0x1000)
				break;
			else if (!mod && !slides && fixed_pitch > 0 && cur.sp < 0x1000)
			{
				// Nothing happens until so many samples are used up that the next word is due: go there at once.
				const s32 due = (std::min(static_cast<s32>(cur.write - cur.read) - 12, 1024) << 12) - cur.sp;
				const u32 n = std::min<u32>((due + fixed_pitch - 1) / fixed_pitch, samples - k);
				cur.Consume(static_cast<s32>(n) * fixed_pitch);
				k += n - 1;
				continue;
			}
			cur.Consume(pitch(k));
		}
	}
	cur.Store(vc);
}

bool spu2SelfContained(u32 samples)
{
	return BlockIsSelfContained(samples);
}

void spu2MixBlock(u32 samples)
{
	while (samples != 0)
	{
		const u32 n = std::min(samples, BLOCK_SAMPLES);
		samples -= n;
		if (n < 2 || !BlockIsSelfContained(n))
		{
			for (u32 k = 0; k < n; k++)
			{
				Cycles++;
				spu2Mix();
			}
			continue;
		}

		alignas(16) s32 sum[2][BLOCK_SAMPLES][4];
		static_assert(sizeof(VoiceMixSet) == sizeof(sum[0][0]), "a sample's sum is a VoiceMixSet");
		for (uint c = 0; c < 2; c++)
		{
			V_Core& core = Cores[c];
			std::memset(sum[c], 0, sizeof(sum[c][0]) * n);

			s32 noise[BLOCK_SAMPLES];
			bool noise_ready = false;
			s32 out_x[2][BLOCK_SAMPLES];
			for (uint v = 0; v < V_Core::NumVoices; v++)
			{
				const V_Voice& vc = core.Voices[v];
				if (vc.Noise && !noise_ready)
				{
					// MixCore moves the generator on after the voices of each sample, and will again.
					const u32 cnt = core.NoiseCnt, out = core.NoiseOut;
					for (u32 k = 0; k < n; k++)
					{
						noise[k] = GetNoiseValues(core);
						UpdateNoise(core);
					}
					core.NoiseCnt = cnt;
					core.NoiseOut = out;
					noise_ready = true;
				}
				const bool modulated = v != 0 && vc.Modulated;
				const bool modulates = v + 1 < V_Core::NumVoices && core.Voices[v + 1].Modulated;
				MixVoiceBlock(c, v, n, sum[c], vc.Noise ? noise : nullptr, modulated ? out_x[(v - 1) & 1] : nullptr,
					modulates ? out_x[v & 1] : nullptr);
			}
		}

		for (u32 k = 0; k < n; k++)
		{
			VoiceMixSet ready[2];
			std::memcpy(&ready[0], sum[0][k], sizeof(ready[0]));
			std::memcpy(&ready[1], sum[1][k], sizeof(ready[1]));
			Cycles++;
			MixSample<NoIrqWatch>(ready);
		}
	}
}
#else
bool spu2SelfContained(u32)
{
	return false;
}

void spu2MixBlock(u32 samples)
{
	for (; samples != 0; samples--)
	{
		Cycles++;
		spu2Mix();
	}
}
#endif

MULTI_ISA_UNSHARED_END
