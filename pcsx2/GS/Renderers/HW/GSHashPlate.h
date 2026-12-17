// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

/// Garland 2, the hash plate: the identities of blocks the GS back has just uploaded are taken on the free little
/// cores, so that the texture lookup a few records later finds them in the block hash cache instead of hashing them.
///
/// The GS back thread (the arbiter) puts the blocks on the plate in pieces; worker threads, as many as the prop gives,
/// serve themselves: a piece is taken with one atomic step, there is no handing out. Before anything reads or writes
/// the block hash cache the arbiter finishes the plate: it eats what is left itself, then waits for the pieces being
/// eaten.
///
/// A block is put on the plate with its hash-dirty bit cleared, so its cache slot belongs to the plate until the
/// plate is finished. A store into the block while it is being hashed marks it again (every store into local memory
/// is marked), and the lookup hashes it afresh: a torn identity is never used.
///
/// debug.armsx2.g2hash / DEBUG_ARMSX2_G2HASH: the number of workers, 0 (default) for off.
/// DEBUG_ARMSX2_G2HASHSTAT=1 / debug.armsx2.g2hashstat=1: statistics every 2 s.
/// debug.armsx2.g2hashwake / DEBUG_ARMSX2_G2HASHWAKE: a sleeping worker is woken only when this many pages wait
/// untaken (default 32; 0 = at every publication).
/// debug.armsx2.g2hashwatch / DEBUG_ARMSX2_G2HASHWATCH: how long (us) an idle worker watches the plate before it
/// sleeps in the kernel (default 0: sleeps at once).
namespace GSHashPlate
{
	/// Starts the workers if the prop asks for them. Called by the texture cache when it is made.
	void Start();
	/// Finishes the plate and stops the workers. Called by the texture cache when it goes.
	void Stop();
	/// Whether blocks may be put on the plate.
	bool Active();
	/// The number of workers the prop asks for (read once), whether or not they have started.
	int Workers();

	/// Makes room for `count` more pages (finishing the plate if it is too full) and names the cache the blocks'
	/// identities go to and the local memory they are read from (finishing the plate first if it was another).
	void Begin(u64* hashes, const u8* vm, u32 count);
	/// One page (wrapped) and which of its blocks to take (bit i for block i of the page): one piece.
	void Put(u32 page, u32 blocks);
	/// Lets the workers at what was put since Begin.
	void Publish();

	/// Every block put on the plate has its identity in the cache when this returns. The arbiter only.
	void Finish();

	/// Whether a piece of `page` is on the plate (put since the last Finish). A page must not go on the plate twice:
	/// two pieces of one block could be eaten in either order, and the older identity would win.
	bool OnPlate(u32 page);
} // namespace GSHashPlate
