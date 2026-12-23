// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

package com.armsx2.slotsync

import android.content.Context
import com.armsx2.runtime.MainActivityRuntime
import com.armsx2.ui.saves.SaveCatalog
import com.armsx2.ui.saves.SaveFileName
import com.armsx2.ui.saves.SaveKind
import java.io.File
import java.security.MessageDigest

/**
 * The files side of slot transfer: which numbered slots a game has, their content hashes, where a
 * received slot goes, and the batches (backup folders) a game's ten slots can be switched between.
 *
 * A game is named by its stem, `<serial> (<CRC>)`, the part of a slot file's name before `.NN.p2s`.
 * Slots are compared by content (SHA-256), never by slot number or time: a slot the other device
 * already has, live or in a batch, or was ever sent or given, is not sent again.
 */
internal object SlotSyncStore {
    const val SLOTS = 10
    private const val VERSION_ENTRY = "PCSX2 Savestate Version.id"

    data class Slot(val stem: String, val slot: Int, val file: File, val size: Long, val modified: Long)

    data class Batch(val dir: File, val stem: String, val files: List<File>, val time: Long)

    private fun stemOf(name: String): String? {
        val id = SaveFileName.parse(name) ?: return null
        return "${id.serial} (${id.crc})"
    }

    private fun slotName(stem: String, slot: Int) = "$stem.%02d.p2s".format(slot)

    // ---------------------------------------------------------------- live slots

    /** True in the background receiver's process, which runs without the core and the app's runtime. */
    @Volatile var inReceiverProcess = false

    /** The save folders: the app's own lookup, or in the receiver process the app's last snapshot of it. */
    fun roots(context: Context): List<File> =
        if (inReceiverProcess) SlotSyncPeers.snapshotRoots(context).map(::File).filter { it.isDirectory }
        else SaveCatalog.roots(context)

    /** The core's save-state version, or null when it cannot be known here. */
    fun ownVersion(context: Context?): Int? {
        if (inReceiverProcess) {
            val ctx = context ?: receiverContext ?: return null
            return SlotSyncPeers.snapshotVersion(ctx).takeIf { it != -1 }
        }
        return runCatching { kr.co.iefriends.pcsx2.NativeApp.getSaveStateVersion() }.getOrNull()
    }

    @Volatile var receiverContext: Context? = null

    /** Every live numbered slot, of every game or of the games in [stems]. */
    fun liveSlots(context: Context, stems: Set<String>? = null): List<Slot> =
        SaveCatalog.scan(roots(context))
            .filter { !it.isBackup && it.id.kind == SaveKind.Slot && it.id.slot != null }
            .mapNotNull { e ->
                val stem = "${e.id.serial} (${e.id.crc})"
                if (stems != null && stems.none { it.equals(stem, ignoreCase = true) }) null
                else Slot(stem, e.id.slot!!, e.file, e.file.length(), e.modified)
            }

    /** The stem of the game running now, from its slot path; null without a running game. */
    fun runningStem(): String? = runCatching {
        val path = kr.co.iefriends.pcsx2.NativeApp.getGamePathSlot(0)
        if (path.isNullOrBlank()) null else stemOf(File(path).name)
    }.getOrNull()

    /** The folder the core writes this game's slots to. */
    private fun slotDir(context: Context, stem: String): File {
        liveSlots(context, setOf(stem)).firstOrNull()?.let { return it.file.parentFile!! }
        // The running game's own slot path is where the core writes; use it when it is this game.
        if (!inReceiverProcess) runCatching {
            val path = kr.co.iefriends.pcsx2.NativeApp.getGamePathSlot(0)
            if (!path.isNullOrBlank() && stemOf(File(path).name).equals(stem, ignoreCase = true)) {
                return File(path).parentFile!!
            }
        }
        roots(context).firstOrNull()?.let { return it }
        val base = if (inReceiverProcess) SlotSyncPeers.snapshotDataRoot(context) ?: context.getExternalFilesDir(null)!!.absolutePath
        else MainActivityRuntime.assetCopyRoot(context)
        return File(base, "sstates").apply { mkdirs() }
    }

    // ---------------------------------------------------------------- hashes

    private fun dir(context: Context) = File(context.filesDir, "slotsync").apply { mkdirs() }

    private val hashLock = Any()

    /** SHA-256 of [file], cached by path, size and time so a slot is read once. */
    fun hash(context: Context, file: File): String = synchronized(hashLock) {
        val cache = File(dir(context), "hashes.tsv")
        val key = "${file.absolutePath}\t${file.length()}\t${file.lastModified()}"
        val lines = if (cache.isFile) cache.readLines() else emptyList()
        lines.firstOrNull { it.startsWith("$key\t") }?.let { return it.substringAfterLast('\t') }
        val sha = sha256(file)
        // Keep the cache to the files that still exist, plus this one.
        val kept = lines.filter { l -> File(l.substringBefore('\t')).isFile && !l.startsWith(file.absolutePath + "\t") }
        cache.writeText((kept + "$key\t$sha").joinToString("\n", postfix = "\n"))
        sha
    }

    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 16)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /**
     * The save-state version a slot was written with, or -1 when it cannot be read. The core writes the
     * version entry first and uncompressed, so it is read from the first local header directly:
     * java.util.zip refuses the whole archive over the zstd entries that follow it.
     */
    fun stateVersion(file: File): Int = runCatching {
        java.io.RandomAccessFile(file, "r").use { f ->
            val head = ByteArray(30 + VERSION_ENTRY.length + 64)
            val n = f.read(head)
            fun u16(o: Int) = (head[o].toInt() and 0xff) or ((head[o + 1].toInt() and 0xff) shl 8)
            fun u32(o: Int) = u16(o) or (u16(o + 2) shl 16)
            if (n < 30 || u32(0) != 0x04034b50 || u16(8) != 0) return@use -1 // not a stored first entry
            val nameLen = u16(26)
            val extraLen = u16(28)
            if (nameLen != VERSION_ENTRY.length || String(head, 30, nameLen, Charsets.UTF_8) != VERSION_ENTRY) return@use -1
            val data = 30 + nameLen + extraLen
            if (data + 4 > n) return@use -1
            u32(data)
        }
    }.getOrDefault(-1)

    /** Whether this build loads a slot of save-state version [version] (the core's own rule). */
    fun loadable(version: Int): Boolean {
        if (version == -1) return true // unreadable here: the core decides on load
        val own = ownVersion(null) ?: return true
        return (version ushr 16) == (own ushr 16) && version.toUInt() <= own.toUInt()
    }

    // ---------------------------------------------------------------- known contents

    private fun seenFile(context: Context) = File(dir(context), "seen.tsv")

    /** Contents this device has had for [stem]: live slots, batch files, and everything sent or received. */
    fun known(context: Context, stem: String): Set<String> {
        val out = HashSet<String>()
        liveSlots(context, setOf(stem)).forEach { out += hash(context, it.file) }
        batches(context, stem).forEach { b -> b.files.forEach { out += hash(context, it) } }
        val seen = seenFile(context)
        if (seen.isFile) seen.readLines().forEach { l ->
            if (l.substringBefore('\t').equals(stem, ignoreCase = true)) out += l.substringAfter('\t')
        }
        return out
    }

    fun remember(context: Context, stem: String, sha: String) = synchronized(hashLock) {
        seenFile(context).appendText("$stem\t$sha\n")
    }

    // ---------------------------------------------------------------- receiving

    /** A temporary file next to [stem]'s slots, for a slot being received. */
    fun receiveTemp(context: Context, stem: String): File =
        File(slotDir(context, stem), "$stem.slotsync-${System.nanoTime()}.part")

    /**
     * Put a received slot [part] into [stem]'s first free slot. With all ten taken, the ten go into a
     * new batch (backups/<time>/) first and the received one becomes slot 1. Returns the slot, 0-based.
     */
    fun place(context: Context, stem: String, part: File): Int = synchronized(hashLock) {
        val dir = part.parentFile!!
        val taken = (0 until SLOTS).filter { File(dir, slotName(stem, it)).isFile }.toSet()
        var slot = (0 until SLOTS).firstOrNull { it !in taken }
        if (slot == null) {
            val batch = File(dir, "backups/${System.currentTimeMillis()}").apply { mkdirs() }
            for (s in 0 until SLOTS) moveFile(File(dir, slotName(stem, s)), File(batch, slotName(stem, s)))
            slot = 0
        }
        val dest = File(dir, slotName(stem, slot))
        if (!part.renameTo(dest)) {
            part.copyTo(dest, overwrite = true)
            part.delete()
        }
        slot
    }

    private fun moveFile(from: File, to: File) {
        if (!from.isFile) return
        if (!from.renameTo(to)) {
            from.copyTo(to, overwrite = true)
            from.delete()
        }
    }

    // ---------------------------------------------------------------- batches

    /** [stem]'s batches, newest first: every backups/<time>/ folder holding slots of the game. */
    fun batches(context: Context, stem: String): List<Batch> =
        roots(context).flatMap { root ->
            File(root, "backups").listFiles()?.filter { it.isDirectory }.orEmpty().mapNotNull { d ->
                val files = d.listFiles()?.filter { f ->
                    f.isFile && stemOf(f.name).equals(stem, ignoreCase = true) &&
                        SaveFileName.parse(f.name)?.kind == SaveKind.Slot
                }.orEmpty().sortedBy { it.name }
                if (files.isEmpty()) null else Batch(d, stem, files, d.name.toLongOrNull() ?: d.lastModified())
            }
        }.sortedByDescending { it.time }

    /**
     * Make [batch] the game's live slots. The live slots go into a new batch first, so nothing is
     * lost; the chosen batch's files move back under their own slot numbers.
     */
    fun activate(batch: Batch): Boolean = synchronized(hashLock) {
        val dir = batch.dir.parentFile?.parentFile ?: return false
        val live = (0 until SLOTS).map { File(dir, slotName(batch.stem, it)) }.filter { it.isFile }
        if (live.isNotEmpty()) {
            val keep = File(dir, "backups/${System.currentTimeMillis()}").apply { mkdirs() }
            live.forEach { moveFile(it, File(keep, it.name)) }
        }
        batch.files.forEach { moveFile(it, File(dir, it.name)) }
        if (batch.dir.listFiles().isNullOrEmpty()) batch.dir.delete()
        true
    }
}
