// SPDX-License-Identifier: GPL-3.0+
package com.armsx2

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Process
import android.provider.MediaStore
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Thread map for planner work on devices that never meet adb (a friend's phone): which thread ran on
 * which core, for how long, and how long it waited for a core. Only in builds made with
 * -Parmsx2.threadMap=true (BuildConfig.THREAD_MAP); ordinary builds never start it.
 *
 * Every [TICK_MS] each thread of the process is read from /proc/self/task: schedstat (run and
 * run-queue wait in ns) and stat (the core it last ran on). The run time of a tick is put on that
 * core, so over a second each thread gets a per-core split. Once a second a block is appended to
 * Documents/ARMSX2/ARMSX2_map_<device>_<time>.log:
 *
 *   T <sec> f=<MHz per core>
 *   <name> <tid> run=<ms> wait=<ms> cpu=<core>:<ms>,... allowed=<list>
 *
 * Only threads that ran at least 1 ms in the second are written. Nothing is written while no game
 * runs. It reads only this app's own threads and the cores' clocks: nothing about the user.
 */
object ThreadMapWriter {
    private const val TICK_MS = 200L
    private const val TICKS_PER_LINE = 5

    @Volatile private var started = false

    fun start(context: Context) {
        if (started || !BuildConfig.THREAD_MAP) return
        started = true
        val app = context.applicationContext
        Thread({ runCatching { loop(app) } }, "ThreadMap").apply { isDaemon = true }.start()
    }

    private class Acc {
        var name = ""
        var lastRun = -1L
        var lastWait = -1L
        var run = 0L
        var wait = 0L
        val perCpu = LongArray(64)
        var allowed = ""
    }

    // One buffer for every /proc read: the sampler runs on the device it measures, so it must stay
    // far below the threads it watches (a String per file cost 12% of a core on the RG405M).
    private val buf = ByteArray(1024)

    /** Reads [path] into [buf]; the byte count, or -1. */
    private fun readRaw(path: String): Int = try {
        java.io.FileInputStream(path).use { s ->
            var n = 0
            while (n < buf.size) {
                val r = s.read(buf, n, buf.size - n)
                if (r <= 0) break
                n += r
            }
            n
        }
    } catch (_: Exception) {
        -1
    }

    /** The [index]-th space-separated number in buf[from, end), or -1. */
    private fun field(from: Int, end: Int, index: Int): Long {
        var i = from
        var f = 0
        while (i < end && f < index) {
            if (buf[i] == ' '.code.toByte()) f++
            i++
        }
        if (f != index) return -1
        var v = 0L
        var any = false
        while (i < end) {
            val b = buf[i] - '0'.code.toByte()
            if (b !in 0..9) break
            v = v * 10 + b
            any = true
            i++
        }
        return if (any) v else -1
    }

    private fun loop(context: Context) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        val cpus = Runtime.getRuntime().availableProcessors().coerceAtMost(64)
        val confCpus = File("/sys/devices/system/cpu").listFiles { f -> f.name.matches(Regex("cpu[0-9]+")) }?.size ?: cpus
        val threads = HashMap<Int, Acc>()
        var sink: ((String) -> Unit)? = null
        var tick = 0
        var warned = false
        var blocks = 0
        val t0 = android.os.SystemClock.elapsedRealtime()
        val taskDir = File("/proc/${Process.myPid()}/task")
        while (true) {
            Thread.sleep(TICK_MS)
            val serial = runCatching { kr.co.iefriends.pcsx2.NativeApp.getGameSerial() }.getOrNull()
            if (serial.isNullOrEmpty()) {
                threads.clear()
                tick = 0
                continue
            }
            val tasks = taskDir.list() ?: continue
            val alive = HashSet<Int>()
            for (t in tasks) {
                val tid = t.toIntOrNull() ?: continue
                alive += tid
                val base = "${taskDir.path}/$t"
                val n = readRaw("$base/schedstat")
                if (n <= 0) continue
                val runNs = field(0, n, 0)
                val waitNs = field(0, n, 1).coerceAtLeast(0)
                if (runNs < 0) continue
                val acc = threads.getOrPut(tid) { Acc() }
                if (acc.lastRun >= 0) {
                    val dRun = (runNs - acc.lastRun).coerceAtLeast(0)
                    if (dRun > 0) {
                        val m = readRaw("$base/stat")
                        if (m > 0) {
                            var close = m - 1
                            while (close > 0 && buf[close] != ')'.code.toByte()) close--
                            if (acc.name.isEmpty()) {
                                var open = 0
                                while (open < close && buf[open] != '('.code.toByte()) open++
                                acc.name = String(buf, open + 1, close - open - 1, Charsets.UTF_8).replace(' ', '_')
                            }
                            // After "(comm) " comes field 3 (state); processor is field 39.
                            val cpu = field(close + 2, m, 39 - 3)
                            if (cpu in 0..63) acc.perCpu[cpu.toInt()] += dRun
                        }
                        acc.run += dRun
                    }
                    acc.wait += (waitNs - acc.lastWait).coerceAtLeast(0)
                }
                acc.lastRun = runNs
                acc.lastWait = waitNs
            }
            threads.keys.retainAll(alive)
            if (++tick < TICKS_PER_LINE) continue
            tick = 0

            blocks++
            val out = StringBuilder()
            val sec = (android.os.SystemClock.elapsedRealtime() - t0) / 1000.0
            out.append("T ").append(String.format(Locale.US, "%.1f", sec)).append(" game=").append(serial).append(" f=")
            for (c in 0 until confCpus) {
                if (c > 0) out.append(',')
                out.append(readInt("/sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq")?.div(1000) ?: 0)
            }
            gpuClock?.let { out.append(" gpu=").append((File(it).runCatching { readText().trim().toLong() }.getOrNull() ?: 0L) / 1_000_000L) }
            out.append('\n')
            for ((tid, a) in threads) {
                if (a.run >= 1_000_000L) {
                    if (a.allowed.isEmpty() || blocks % 10 == 0) a.allowed = allowed(tid) // affinity changes are rare
                    out.append(a.name.ifEmpty { "?" }).append(' ').append(tid)
                        .append(" run=").append(a.run / 1_000_000L)
                        .append(" wait=").append(a.wait / 1_000_000L)
                        .append(" cpu=")
                    var first = true
                    for (c in 0 until 64) {
                        val ms = a.perCpu[c] / 1_000_000L
                        if (ms <= 0) continue
                        if (!first) out.append(',')
                        out.append(c).append(':').append(ms)
                        first = false
                    }
                    out.append(" allowed=").append(a.allowed).append('\n')
                }
                a.run = 0
                a.wait = 0
                a.perCpu.fill(0)
            }
            runCatching {
                val s = sink ?: open(context, confCpus)?.also { sink = it; android.util.Log.i("ThreadMap", "map file opened") }
                    ?: error("could not create the map file")
                s(out.toString())
            }.onFailure {
                if (!warned) android.util.Log.w("ThreadMap", "write failed", it)
                warned = true
                sink = null
            }
        }
    }

    /** The GPU's clock (devfreq), where this phone lets an app read it. */
    private val gpuClock: String? by lazy {
        File("/sys/class/devfreq").list()?.firstOrNull { it.contains("mali", true) || it.contains("gpu", true) }
            ?.let { "/sys/class/devfreq/$it/cur_freq" }
            ?.takeIf { p -> runCatching { File(p).readText().trim().toLong() }.isSuccess }
    }

    private fun allowed(tid: Int): String = runCatching {
        File("/proc/${Process.myPid()}/task/$tid/status").readLines().firstOrNull { it.startsWith("Cpus_allowed_list:") }
            ?.substringAfter(':')?.trim().orEmpty()
    }.getOrDefault("")

    private fun readInt(path: String): Int? = runCatching { File(path).readText().trim().toInt() }.getOrNull()

    private fun open(context: Context, cpus: Int): ((String) -> Unit)? {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val device = "${Build.MANUFACTURER}_${Build.MODEL}".replace(Regex("[^A-Za-z0-9_-]"), "_")
        val name = "ARMSX2_map_${device}_$stamp.log"
        val header = buildString {
            appendLine("# ARMSX2 thread map, tick ${TICK_MS} ms, one block per second")
            appendLine("# device=${Build.MANUFACTURER} ${Build.MODEL} hardware=${Build.HARDWARE}")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) appendLine("# soc=${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}")
            appendLine("# android=${Build.VERSION.RELEASE} commit=${BuildConfig.GIT_COMMIT}")
            for (c in 0 until cpus) {
                appendLine("# cpu$c capacity=${readInt("/sys/devices/system/cpu/cpu$c/cpu_capacity") ?: 0} " +
                    "max_mhz=${(readInt("/sys/devices/system/cpu/cpu$c/cpufreq/cpuinfo_max_freq") ?: 0) / 1000}")
            }
            // The planner's own view: its measured core speeds and the settings its trials chose.
            for (f in listOf("coremap.txt", "trials.txt", "place.txt")) {
                val file = File(context.getExternalFilesDir(null), "cache/autoplace/$f")
                runCatching { file.readLines() }.getOrNull()?.forEach { appendLine("# $f: $it") }
            }
        }
        val write: (String) -> Unit
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOCUMENTS + "/ARMSX2")
            }
            val resolver = context.contentResolver
            val uri: Uri = resolver.insert(MediaStore.Files.getContentUri("external"), values) ?: return null
            write = { text -> resolver.openOutputStream(uri, "wa")?.use { it.write(text.toByteArray()) } }
        } else {
            val dir = File(context.getExternalFilesDir(null) ?: context.filesDir, "perf").apply { mkdirs() }
            val file = File(dir, name)
            write = { text -> file.appendText(text) }
        }
        write(header)
        return write
    }
}
