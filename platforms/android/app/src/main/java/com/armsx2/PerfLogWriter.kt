// SPDX-License-Identifier: GPL-3.0+
package com.armsx2

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Bench perf log for devices that never meet adb (a handheld played away from the PC).
 *
 * Every two seconds the text the core gathered (NativeApp.takePerfLog: a header per game, then one line per
 * half-second window with frame times, per-thread costs and every core's clock) is appended to
 * Documents/ARMSX2/ARMSX2_perf_<device>_<time>.log, created on the first text of this app run. MediaStore needs
 * no permission for that on Android 10+; older systems fall back to the app's own files folder. Nothing is written
 * while no game runs, and the logger never takes the app down.
 */
object PerfLogWriter {
	@Volatile private var started = false

	fun start(context: Context) {
		if (started) return
		started = true
		val app = context.applicationContext
		Thread({ loop(app) }, "PerfLogWriter").apply { isDaemon = true }.start()
	}

	private fun loop(context: Context) {
		var sink: Sink? = null
		while (true) {
			runCatching { Thread.sleep(2000) }
			val r = runCatching { kr.co.iefriends.pcsx2.NativeApp.takePerfLog() }
			r.exceptionOrNull()?.let { android.util.Log.w("PerfLogWriter", "takePerfLog failed", it) }
			val text = r.getOrNull()
			if (text.isNullOrEmpty()) continue
			runCatching {
				val s = sink ?: open(context)?.also { sink = it } ?: run {
					android.util.Log.w("PerfLogWriter", "could not open the log file")
					return@runCatching
				}
				s.append(text)
			}.exceptionOrNull()?.let {
				android.util.Log.w("PerfLogWriter", "append failed", it)
				sink = null // (opened again next time)
			}
		}
	}

	private interface Sink { fun append(text: String) }

	private fun open(context: Context): Sink? {
		val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
		val device = "${Build.MANUFACTURER}_${Build.MODEL}".replace(Regex("[^A-Za-z0-9_-]"), "_")
		val name = "ARMSX2_perf_${device}_$stamp.log"
		val header = buildString {
			appendLine("# ARMSX2 perf log")
			appendLine("# device=${Build.MANUFACTURER} ${Build.MODEL} board=${Build.BOARD} hardware=${Build.HARDWARE}")
			if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S)
				appendLine("# soc=${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}")
			appendLine("# android=${Build.VERSION.RELEASE} sdk=${Build.VERSION.SDK_INT} abi=${Build.SUPPORTED_ABIS.joinToString(",")}")
			appendLine(
				"# app=" + runCatching { context.packageManager.getPackageInfo(context.packageName, 0).versionName }.getOrNull(),
			)
		}

		if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
			val values = ContentValues().apply {
				put(MediaStore.MediaColumns.DISPLAY_NAME, name)
				put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
				put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOCUMENTS + "/ARMSX2")
			}
			val resolver = context.contentResolver
			val uri: Uri = resolver.insert(MediaStore.Files.getContentUri("external"), values) ?: return null
			val sink = object : Sink {
				override fun append(text: String) {
					resolver.openOutputStream(uri, "wa")?.use { it.write(text.toByteArray()) }
				}
			}
			sink.append(header)
			return sink
		}

		val dir = File(context.getExternalFilesDir(null) ?: context.filesDir, "perf").apply { mkdirs() }
		val file = File(dir, name)
		val sink = object : Sink {
			override fun append(text: String) = file.appendText(text)
		}
		sink.append(header)
		return sink
	}
}
