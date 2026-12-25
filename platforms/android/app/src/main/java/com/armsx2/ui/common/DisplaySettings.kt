package com.armsx2.ui.common

import android.content.Context
import android.content.Intent
import android.provider.Settings

/** Whether the system itself adds saturation to everything shown (SurfaceFlinger's own number, 1.0 = none, which any
 *  app may read). Where the panel or the display block does the colours, as newer phones do, it stays at 1.0 or is
 *  not there, and there is nothing to gain. */
fun systemBoostsColors(): Boolean = runCatching {
    val value = Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
        .invoke(null, "persist.sys.sf.color_saturation") as String
    value.toFloat() > 1f
}.getOrDefault(false)

/** The system's display settings. There is no public way to the colour setting itself. */
fun openDisplaySettings(context: Context) {
    // No such screen on some TVs: the general settings then, and nothing at worst.
    for (action in arrayOf(Settings.ACTION_DISPLAY_SETTINGS, Settings.ACTION_SETTINGS)) {
        if (runCatching { context.startActivity(Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }.isSuccess) return
    }
}
