package com.armsx2.ui.common

import android.content.Context
import android.content.Intent
import android.provider.Settings

/** The system's display settings. There is no public way to the colour setting itself. */
fun openDisplaySettings(context: Context) {
    // No such screen on some TVs: the general settings then, and nothing at worst.
    for (action in arrayOf(Settings.ACTION_DISPLAY_SETTINGS, Settings.ACTION_SETTINGS)) {
        if (runCatching { context.startActivity(Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }.isSuccess) return
    }
}
