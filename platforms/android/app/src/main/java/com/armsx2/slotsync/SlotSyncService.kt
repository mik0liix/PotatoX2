// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

package com.armsx2.slotsync

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.util.Log
import com.armsx2.i18n.I18n

/**
 * The background slot receiver, in its own small process (":slotsync" in the manifest), so the
 * emulator's process can close while slots still arrive. It never loads the core: what it needs
 * from the app (save folders, save-state version, language) the app wrote beforehand
 * ([SlotSyncPeers.saveReceiverSnapshot]).
 *
 * A foreground service keeps the process alive and on the network through Doze. It does no work of
 * its own: the sockets sleep in accept()/receive() until a paired device connects, so the cost is
 * one quiet notification and no CPU.
 */
class SlotSyncService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        SlotSyncPeers.snapshotLanguage(this)?.let { I18n.useLanguage(this, it) }
        val started = runCatching {
            startForeground(NOTIFICATION_ID, notification(this, I18n.get("slotsync.bg.text")),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
        }
        if (started.isFailure) {
            Log.w(TAG, "foreground start refused", started.exceptionOrNull())
            stopSelf()
            return START_NOT_STICKY
        }
        SlotSync.onReceiverStarted(this)
        // Not sticky: a restart without the app in view could not become a foreground service.
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        SlotSync.onReceiverStopped()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "SlotSync"
        private const val CHANNEL = "slotsync-background"
        private const val NOTIFICATION_ID = 0x5106

        /** Called from the app's process while it is in view; starting an already running receiver is harmless. */
        fun start(context: Context) {
            runCatching { context.startForegroundService(Intent(context, SlotSyncService::class.java)) }
                .onFailure { Log.w(TAG, "receiver start failed", it) }
        }

        fun stop(context: Context) {
            runCatching { context.stopService(Intent(context, SlotSyncService::class.java)) }
        }

        /** The receiver's notification line says what arrived last (a toast is lost with the screen off). */
        internal fun showReceived(context: Context, text: String) {
            runCatching {
                context.getSystemService(NotificationManager::class.java)?.notify(NOTIFICATION_ID, notification(context, text))
            }
        }

        private fun notification(context: Context, text: String): Notification {
            val manager = context.getSystemService(NotificationManager::class.java)
            if (manager?.getNotificationChannel(CHANNEL) == null) {
                manager?.createNotificationChannel(
                    NotificationChannel(CHANNEL, I18n.get("slotsync.bg.channel"), NotificationManager.IMPORTANCE_MIN).apply {
                        setShowBadge(false)
                    }
                )
            }
            val open = context.packageManager.getLaunchIntentForPackage(context.packageName)?.let {
                PendingIntent.getActivity(context, 0, it, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
            }
            return Notification.Builder(context, CHANNEL)
                .setSmallIcon(android.R.drawable.stat_notify_sync_noanim)
                .setContentTitle(I18n.get("slotsync.bg.title"))
                .setContentText(text)
                .setOngoing(true)
                .setContentIntent(open)
                .build()
        }
    }
}
