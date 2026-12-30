// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

package com.armsx2.slotsync

import android.Manifest
import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.location.LocationManager
import android.net.wifi.p2p.WifiP2pConfig
import android.net.wifi.p2p.WifiP2pInfo
import android.net.wifi.p2p.WifiP2pManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.compose.runtime.mutableStateOf
import androidx.core.content.ContextCompat
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * A link between two devices with no router: Wi-Fi Direct. One device opens a group of its own (the
 * receiving one, or the one that pressed Create while pairing), the other joins it by name. The name
 * and passphrase are worked out on both sides, so the system asks nobody for a code. They only open
 * the link; who may pair or send is still settled by the pairing code and the pair's secret
 * ([SlotSync]), exactly as on a shared Wi-Fi.
 *
 * Nothing here runs by itself: a group exists from the button until the transfer ends, the screen
 * closes, the app leaves view with nobody linked, or [HOST_MS] passes. All of it runs on the main
 * looper; only [joinPeer] waits, on its caller's thread.
 */
internal object SlotSyncDirect {
    enum class State { OFF, OPENING, WAITING, JOINING, LINKED, FAILED }

    /** The link as the screens show it. [error] is a string key, set with FAILED. */
    data class Link(val state: State, val error: String? = null)

    val link = mutableStateOf(Link(State.OFF))

    private const val TAG = "SlotSyncDirect"
    private const val HOST_MS = 3 * 60_000L
    private const val JOIN_MS = 45_000L
    private const val JOIN_AGAIN_MS = 12_000L
    private const val RETRY_MS = 2_000L

    // A group with someone in it is left alone past HOST_MS, to not cut a transfer, but not for ever.
    private const val LINKED_MS = 20 * 60_000L
    private const val PAIR_ROLE = "pairing"

    private val main = Handler(Looper.getMainLooper())
    private var manager: WifiP2pManager? = null
    private var channel: WifiP2pManager.Channel? = null
    private var receiver: BroadcastReceiver? = null
    private var receiverContext: Context? = null
    private var waiter: CountDownLatch? = null
    private var generation = 0
    private var hosting = false

    fun supported(context: Context): Boolean =
        context.packageManager.hasSystemFeature(PackageManager.FEATURE_WIFI_DIRECT)

    /**
     * What must be asked for at run time: Nearby devices from Android 13, precise location before it
     * (the system's rule for Wi-Fi Direct; asked together with the coarse one, as Android 12 wants).
     */
    fun permissions(): Array<String> =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) arrayOf(Manifest.permission.NEARBY_WIFI_DEVICES)
        else arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)

    fun granted(context: Context): Boolean =
        ContextCompat.checkSelfPermission(context, permissions()[0]) == PackageManager.PERMISSION_GRANTED

    /** Before Android 13 the system also keeps Wi-Fi Direct shut while location is switched off. */
    private fun locationOff(context: Context): Boolean =
        Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU &&
            context.getSystemService(LocationManager::class.java)?.isLocationEnabled == false

    // ---------------------------------------------------------------- the group's name

    /** Network name and passphrase of the group [role] opens: the same on both sides. */
    internal fun credentials(role: String): Pair<String, String> {
        val hex = MessageDigest.getInstance("SHA-256").digest("potatox2-direct|$role".toByteArray())
            .joinToString("") { "%02x".format(it) }
        // The system wants "DIRECT-" and two characters first.
        return "DIRECT-px-${hex.substring(0, 10)}" to hex.substring(10, 34)
    }

    // ---------------------------------------------------------------- both roles

    /** Open a group and wait in it: for pairing ([forPairing]), or for a paired device to send slots here. */
    fun host(context: Context, forPairing: Boolean) =
        begin(context, if (forPairing) PAIR_ROLE else SlotSyncPeers.selfId(context), host = true, HOST_MS)

    /** Join the group the other device opened for pairing. */
    fun joinForPairing(context: Context) = begin(context, PAIR_ROLE, host = false, JOIN_MS)

    /**
     * Join the group [peerId] receives in, waiting for the link (not on the main thread). Returns
     * whether it came up; the caller closes it when done.
     */
    fun joinPeer(context: Context, peerId: String): Boolean {
        val up = CountDownLatch(1)
        main.post { begin(context, peerId, host = false, JOIN_MS, up) }
        up.await(JOIN_MS + 5_000, TimeUnit.MILLISECONDS)
        return link.value.state == State.LINKED
    }

    fun close() {
        if (Looper.myLooper() != Looper.getMainLooper()) {
            main.post { close() }
            return
        }
        stop(Link(State.OFF))
    }

    /** The app left view: a link nobody uses closes; one in use ends with its transfer. */
    fun onAppHidden() {
        if (link.value.state != State.LINKED) close()
    }

    @SuppressLint("MissingPermission") // granted() is checked first
    private fun begin(context: Context, role: String, host: Boolean, limit: Long, up: CountDownLatch? = null) {
        val ctx = context.applicationContext
        stop(Link(State.OFF))
        val gen = ++generation
        waiter = up
        fun fail(key: String) {
            if (gen == generation) stop(Link(State.FAILED, key))
        }
        if (!supported(ctx)) return fail("slotsync.direct.unsupported")
        if (!granted(ctx)) return fail("slotsync.direct.noPermission")
        if (locationOff(ctx)) return fail("slotsync.direct.locationOff")
        val m = ctx.getSystemService(WifiP2pManager::class.java) ?: return fail("slotsync.direct.unsupported")
        val c = m.initialize(ctx, Looper.getMainLooper()) { fail("slotsync.direct.failed") }
            ?: return fail("slotsync.direct.unsupported")
        manager = m
        channel = c
        hosting = host
        link.value = Link(if (host) State.OPENING else State.JOINING)

        val r = object : BroadcastReceiver() {
            override fun onReceive(c2: Context, intent: Intent) {
                if (gen != generation) return
                when (intent.action) {
                    WifiP2pManager.WIFI_P2P_STATE_CHANGED_ACTION -> {
                        val state = intent.getIntExtra(WifiP2pManager.EXTRA_WIFI_STATE, WifiP2pManager.WIFI_P2P_STATE_ENABLED)
                        if (state == WifiP2pManager.WIFI_P2P_STATE_DISABLED) fail("slotsync.direct.wifiOff")
                    }
                    WifiP2pManager.WIFI_P2P_CONNECTION_CHANGED_ACTION -> look(m, c, gen)
                }
            }
        }
        receiver = r
        receiverContext = ctx
        ContextCompat.registerReceiver(
            ctx, r,
            IntentFilter().apply {
                addAction(WifiP2pManager.WIFI_P2P_STATE_CHANGED_ACTION)
                addAction(WifiP2pManager.WIFI_P2P_CONNECTION_CHANGED_ACTION)
            },
            // Both are the system's own broadcasts, which reach an unexported receiver.
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        main.postDelayed({
            if (link.value.state != State.LINKED) fail(if (host) "slotsync.direct.nobody" else "slotsync.direct.notFound")
        }, limit)
        main.postDelayed({ if (gen == generation) stop(Link(State.OFF)) }, LINKED_MS)

        val (name, pass) = credentials(role)
        val config = WifiP2pConfig.Builder().setNetworkName(name).setPassphrase(pass).build()
        // A group left over from before (this app's or another's) would make the new one "busy".
        val go = { start(m, c, config, host, gen, ::fail) }
        m.removeGroup(c, listener({ go() }, { go() }))
    }

    @SuppressLint("MissingPermission")
    private fun start(
        m: WifiP2pManager, c: WifiP2pManager.Channel, config: WifiP2pConfig, host: Boolean, gen: Int, fail: (String) -> Unit,
    ) {
        if (gen != generation || link.value.state !in setOf(State.OPENING, State.JOINING)) return
        val again = { ms: Long -> main.postDelayed({ start(m, c, config, host, gen, fail) }, ms) }
        val done = listener(
            {
                if (gen == generation) {
                    // An accepted join says nothing yet: the other side may open its group later, so ask again
                    // until the link is up or the time is out. An opened group is open.
                    if (!host) again(JOIN_AGAIN_MS)
                    else if (link.value.state == State.OPENING) link.value = Link(State.WAITING)
                }
            },
            { reason ->
                Log.w(TAG, "${if (host) "open" else "join"} refused: $reason")
                // Busy for a moment after a removed group; the time limit ends the tries.
                if (reason == WifiP2pManager.P2P_UNSUPPORTED) fail("slotsync.direct.unsupported") else again(RETRY_MS)
            },
        )
        runCatching { if (host) m.createGroup(c, config, done) else m.connect(c, config, done) }
            .onFailure { Log.w(TAG, "start failed", it); fail("slotsync.direct.failed") }
    }

    /** The connection changed: is the link up, and is anyone in our group? Its last guest leaving closes a group. */
    @SuppressLint("MissingPermission")
    private fun look(m: WifiP2pManager, c: WifiP2pManager.Channel, gen: Int) {
        m.requestConnectionInfo(c) { info: WifiP2pInfo? ->
            if (gen != generation) return@requestConnectionInfo
            if (info == null || !info.groupFormed) {
                if (link.value.state == State.LINKED) stop(Link(State.OFF))
                return@requestConnectionInfo
            }
            if (!hosting) {
                if (!info.isGroupOwner) linked()
                return@requestConnectionInfo
            }
            runCatching {
                m.requestGroupInfo(c) { group ->
                    if (gen != generation) return@requestGroupInfo
                    if (!group?.clientList.isNullOrEmpty()) linked()
                    else if (link.value.state == State.LINKED) stop(Link(State.OFF))
                }
            }
        }
    }

    private fun linked() {
        if (link.value.state != State.LINKED) link.value = Link(State.LINKED)
        waiter?.countDown()
    }

    private fun stop(end: Link) {
        generation++
        val m = manager
        val c = channel
        val r = receiver
        manager = null
        channel = null
        receiver = null
        link.value = end
        waiter?.countDown()
        waiter = null
        if (r != null) runCatching { receiverContext?.unregisterReceiver(r) }
        receiverContext = null
        if (m != null && c != null) {
            // An attempt still under way is cancelled, a group is taken down; whichever does not apply fails quietly.
            val closeChannel = { runCatching { c.close() }; Unit }
            runCatching {
                m.cancelConnect(c, null)
                m.removeGroup(c, listener({ closeChannel() }, { closeChannel() }))
            }
        }
    }

    private fun listener(ok: () -> Unit, bad: (Int) -> Unit) = object : WifiP2pManager.ActionListener {
        override fun onSuccess() = ok()
        override fun onFailure(reason: Int) = bad(reason)
    }
}
