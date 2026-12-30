// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

package com.armsx2.slotsync

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.util.Log
import androidx.compose.runtime.mutableStateOf
import com.armsx2.i18n.I18n
import com.armsx2.remoteplay.RemotePlayLocalNetwork
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

private const val TAG = "SlotSync"

/** What the send button shows: searching, a percentage, then one closing line. */
sealed interface SlotSyncStatus {
    data object Searching : SlotSyncStatus
    data class Sending(val peer: String, val percent: Int) : SlotSyncStatus
    data class Done(val text: String) : SlotSyncStatus
    data class Failed(val text: String) : SlotSyncStatus
}

/** A device found on the Wi-Fi while pairing. */
data class SlotSyncDevice(val id: String, val name: String, val host: String, val port: Int, val pairing: Boolean)

/** A pairing waiting for the user: both screens show [code]; the user says whether they match. */
class SlotSyncPairOffer(val peerName: String, val code: String, internal val decide: (Boolean) -> Unit) {
    fun accept() = decide(true)
    fun reject() = decide(false)
}

/**
 * Save-slot transfer between paired devices on the same Wi-Fi. Nothing runs during play unless the
 * user presses Send: the listener only waits on its socket, and a transfer runs on one background
 * thread at the lowest priority.
 *
 * Pairing is done once, on both devices at the same time: each lists the other, one is chosen, both
 * show the same six digits, and both confirm. From then on the devices know a shared secret and
 * every transfer is encrypted with keys derived from it; a device that was not paired is refused.
 */
object SlotSync {
    val status = mutableStateOf<SlotSyncStatus?>(null)
    val pairOffer = mutableStateOf<SlotSyncPairOffer?>(null)
    val pairNotice = mutableStateOf<String?>(null)
    val pairingDevices = mutableStateOf<List<SlotSyncDevice>>(emptyList())

    private val main = Handler(Looper.getMainLooper())
    private var appContext: Context? = null
    private var server: ServerSocket? = null
    private var advertiser: Advertiser? = null
    private var pairingOpen = false
    private var pairBrowser: Browser? = null
    @Volatile private var sending = false

    // ---------------------------------------------------------------- lifecycle

    /** The app is in view: listen for paired devices (only when there are any, or pairing is open). */
    fun onAppVisible(context: Context) {
        appContext = context.applicationContext
        visible = true
        refreshListener()
    }

    /** The app left view: its own listener closes (the background receiver, if on, stays). */
    fun onAppHidden() {
        visible = false
        SlotSyncDirect.onAppHidden()
        refreshListener()
    }

    /**
     * Background receiving runs in its own small process (":slotsync", [SlotSyncService]): the
     * emulator's process, with the core and its memory, can close while slots still arrive. While it
     * is on, the receiver owns the sockets and the app does not listen, except while pairing is open
     * (the code has to show in the app), when the receiver is stopped for that time.
     *
     * The receiver holds no multicast lock: blocked sockets cost no CPU, while the lock keeps the
     * Wi-Fi radio waking for every multicast packet on the network. The app holds one while it is in
     * view. Otherwise discovery rests on plain broadcasts, DNS-SD (answered by the system daemon) and
     * the sender's remembered address.
     */
    internal fun onReceiverStarted(context: Context) {
        SlotSyncStore.inReceiverProcess = true
        SlotSyncStore.receiverContext = context.applicationContext
        appContext = context.applicationContext
        SlotSyncPeers.snapshotLanguage(context)?.let { I18n.useLanguage(context, it) }
        refreshListener()
    }

    internal fun onReceiverStopped() {
        stopListener()
    }

    fun backgroundEnabled(context: Context): Boolean = SlotSyncPeers.background(context)

    fun setBackgroundEnabled(context: Context, on: Boolean) {
        appContext = context.applicationContext
        SlotSyncPeers.setBackground(context, on)
        refreshListener()
    }

    @Volatile private var visible = false
    private var portRetries = 0

    private fun refreshListener() {
        val ctx = appContext ?: return
        val paired = SlotSyncPeers.all(ctx).isNotEmpty()
        val granted = RemotePlayLocalNetwork.granted(ctx)
        val background = paired && granted && SlotSyncPeers.background(ctx)
        val wanted: Boolean
        if (SlotSyncStore.inReceiverProcess) {
            wanted = background
        } else {
            val receiver = background && !pairingOpen
            if (receiver) {
                SlotSyncPeers.saveReceiverSnapshot(
                    ctx,
                    SlotSyncStore.roots(ctx).map { it.absolutePath },
                    runCatching { com.armsx2.runtime.MainActivityRuntime.assetCopyRoot(ctx) }.getOrDefault(""),
                    SlotSyncStore.ownVersion(ctx) ?: -1,
                    I18n.current,
                )
            }
            wanted = visible && (pairingOpen || (paired && !receiver))
            // The app's own sockets close first, so the receiver finds the fixed port free. The
            // receiver is started only from a visible app (Android refuses a background start).
            if (!wanted || !granted) stopListener()
            if (receiver) {
                if (visible) SlotSyncService.start(ctx)
            } else {
                SlotSyncService.stop(ctx)
            }
            holdAppLock(ctx, visible && granted && (wanted || receiver))
        }
        if (!wanted || !granted) {
            stopListener()
            return
        }
        // The same port each time where it is free, so the address remembered for a peer still holds.
        // Just after the background receiver was told to stop it may still hold the port for a
        // moment: wait for it a little (on the main looper, never blocking) before taking any port.
        val preferred = if (server == null) runCatching { ServerSocket(SlotSyncProtocol.PREFERRED_TCP_PORT) }.getOrNull() else null
        if (server == null && preferred == null && !SlotSyncStore.inReceiverProcess && portRetries < 10) {
            portRetries++
            main.postDelayed({ refreshListener() }, 150)
            return
        }
        portRetries = 0
        val socket = server ?: (preferred ?: runCatching { ServerSocket(0) }.getOrNull())?.also { s ->
            server = s
            thread(name = "slotsync-listen", isDaemon = true) { acceptLoop(ctx, s) }
        } ?: return
        if (responder == null) {
            responder = runCatching {
                java.net.DatagramSocket(null).apply {
                    reuseAddress = true
                    broadcast = true
                    bind(InetSocketAddress(SlotSyncProtocol.DISCOVERY_PORT))
                }
            }.getOrNull()?.also { u -> thread(name = "slotsync-discovery", isDaemon = true) { answerLoop(ctx, u) } }
        }
        advertiser?.unregister()
        advertiser = Advertiser(ctx).also { it.register(socket.localPort, pairingOpen) }
    }

    /** The app's multicast lock while it is in view: some Wi-Fi drivers drop broadcasts without one. */
    private fun holdAppLock(ctx: Context, on: Boolean) {
        if (on) {
            if (listenLock == null) listenLock = runCatching {
                ctx.getSystemService(WifiManager::class.java)?.createMulticastLock("armsx2-slotsync-listen")?.apply {
                    setReferenceCounted(false)
                    acquire()
                }
            }.getOrNull()
        } else {
            runCatching { listenLock?.release() }
            listenLock = null
        }
    }

    private fun stopListener() {
        advertiser?.unregister()
        advertiser = null
        runCatching { server?.close() }
        server = null
        runCatching { responder?.close() }
        responder = null
    }

    private var responder: java.net.DatagramSocket? = null
    private var listenLock: WifiManager.MulticastLock? = null

    /** Answers discovery queries with this device's id, name, TCP port and pairing state. */
    private fun answerLoop(ctx: Context, socket: java.net.DatagramSocket) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_LOWEST)
        val buf = ByteArray(512)
        val self = SlotSyncPeers.selfId(ctx)
        while (!socket.isClosed) {
            val packet = java.net.DatagramPacket(buf, buf.size)
            if (runCatching { socket.receive(packet) }.isFailure) break
            runCatching {
                val input = DataInputStream(ByteArrayInputStream(packet.data, packet.offset, packet.length))
                val magic = ByteArray(4).also(input::readFully)
                if (!magic.contentEquals(SlotSyncProtocol.DISCOVERY_MAGIC) || input.readUnsignedByte() != SlotSyncProtocol.VERSION) return@runCatching
                if (input.readUnsignedByte() != SlotSyncProtocol.DISCOVERY_QUERY) return@runCatching
                if (input.readUTF() == self) return@runCatching // our own broadcast
                val port = server?.localPort ?: return@runCatching
                val reply = ByteArrayOutputStream().also { b ->
                    DataOutputStream(b).apply {
                        write(SlotSyncProtocol.DISCOVERY_MAGIC)
                        writeByte(SlotSyncProtocol.VERSION)
                        writeByte(SlotSyncProtocol.DISCOVERY_REPLY)
                        writeUTF(self)
                        writeUTF(SlotSyncPeers.selfName())
                        writeInt(port)
                        writeBoolean(pairingOpen)
                        flush()
                    }
                }.toByteArray()
                socket.send(java.net.DatagramPacket(reply, reply.size, packet.address, packet.port))
            }
        }
    }

    /** Every IPv4 broadcast address of this device's networks (the hotspot's own included), plus the general one. */
    private fun broadcastAddresses(): List<java.net.InetAddress> {
        val out = LinkedHashSet<java.net.InetAddress>()
        runCatching {
            java.net.NetworkInterface.getNetworkInterfaces()?.toList().orEmpty()
                .filter { runCatching { it.isUp && !it.isLoopback }.getOrDefault(false) }
                .flatMap { it.interfaceAddresses }
                .mapNotNull { it.broadcast }
                .forEach { out += it }
        }
        runCatching { out += java.net.InetAddress.getByName("255.255.255.255") }
        return out.toList()
    }

    /** Asks every network who is there for [ms] milliseconds; the answers, by device id. */
    private fun probe(ctx: Context, ms: Long): Map<String, SlotSyncDevice> {
        val found = LinkedHashMap<String, SlotSyncDevice>()
        val self = SlotSyncPeers.selfId(ctx)
        runCatching {
            java.net.DatagramSocket().use { socket ->
                socket.broadcast = true
                val query = ByteArrayOutputStream().also { b ->
                    DataOutputStream(b).apply {
                        write(SlotSyncProtocol.DISCOVERY_MAGIC)
                        writeByte(SlotSyncProtocol.VERSION)
                        writeByte(SlotSyncProtocol.DISCOVERY_QUERY)
                        writeUTF(self)
                        flush()
                    }
                }.toByteArray()
                val targets = broadcastAddresses()
                val end = System.currentTimeMillis() + ms
                var nextSend = 0L
                val buf = ByteArray(512)
                while (System.currentTimeMillis() < end) {
                    val now = System.currentTimeMillis()
                    if (now >= nextSend) {
                        // Three rounds: a single datagram on a busy Wi-Fi is easily lost.
                        targets.forEach { a ->
                            runCatching { socket.send(java.net.DatagramPacket(query, query.size, a, SlotSyncProtocol.DISCOVERY_PORT)) }
                        }
                        nextSend = now + ms / 3
                    }
                    socket.soTimeout = (minOf(end, nextSend) - now).coerceIn(20, 1000).toInt()
                    val packet = java.net.DatagramPacket(buf, buf.size)
                    if (runCatching { socket.receive(packet) }.isFailure) continue
                    runCatching {
                        val input = DataInputStream(ByteArrayInputStream(packet.data, packet.offset, packet.length))
                        val magic = ByteArray(4).also(input::readFully)
                        if (!magic.contentEquals(SlotSyncProtocol.DISCOVERY_MAGIC) || input.readUnsignedByte() != SlotSyncProtocol.VERSION) return@runCatching
                        if (input.readUnsignedByte() != SlotSyncProtocol.DISCOVERY_REPLY) return@runCatching
                        val id = input.readUTF()
                        val name = input.readUTF()
                        val port = input.readInt()
                        val pairing = input.readBoolean()
                        if (id != self) found[id] = SlotSyncDevice(id, name, packet.address.hostAddress ?: return@runCatching, port, pairing)
                    }
                }
            }
        }
        return found
    }

    /** debug.armsx2.slotsync.nonsd 1: find devices without DNS-SD, as on a hotspot where it does not work. */
    private val noNsd: Boolean by lazy {
        runCatching {
            Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
                .invoke(null, "debug.armsx2.slotsync.nonsd") as String == "1"
        }.getOrDefault(false)
    }

    private fun acceptLoop(ctx: Context, socket: ServerSocket) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_LOWEST)
        while (!socket.isClosed) {
            val client = runCatching { socket.accept() }.getOrNull() ?: break
            thread(name = "slotsync-in", isDaemon = true) {
                Process.setThreadPriority(Process.THREAD_PRIORITY_LOWEST)
                client.use { runCatching { serve(ctx, it) }.onFailure { e -> Log.w(TAG, "incoming failed", e) } }
            }
        }
    }

    private fun serve(ctx: Context, socket: Socket) {
        socket.soTimeout = 30_000
        val input = DataInputStream(BufferedInputStream(socket.getInputStream()))
        val output = DataOutputStream(BufferedOutputStream(socket.getOutputStream()))
        val magic = ByteArray(4).also(input::readFully)
        if (!magic.contentEquals(SlotSyncProtocol.MAGIC) || input.readUnsignedByte() != SlotSyncProtocol.VERSION) return
        when (input.readUnsignedByte()) {
            SlotSyncProtocol.TYPE_PAIR -> pairAsServer(ctx, socket, input, output)
            SlotSyncProtocol.TYPE_SYNC -> {
                // The screen may be off: hold the CPU awake only for the length of one transfer.
                val wake = if (visible) null else runCatching {
                    ctx.getSystemService(android.os.PowerManager::class.java)
                        ?.newWakeLock(android.os.PowerManager.PARTIAL_WAKE_LOCK, "armsx2:slotsync-receive")
                        ?.apply { acquire(10 * 60_000L) }
                }.getOrNull()
                try {
                    receive(ctx, input, output)
                } finally {
                    runCatching { wake?.release() }
                }
            }
        }
    }

    // ---------------------------------------------------------------- pairing

    /** The pairing screen opened: announce this device as pairing and list the others. */
    fun openPairing(context: Context) {
        appContext = context.applicationContext
        pairingOpen = true
        pairNotice.value = null
        refreshListener()
        val ctx = context.applicationContext
        val self = SlotSyncPeers.selfId(ctx)
        // Two ways of finding the others, merged: DNS-SD and the broadcast probe (hotspots).
        var viaNsd = emptyList<SlotSyncDevice>()
        var viaProbe = emptyMap<String, SlotSyncDevice>()
        val publish = {
            val merged = LinkedHashMap<String, SlotSyncDevice>()
            viaNsd.forEach { merged[it.id] = it }
            viaProbe.values.forEach { merged[it.id] = it }
            pairingDevices.value = merged.values.filter { it.id != self }
        }
        pairBrowser?.stop()
        pairBrowser = if (noNsd) null else Browser(ctx) { devices ->
            viaNsd = devices
            publish()
        }.also { it.start() }
        val generation = ++pairGeneration
        thread(name = "slotsync-pairprobe", isDaemon = true) {
            Process.setThreadPriority(Process.THREAD_PRIORITY_LOWEST)
            while (pairingOpen && generation == pairGeneration) {
                val got = probe(ctx, 1500)
                main.post {
                    if (generation == pairGeneration) {
                        viaProbe = got
                        publish()
                    }
                }
                Thread.sleep(1500)
            }
        }
    }

    @Volatile private var pairGeneration = 0

    fun closePairing() {
        pairGeneration++
        pairingOpen = false
        pairBrowser?.stop()
        pairBrowser = null
        pairingDevices.value = emptyList()
        pairOffer.value?.reject()
        pairOffer.value = null
        SlotSyncDirect.close()
        refreshListener()
    }

    /** Pair with [device] (chosen on this screen; the other device must have its pairing screen open). */
    fun pairWith(context: Context, device: SlotSyncDevice) {
        val ctx = context.applicationContext
        pairNotice.value = I18n.get("slotsync.pair.connecting")
        thread(name = "slotsync-pair", isDaemon = true) {
            runCatching {
                Socket().use { socket ->
                    socket.connect(InetSocketAddress(device.host, device.port), 5_000)
                    socket.soTimeout = 150_000
                    val input = DataInputStream(BufferedInputStream(socket.getInputStream()))
                    val output = DataOutputStream(BufferedOutputStream(socket.getOutputStream()))
                    val keys = SlotSyncCrypto.newKeyPair()
                    val selfId = SlotSyncPeers.selfId(ctx)
                    output.write(SlotSyncProtocol.MAGIC)
                    output.writeByte(SlotSyncProtocol.VERSION)
                    output.writeByte(SlotSyncProtocol.TYPE_PAIR)
                    output.writeUTF(selfId)
                    output.writeUTF(SlotSyncPeers.selfName())
                    writeBytes(output, keys.public.encoded)
                    output.flush()
                    if (input.readUnsignedByte() != 1) {
                        pairNotice.value = I18n.get("slotsync.pair.notOpen")
                        return@use
                    }
                    val peerId = input.readUTF()
                    val peerName = input.readUTF()
                    val peerKey = SlotSyncCrypto.publicKey(readBytes(input, 1024))
                    finishPairing(ctx, input, output, keys, selfId, peerId, peerName, peerKey)
                }
            }.onFailure {
                Log.w(TAG, "pairing failed", it)
                pairNotice.value = I18n.get("slotsync.pair.failed")
            }
        }
    }

    private fun pairAsServer(ctx: Context, socket: Socket, input: DataInputStream, output: DataOutputStream) {
        socket.soTimeout = 150_000
        val peerId = input.readUTF()
        val peerName = input.readUTF()
        val peerKey = SlotSyncCrypto.publicKey(readBytes(input, 1024))
        if (!pairingOpen) {
            output.writeByte(0)
            output.flush()
            return
        }
        val keys = SlotSyncCrypto.newKeyPair()
        val selfId = SlotSyncPeers.selfId(ctx)
        output.writeByte(1)
        output.writeUTF(selfId)
        output.writeUTF(SlotSyncPeers.selfName())
        writeBytes(output, keys.public.encoded)
        output.flush()
        finishPairing(ctx, input, output, keys, selfId, peerId, peerName, peerKey)
    }

    /** Both sides: show the code, wait for the user here, swap answers, keep the pair if both said yes. */
    private fun finishPairing(
        ctx: Context, input: DataInputStream, output: DataOutputStream,
        keys: java.security.KeyPair, selfId: String, peerId: String, peerName: String, peerKey: java.security.PublicKey,
    ) {
        val secret = SlotSyncCrypto.pairSecret(keys, peerKey, selfId, peerId)
        val code = SlotSyncCrypto.pairCode(secret)
        val latch = CountDownLatch(1)
        var answer = false
        val offer = SlotSyncPairOffer(peerName, code) { yes ->
            answer = yes
            latch.countDown()
        }
        main.post { pairOffer.value = offer }
        val decided = latch.await(120, TimeUnit.SECONDS)
        main.post { if (pairOffer.value === offer) pairOffer.value = null }
        val mine = decided && answer
        output.writeByte(if (mine) 1 else 0)
        output.flush()
        val theirs = input.readUnsignedByte() == 1
        if (mine && theirs) {
            SlotSyncPeers.save(ctx, SlotSyncPeer(peerId, peerName, secret))
            pairNotice.value = I18n.get("slotsync.pair.done").format(peerName)
            main.post { refreshListener() }
        } else {
            pairNotice.value = I18n.get("slotsync.pair.cancelled")
        }
    }

    /** A paired device as the pairing screen lists it, with its "send here" tick. */
    data class PeerRow(val id: String, val name: String, val enabled: Boolean)

    fun peers(context: Context): List<PeerRow> = SlotSyncPeers.all(context).map { PeerRow(it.id, it.name, it.enabled) }

    fun setPeerEnabled(context: Context, id: String, enabled: Boolean) = SlotSyncPeers.setEnabled(context, id, enabled)

    fun unpair(context: Context, id: String) {
        SlotSyncPeers.remove(context, id)
        refreshListener()
    }

    // ---------------------------------------------------------------- sending

    /**
     * Send the slots of the games in [stems] (null: every game) to every paired device found on the
     * Wi-Fi, or with [direct] to each one over a link of its own ([SlotSyncDirect]), which that device
     * opened to receive. Only contents the other device has never had go; progress lands in [status].
     */
    fun send(context: Context, stems: Set<String>?, direct: Boolean = false) {
        if (sending) return
        val ctx = context.applicationContext
        appContext = ctx
        sending = true
        status.value = SlotSyncStatus.Searching
        thread(name = "slotsync-send", isDaemon = true) {
            Process.setThreadPriority(Process.THREAD_PRIORITY_LOWEST)
            val result = runCatching { sendAll(ctx, stems, direct) }.getOrElse {
                Log.w(TAG, "send failed", it)
                SlotSyncStatus.Failed(I18n.get("slotsync.send.failed"))
            }
            main.post {
                status.value = result
                sending = false
                // Said as a toast too, for whoever left the screen (or uses PS2 Mode's menus).
                val text = (result as? SlotSyncStatus.Done)?.text ?: (result as? SlotSyncStatus.Failed)?.text
                if (text != null) runCatching { com.armsx2.ui.ps2.ps2Toast(ctx, text, long = true) }
            }
        }
    }

    private class Outgoing(val slot: SlotSyncStore.Slot, val sha: String, val version: Int)

    private fun sendAll(ctx: Context, stems: Set<String>?, direct: Boolean): SlotSyncStatus {
        val paired = SlotSyncPeers.all(ctx)
        if (paired.isEmpty()) return SlotSyncStatus.Failed(I18n.get("slotsync.send.noPeers"))
        val peers = paired.filter { it.enabled }
        if (peers.isEmpty()) return SlotSyncStatus.Failed(I18n.get("slotsync.send.noneTicked"))
        if (!RemotePlayLocalNetwork.granted(ctx)) return SlotSyncStatus.Failed(I18n.get("slotsync.send.noNetwork"))
        val slots = SlotSyncStore.liveSlots(ctx, stems)
        if (slots.isEmpty()) return SlotSyncStatus.Failed(I18n.get("slotsync.send.nothing"))
        val outgoing = slots.sortedBy { it.modified }.map {
            Outgoing(it, SlotSyncStore.hash(ctx, it.file), SlotSyncStore.stateVersion(it.file))
        }

        if (direct) return sendDirect(ctx, peers, outgoing)
        val found = findPeers(ctx, peers.map { it.id }.toSet())

        val lines = ArrayList<String>()
        var reached = 0
        for (peer in peers) {
            // Where the network said it is, else where it answered last time.
            val candidates = listOfNotNull(
                found[peer.id],
                peer.lastHost?.takeIf { peer.lastPort > 0 }?.let { SlotSyncDevice(peer.id, peer.name, it, peer.lastPort, false) },
            ).distinctBy { it.host to it.port }
            if (candidates.isEmpty()) continue
            var line: String? = null
            for (device in candidates) {
                line = runCatching { sendTo(ctx, peer, device, outgoing) }.onFailure {
                    Log.w(TAG, "send to ${peer.name} at ${device.host}:${device.port} failed", it)
                }.getOrNull()
                if (line != null) {
                    SlotSyncPeers.setLastAddress(ctx, peer.id, device.host, device.port)
                    break
                }
            }
            // Not answering at its last address is the same as not found; only a found one that failed is said.
            if (line != null) reached++
            if (line != null || found.containsKey(peer.id)) lines += line ?: I18n.get("slotsync.send.failedTo").format(peer.name)
        }
        if (lines.isEmpty()) return SlotSyncStatus.Failed(I18n.get("slotsync.send.notFound"))
        return if (reached == 0) SlotSyncStatus.Failed(lines.joinToString("\n")) else SlotSyncStatus.Done(lines.joinToString("\n"))
    }

    /** To each ticked device over the link it opened to receive: join, send, leave. */
    private fun sendDirect(ctx: Context, peers: List<SlotSyncPeer>, outgoing: List<Outgoing>): SlotSyncStatus {
        val lines = ArrayList<String>()
        var error: String? = null
        for (peer in peers) {
            try {
                if (!SlotSyncDirect.joinPeer(ctx, peer.id)) {
                    error = SlotSyncDirect.link.value.error ?: error
                    continue
                }
                // The link is up a moment before its address answers. Whoever answers must be this very device.
                var line: String? = null
                for (attempt in 0 until 5) {
                    val device = probe(ctx, 1500)[peer.id] ?: continue
                    line = runCatching { sendTo(ctx, peer, device, outgoing) }.onFailure {
                        Log.w(TAG, "direct send to ${peer.name} failed", it)
                    }.getOrNull()
                    if (line != null) break
                }
                lines += line ?: return SlotSyncStatus.Failed(I18n.get("slotsync.send.failedTo").format(peer.name))
            } finally {
                SlotSyncDirect.close()
            }
        }
        if (lines.isEmpty()) return SlotSyncStatus.Failed(I18n.get(error ?: "slotsync.direct.notFound"))
        return SlotSyncStatus.Done(lines.joinToString("\n"))
    }

    private fun sendTo(ctx: Context, peer: SlotSyncPeer, device: SlotSyncDevice, outgoing: List<Outgoing>): String {
        Socket().use { socket ->
            socket.connect(InetSocketAddress(device.host, device.port), 5_000)
            socket.soTimeout = 60_000
            val input = DataInputStream(BufferedInputStream(socket.getInputStream()))
            val output = DataOutputStream(BufferedOutputStream(socket.getOutputStream(), 1 shl 16))
            val clientNonce = SlotSyncCrypto.nonce()
            output.write(SlotSyncProtocol.MAGIC)
            output.writeByte(SlotSyncProtocol.VERSION)
            output.writeByte(SlotSyncProtocol.TYPE_SYNC)
            output.writeUTF(SlotSyncPeers.selfId(ctx))
            output.write(clientNonce)
            output.flush()
            if (input.readUnsignedByte() != 1) return I18n.get("slotsync.send.notPaired").format(peer.name)
            val serverNonce = ByteArray(32).also(input::readFully)
            val channel = SecureChannel(input, output, SlotSyncCrypto.sessionKey(peer.secret, clientNonce, serverNonce), isClient = true)

            channel.send(message(SlotSyncProtocol.MSG_MANIFEST) {
                writeInt(outgoing.size)
                outgoing.forEach {
                    writeUTF(it.slot.stem)
                    writeUTF(it.sha)
                    writeLong(it.slot.size)
                    writeInt(it.version)
                }
            })
            val want = DataInputStream(ByteArrayInputStream(channel.receive()))
            if (want.readUnsignedByte() != SlotSyncProtocol.MSG_WANT) throw IOException("expected want")
            val refused = want.readInt()
            val wanted = List(want.readInt()) { want.readInt() }.filter { it in outgoing.indices }
            // Everything the other device has, or now gets, is known here too: deleting a slot on
            // one device must not have it come back from the other.
            outgoing.forEachIndexed { i, o -> if (i !in wanted) SlotSyncStore.remember(ctx, o.slot.stem, o.sha) }
            if (wanted.isEmpty()) {
                return if (refused > 0) I18n.get("slotsync.send.incompatible").format(peer.name, refused)
                else I18n.get("slotsync.send.upToDate").format(peer.name)
            }

            val total = wanted.sumOf { outgoing[it].slot.size }.coerceAtLeast(1)
            var sent = 0L
            var shown = -1
            val buf = ByteArray(SlotSyncProtocol.CHUNK + 1)
            for (i in wanted) {
                val o = outgoing[i]
                channel.send(message(SlotSyncProtocol.MSG_FILE) {
                    writeInt(i)
                    writeLong(o.slot.file.length())
                })
                o.slot.file.inputStream().use { file ->
                    while (true) {
                        val n = file.read(buf, 1, SlotSyncProtocol.CHUNK)
                        if (n < 0) break
                        buf[0] = SlotSyncProtocol.MSG_CHUNK.toByte()
                        channel.send(buf, n + 1)
                        sent += n
                        val percent = (sent * 100 / total).toInt().coerceAtMost(99)
                        if (percent != shown) {
                            shown = percent
                            main.post { status.value = SlotSyncStatus.Sending(peer.name, percent) }
                        }
                    }
                }
                channel.send(byteArrayOf(SlotSyncProtocol.MSG_FILE_END.toByte()))
            }
            val result = DataInputStream(ByteArrayInputStream(channel.receive()))
            if (result.readUnsignedByte() != SlotSyncProtocol.MSG_RESULT) throw IOException("expected result")
            var placed = 0
            repeat(result.readInt()) {
                val index = result.readInt()
                val slot = result.readInt()
                if (slot >= 0 && index in outgoing.indices) {
                    placed++
                    SlotSyncStore.remember(ctx, outgoing[index].slot.stem, outgoing[index].sha)
                }
            }
            main.post { status.value = SlotSyncStatus.Sending(peer.name, 100) }
            return I18n.get("slotsync.send.done").format(placed, peer.name)
        }
    }

    // ---------------------------------------------------------------- receiving

    private class Incoming(val stem: String, val sha: String, val size: Long)

    private fun receive(ctx: Context, input: DataInputStream, output: DataOutputStream) {
        val peerId = input.readUTF()
        val clientNonce = ByteArray(32).also(input::readFully)
        val peer = SlotSyncPeers.find(ctx, peerId)
        if (peer == null) {
            output.writeByte(0)
            output.flush()
            return
        }
        val serverNonce = SlotSyncCrypto.nonce()
        output.writeByte(1)
        output.write(serverNonce)
        output.flush()
        val channel = SecureChannel(input, output, SlotSyncCrypto.sessionKey(peer.secret, clientNonce, serverNonce), isClient = false)

        val manifest = DataInputStream(ByteArrayInputStream(channel.receive()))
        if (manifest.readUnsignedByte() != SlotSyncProtocol.MSG_MANIFEST) return
        val count = manifest.readInt().coerceIn(0, 10_000)
        val entries = ArrayList<Incoming>(count)
        val versions = IntArray(count)
        for (i in 0 until count) {
            entries += Incoming(manifest.readUTF(), manifest.readUTF(), manifest.readLong())
            versions[i] = manifest.readInt()
        }
        val known = HashMap<String, MutableSet<String>>()
        val wanted = ArrayList<Int>()
        var refused = 0
        for ((i, e) in entries.withIndex()) {
            if (!validStem(e.stem)) continue
            val have = known.getOrPut(e.stem.uppercase()) { SlotSyncStore.known(ctx, e.stem).toMutableSet() }
            if (e.sha in have) continue
            if (!SlotSyncStore.loadable(versions[i])) {
                refused++
                continue
            }
            have += e.sha
            wanted += i
        }
        channel.send(message(SlotSyncProtocol.MSG_WANT) {
            writeInt(refused)
            writeInt(wanted.size)
            wanted.forEach { writeInt(it) }
        })
        if (wanted.isEmpty()) return

        val placed = ArrayList<Pair<Int, Int>>()
        repeat(wanted.size) {
            val head = DataInputStream(ByteArrayInputStream(channel.receive()))
            if (head.readUnsignedByte() != SlotSyncProtocol.MSG_FILE) throw IOException("expected file")
            val index = head.readInt()
            val size = head.readLong()
            if (index !in wanted) throw IOException("unasked file")
            val e = entries[index]
            val part = SlotSyncStore.receiveTemp(ctx, e.stem)
            val md = MessageDigest.getInstance("SHA-256")
            var got = 0L
            try {
                part.outputStream().buffered(1 shl 16).use { out ->
                    while (true) {
                        val frame = channel.receive()
                        when (frame[0].toInt()) {
                            SlotSyncProtocol.MSG_CHUNK -> {
                                got += frame.size - 1
                                if (got > size) throw IOException("file longer than said")
                                out.write(frame, 1, frame.size - 1)
                                md.update(frame, 1, frame.size - 1)
                            }
                            SlotSyncProtocol.MSG_FILE_END -> break
                            else -> throw IOException("unexpected frame")
                        }
                    }
                }
                val sha = md.digest().joinToString("") { "%02x".format(it) }
                if (got != size || sha != e.sha) {
                    part.delete()
                    placed += index to -1
                } else {
                    val slot = SlotSyncStore.place(ctx, e.stem, part)
                    SlotSyncStore.remember(ctx, e.stem, e.sha)
                    placed += index to slot
                }
            } catch (t: Throwable) {
                part.delete()
                throw t
            }
        }
        channel.send(message(SlotSyncProtocol.MSG_RESULT) {
            writeInt(placed.size)
            placed.forEach { (index, slot) ->
                writeInt(index)
                writeInt(slot)
            }
        })
        val ok = placed.count { it.second >= 0 }
        if (ok > 0) main.post {
            runCatching {
                val text = I18n.get("slotsync.received").format(ok, peer.name)
                if (SlotSyncStore.inReceiverProcess) SlotSyncService.showReceived(ctx, text)
                com.armsx2.ui.ps2.ps2Toast(ctx, text, long = true)
            }
        }
    }

    /** A stem as slot files name it, `<serial> (<8 hex digits>)`, and nothing that walks out of the folder. */
    private fun validStem(stem: String): Boolean =
        stem.length in 12..80 && !stem.contains('/') && !stem.contains('\\') && !stem.contains("..") &&
            Regex("""^.+ \([0-9A-Fa-f]{8}\)$""").matches(stem)

    // ---------------------------------------------------------------- discovery

    /** The paired devices in [ids] that answer on the Wi-Fi within a few seconds. */
    private fun findPeers(ctx: Context, ids: Set<String>): Map<String, SlotSyncDevice> {
        val found = LinkedHashMap<String, SlotSyncDevice>()
        val all = CountDownLatch(1)
        var browser: Browser? = null
        val start = System.currentTimeMillis()
        if (!noNsd) main.post {
            browser = Browser(ctx) { devices ->
                synchronized(found) {
                    devices.filter { it.id in ids }.forEach { found.putIfAbsent(it.id, it) }
                    if (found.keys.containsAll(ids)) all.countDown()
                }
            }.also { it.start() }
        }
        // The broadcast probe runs meanwhile on this thread; its answer wins, it came from the device itself.
        probe(ctx, 2400).filterKeys { it in ids }.forEach { (id, d) -> synchronized(found) { found[id] = d } }
        if (!noNsd && !synchronized(found) { found.keys.containsAll(ids) }) {
            all.await((6000 - (System.currentTimeMillis() - start)).coerceAtLeast(0), TimeUnit.MILLISECONDS)
        }
        main.post { browser?.stop() }
        return synchronized(found) { LinkedHashMap(found) }
    }

    /** Announces this device's listener. */
    private class Advertiser(private val context: Context) {
        private val nsd = context.getSystemService(NsdManager::class.java)
        private var listener: NsdManager.RegistrationListener? = null

        fun register(port: Int, pairing: Boolean) {
            val info = NsdServiceInfo().apply {
                serviceName = "ARMSX2 ${SlotSyncPeers.selfName()}".take(60)
                serviceType = SlotSyncProtocol.SERVICE_TYPE
                this.port = port
                setAttribute("id", SlotSyncPeers.selfId(context))
                setAttribute("name", SlotSyncPeers.selfName())
                setAttribute("pair", if (pairing) "1" else "0")
            }
            val l = object : NsdManager.RegistrationListener {
                override fun onServiceRegistered(info: NsdServiceInfo) {}
                override fun onRegistrationFailed(info: NsdServiceInfo, error: Int) { Log.w(TAG, "advertise failed $error") }
                override fun onServiceUnregistered(info: NsdServiceInfo) {}
                override fun onUnregistrationFailed(info: NsdServiceInfo, error: Int) {}
            }
            listener = l
            runCatching { nsd?.registerService(info, NsdManager.PROTOCOL_DNS_SD, l) }
        }

        fun unregister() {
            listener?.let { runCatching { nsd?.unregisterService(it) } }
            listener = null
        }
    }

    /** Lists listeners on the Wi-Fi, resolved one at a time. Results arrive on the main thread. */
    private class Browser(context: Context, private val onChange: (List<SlotSyncDevice>) -> Unit) {
        private val nsd = context.getSystemService(NsdManager::class.java)
        private val wifi = context.getSystemService(WifiManager::class.java)
        private val found = LinkedHashMap<String, SlotSyncDevice>()
        private val queue = ArrayDeque<NsdServiceInfo>()
        private var resolving = false
        private var discovery: NsdManager.DiscoveryListener? = null
        private var lock: WifiManager.MulticastLock? = null

        fun start() {
            lock = runCatching {
                wifi?.createMulticastLock("armsx2-slotsync")?.apply {
                    setReferenceCounted(false)
                    acquire()
                }
            }.getOrNull()
            val l = object : NsdManager.DiscoveryListener {
                override fun onDiscoveryStarted(serviceType: String) {}
                override fun onDiscoveryStopped(serviceType: String) {}
                override fun onStartDiscoveryFailed(serviceType: String, error: Int) {}
                override fun onStopDiscoveryFailed(serviceType: String, error: Int) {}
                override fun onServiceFound(info: NsdServiceInfo) {
                    Handler(Looper.getMainLooper()).post {
                        queue.addLast(info)
                        resolveNext()
                    }
                }

                override fun onServiceLost(info: NsdServiceInfo) {
                    Handler(Looper.getMainLooper()).post {
                        if (found.remove(info.serviceName) != null) onChange(found.values.toList())
                    }
                }
            }
            discovery = l
            runCatching { nsd?.discoverServices(SlotSyncProtocol.SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, l) }
        }

        fun stop() {
            discovery?.let { runCatching { nsd?.stopServiceDiscovery(it) } }
            discovery = null
            runCatching { lock?.release() }
            lock = null
            queue.clear()
        }

        @Suppress("DEPRECATION")
        private fun resolveNext() {
            if (resolving || discovery == null) return
            val next = queue.removeFirstOrNull() ?: return
            resolving = true
            val l = object : NsdManager.ResolveListener {
                override fun onResolveFailed(info: NsdServiceInfo, error: Int) {
                    Handler(Looper.getMainLooper()).post {
                        resolving = false
                        resolveNext()
                    }
                }

                override fun onServiceResolved(info: NsdServiceInfo) {
                    val host = info.host?.hostAddress
                    val attr = { k: String -> info.attributes[k]?.toString(Charsets.UTF_8).orEmpty() }
                    Handler(Looper.getMainLooper()).post {
                        resolving = false
                        val id = attr("id")
                        if (host != null && id.isNotEmpty()) {
                            found[info.serviceName] = SlotSyncDevice(id, attr("name").ifEmpty { info.serviceName }, host, info.port, attr("pair") == "1")
                            onChange(found.values.toList())
                        }
                        resolveNext()
                    }
                }
            }
            runCatching { nsd?.resolveService(next, l) }.onFailure {
                resolving = false
                Handler(Looper.getMainLooper()).post { resolveNext() }
            }
        }
    }

    // ---------------------------------------------------------------- helpers

    private fun message(type: Int, body: DataOutputStream.() -> Unit): ByteArray {
        val bytes = ByteArrayOutputStream()
        DataOutputStream(bytes).apply {
            writeByte(type)
            body()
            flush()
        }
        return bytes.toByteArray()
    }

    private fun writeBytes(output: DataOutputStream, bytes: ByteArray) {
        output.writeInt(bytes.size)
        output.write(bytes)
    }

    private fun readBytes(input: DataInputStream, max: Int): ByteArray {
        val n = input.readInt()
        if (n <= 0 || n > max) throw IOException("bad length $n")
        return ByteArray(n).also(input::readFully)
    }

    // ---------------------------------------------------------------- batches (for the UI)

    internal fun batches(context: Context, stem: String) = SlotSyncStore.batches(context, stem)

    internal fun activateBatch(batch: SlotSyncStore.Batch): Boolean = SlotSyncStore.activate(batch)

    fun runningStem(): String? = SlotSyncStore.runningStem()
}
