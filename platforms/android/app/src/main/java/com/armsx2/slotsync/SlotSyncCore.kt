// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

package com.armsx2.slotsync

import android.content.Context
import android.os.Build
import android.util.Base64
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.IOException
import java.security.KeyFactory
import java.security.KeyPair
import java.security.KeyPairGenerator
import java.security.MessageDigest
import java.security.PublicKey
import java.security.SecureRandom
import java.security.spec.ECGenParameterSpec
import java.security.spec.X509EncodedKeySpec
import java.util.UUID
import javax.crypto.Cipher
import javax.crypto.KeyAgreement
import javax.crypto.Mac
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec
import org.json.JSONArray
import org.json.JSONObject

/** Wire constants. Every connection starts with MAGIC, VERSION and one of the TYPE_ bytes. */
internal object SlotSyncProtocol {
    const val SERVICE_TYPE = "_armsx2ss._tcp"

    // Discovery without DNS-SD, which a phone sharing its connection (hotspot) often does not do on
    // the hotspot's own network: a UDP "who is there" sent to every network's broadcast address,
    // answered by each listener with its id and TCP port.
    const val DISCOVERY_PORT = 47621
    const val PREFERRED_TCP_PORT = 47622
    val DISCOVERY_MAGIC = byteArrayOf('A'.code.toByte(), 'X'.code.toByte(), 'S'.code.toByte(), 'D'.code.toByte())
    const val DISCOVERY_QUERY = 1
    const val DISCOVERY_REPLY = 2
    val MAGIC = byteArrayOf('A'.code.toByte(), 'X'.code.toByte(), 'S'.code.toByte(), 'S'.code.toByte())
    const val VERSION = 1
    const val TYPE_PAIR = 1
    const val TYPE_SYNC = 2

    // Messages inside a sync session, the first byte of each decrypted frame.
    const val MSG_MANIFEST = 1
    const val MSG_WANT = 2
    const val MSG_FILE = 3
    const val MSG_CHUNK = 4
    const val MSG_FILE_END = 5
    const val MSG_RESULT = 6

    const val CHUNK = 256 * 1024
    const val MAX_FRAME = CHUNK + 1024
}

/**
 * A paired device: its id, a name to show, the secret both sides derived when pairing, whether Send
 * goes to it (the user's tick), and where it answered last (tried when the network does not find it).
 */
internal data class SlotSyncPeer(
    val id: String,
    val name: String,
    val secret: ByteArray,
    val enabled: Boolean = true,
    val lastHost: String? = null,
    val lastPort: Int = 0,
)

/** This device's id and name, and the paired devices. Kept in the app's private storage. */
internal object SlotSyncPeers {
    private const val PREFS = "slotsync"

    // Read by two processes (the app and the background receiver): MULTI_PROCESS makes each lookup
    // reload the file when the other process changed it.
    @Suppress("DEPRECATION")
    private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE or Context.MODE_MULTI_PROCESS)

    fun selfId(context: Context): String {
        val p = prefs(context)
        p.getString("id", null)?.let { return it }
        val id = UUID.randomUUID().toString()
        p.edit().putString("id", id).apply()
        return id
    }

    fun selfName(): String = listOfNotNull(Build.MANUFACTURER, Build.MODEL)
        .joinToString(" ").trim().ifEmpty { "Android" }.take(60)

    fun all(context: Context): List<SlotSyncPeer> {
        val text = prefs(context).getString("peers", null) ?: return emptyList()
        return runCatching {
            val arr = JSONArray(text)
            (0 until arr.length()).map { i ->
                val o = arr.getJSONObject(i)
                SlotSyncPeer(
                    o.getString("id"),
                    o.getString("name"),
                    Base64.decode(o.getString("secret"), Base64.NO_WRAP),
                    o.optBoolean("enabled", true),
                    o.optString("host").ifEmpty { null },
                    o.optInt("port", 0),
                )
            }
        }.getOrDefault(emptyList())
    }

    /**
     * What the receiver process needs from the emulator's process, written by the latter whenever it
     * turns background receiving on: the save folders, the core's save-state version and the UI
     * language. The receiver runs without the core (its library is never loaded there).
     */
    fun saveReceiverSnapshot(context: Context, roots: List<String>, dataRoot: String, version: Int, language: String) {
        prefs(context).edit()
            .putString("rx.roots", roots.joinToString("\n"))
            .putString("rx.dataRoot", dataRoot)
            .putInt("rx.version", version)
            .putString("rx.lang", language)
            .commit()
    }

    fun snapshotRoots(context: Context): List<String> =
        prefs(context).getString("rx.roots", null)?.split('\n')?.filter { it.isNotBlank() }.orEmpty()

    fun snapshotDataRoot(context: Context): String? = prefs(context).getString("rx.dataRoot", null)

    fun snapshotVersion(context: Context): Int = prefs(context).getInt("rx.version", -1)

    fun snapshotLanguage(context: Context): String? = prefs(context).getString("rx.lang", null)

    /** Whether this device keeps receiving slots while ARMSX2 is in the background (off unless asked for). */
    fun background(context: Context): Boolean = prefs(context).getBoolean("background", false)

    fun setBackground(context: Context, on: Boolean) {
        prefs(context).edit().putBoolean("background", on).commit()
    }

    fun find(context: Context, id: String): SlotSyncPeer? = all(context).firstOrNull { it.id == id }

    /** Keep [peer] (a new pairing replaces the old one of the same device, keeping its tick). */
    @Synchronized
    fun save(context: Context, peer: SlotSyncPeer) {
        val old = find(context, peer.id)
        val list = all(context).filter { it.id != peer.id } + peer.copy(enabled = old?.enabled ?: peer.enabled)
        write(context, list)
    }

    @Synchronized
    fun setEnabled(context: Context, id: String, enabled: Boolean) =
        write(context, all(context).map { if (it.id == id) it.copy(enabled = enabled) else it })

    @Synchronized
    fun setLastAddress(context: Context, id: String, host: String, port: Int) =
        write(context, all(context).map { if (it.id == id) it.copy(lastHost = host, lastPort = port) else it })

    @Synchronized
    fun remove(context: Context, id: String) = write(context, all(context).filter { it.id != id })

    private fun write(context: Context, list: List<SlotSyncPeer>) {
        val arr = JSONArray()
        list.forEach { p ->
            arr.put(
                JSONObject().put("id", p.id).put("name", p.name)
                    .put("secret", Base64.encodeToString(p.secret, Base64.NO_WRAP))
                    .put("enabled", p.enabled).put("host", p.lastHost ?: "").put("port", p.lastPort),
            )
        }
        prefs(context).edit().putString("peers", arr.toString()).commit()
    }
}

/** Pairing key agreement and the session keys derived from a pair's secret. */
internal object SlotSyncCrypto {
    private val random = SecureRandom()

    fun newKeyPair(): KeyPair = KeyPairGenerator.getInstance("EC").apply {
        initialize(ECGenParameterSpec("secp256r1"), random)
    }.generateKeyPair()

    fun publicKey(encoded: ByteArray): PublicKey =
        KeyFactory.getInstance("EC").generatePublic(X509EncodedKeySpec(encoded))

    /** The pair's secret: the ECDH result bound to both device ids (in a fixed order). */
    fun pairSecret(own: KeyPair, other: PublicKey, idA: String, idB: String): ByteArray {
        val agreement = KeyAgreement.getInstance("ECDH").apply {
            init(own.private)
            doPhase(other, true)
        }
        val (first, second) = if (idA < idB) idA to idB else idB to idA
        return MessageDigest.getInstance("SHA-256").run {
            update(agreement.generateSecret())
            update("armsx2-slotsync-pair|$first|$second".toByteArray())
            digest()
        }
    }

    /** Six digits both screens show while pairing; equal only when no one sits in between. */
    fun pairCode(secret: ByteArray): String {
        val d = MessageDigest.getInstance("SHA-256").run {
            update(secret)
            update("code".toByteArray())
            digest()
        }
        val n = ((d[0].toLong() and 0xff) shl 24) or ((d[1].toLong() and 0xff) shl 16) or
            ((d[2].toLong() and 0xff) shl 8) or (d[3].toLong() and 0xff)
        return "%06d".format(n % 1_000_000)
    }

    fun nonce(): ByteArray = ByteArray(32).also(random::nextBytes)

    fun sessionKey(secret: ByteArray, clientNonce: ByteArray, serverNonce: ByteArray): ByteArray =
        Mac.getInstance("HmacSHA256").run {
            init(SecretKeySpec(secret, "HmacSHA256"))
            update("armsx2-slotsync-session".toByteArray())
            update(clientNonce)
            update(serverNonce)
            doFinal()
        }
}

/**
 * Length-prefixed AES-GCM frames over a socket. Each direction counts its frames into the nonce, so
 * a frame cannot be replayed, dropped or reordered without the next one failing to open; a wrong key
 * (an unpaired device) fails on the first frame.
 */
internal class SecureChannel(
    private val input: DataInputStream,
    private val output: DataOutputStream,
    key: ByteArray,
    isClient: Boolean,
) {
    private val key = SecretKeySpec(key, "AES")
    private val sendDir: Byte = if (isClient) 0 else 1
    private val recvDir: Byte = if (isClient) 1 else 0
    private var sendCount = 0L
    private var recvCount = 0L

    private fun iv(dir: Byte, count: Long) = ByteArray(12).also {
        it[0] = dir
        for (i in 0 until 8) it[4 + i] = (count ushr (8 * (7 - i))).toByte()
    }

    fun send(payload: ByteArray, length: Int = payload.size) {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(128, iv(sendDir, sendCount++)))
        val sealed = cipher.doFinal(payload, 0, length)
        output.writeInt(sealed.size)
        output.write(sealed)
        output.flush()
    }

    fun receive(): ByteArray {
        val size = input.readInt()
        if (size <= 16 || size > SlotSyncProtocol.MAX_FRAME + 16) throw IOException("bad frame size $size")
        val sealed = ByteArray(size)
        input.readFully(sealed)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, iv(recvDir, recvCount++)))
        return cipher.doFinal(sealed)
    }
}
