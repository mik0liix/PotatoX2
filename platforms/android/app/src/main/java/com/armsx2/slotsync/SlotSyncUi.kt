// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

package com.armsx2.slotsync

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.armsx2.i18n.I18n
import com.armsx2.i18n.str
import com.armsx2.remoteplay.rememberLocalNetworkAccess
import com.armsx2.ui.common.ConfirmButton
import com.armsx2.ui.common.ConfirmOverlay
import com.armsx2.ui.common.PadModal
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Starts a send of [stems] (null: every game) after making sure the local network may be used, and
 * says the result as a toast too, for menus that have no room for the status line.
 */
@Composable
fun rememberSlotSend(): (Set<String>?) -> Unit {
    val context = LocalContext.current
    val access = rememberLocalNetworkAccess()
    return remember(context, access) {
        { stems ->
            access { granted ->
                if (granted) SlotSync.send(context, stems)
                else SlotSync.status.value = SlotSyncStatus.Failed(I18n.get("slotsync.send.noNetwork"))
            }
        }
    }
}

/** Runs an action after making sure Wi-Fi Direct may be used ([SlotSyncDirect.permissions]); without it, says so. */
@Composable
private fun rememberDirectAccess(): (() -> Unit) -> Unit {
    val context = LocalContext.current
    val network = rememberLocalNetworkAccess()
    val waiting = remember { arrayOfNulls<() -> Unit>(1) }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        // Refused: the action still runs and ends in the link's own "no permission" line.
        waiting[0].also { waiting[0] = null }?.invoke()
    }
    return remember(context, launcher, network) {
        { action ->
            network { _ ->
                if (!SlotSyncDirect.supported(context) || SlotSyncDirect.granted(context)) action()
                else {
                    waiting[0] = action
                    launcher.launch(SlotSyncDirect.permissions())
                }
            }
        }
    }
}

/** What the direct link is doing; nothing while there is none. */
@Composable
private fun DirectLinkLine() {
    val link = SlotSyncDirect.link.value
    val key = when (link.state) {
        SlotSyncDirect.State.OFF -> return
        SlotSyncDirect.State.OPENING -> "slotsync.direct.opening"
        SlotSyncDirect.State.WAITING -> "slotsync.direct.waiting"
        SlotSyncDirect.State.JOINING -> "slotsync.direct.joining"
        SlotSyncDirect.State.LINKED -> "slotsync.direct.linked"
        SlotSyncDirect.State.FAILED -> link.error ?: "slotsync.direct.failed"
    }
    val color = when (link.state) {
        SlotSyncDirect.State.LINKED -> Color(0xFF9BE29B)
        SlotSyncDirect.State.FAILED -> Color(0xFFFFB4A2)
        else -> Color(0xFF9AA0A6)
    }
    Text(str(key), fontSize = 13.sp, color = color)
    Spacer(Modifier.height(6.dp))
}

/** Sending and receiving slots with no router: one device receives, the other sends to it. */
@Composable
fun SlotSyncDirectOverlay(onClose: () -> Unit) {
    val context = LocalContext.current
    val access = rememberDirectAccess()
    val layer = "slotsync.direct"
    // A send under way closes its own link; an open door nobody came through closes with the screen.
    DisposableEffect(Unit) { onDispose { SlotSyncDirect.onAppHidden() } }
    PadModal(key = layer, onDismiss = onClose, initialFocusId = "$layer.receive") {
        OverlayCard(str("slotsync.direct.title")) {
            Column(Modifier.heightIn(max = 420.dp).verticalScroll(rememberScrollState())) {
                Text(str("slotsync.direct.explain"), fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(10.dp))
                DirectLinkLine()
                SlotSyncStatusLine(Modifier.fillMaxWidth())
                if (SlotSync.peers(context).isEmpty()) {
                    Text(str("slotsync.send.noPeers"), fontSize = 13.sp, color = Color(0xFFFFB4A2))
                } else {
                    val busy = SlotSyncDirect.link.value.state.let { it != SlotSyncDirect.State.OFF && it != SlotSyncDirect.State.FAILED }
                    if (busy) {
                        ListButton(str("slotsync.direct.stop"), "$layer.receive") { SlotSyncDirect.close() }
                    } else {
                        ListButton(str("slotsync.direct.receive"), "$layer.receive") {
                            access { SlotSyncDirect.host(context, forPairing = false) }
                        }
                        ListButton(str("slotsync.direct.send"), "$layer.send") {
                            access { SlotSync.send(context, null, direct = true) }
                        }
                    }
                }
                Spacer(Modifier.height(14.dp))
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                    ConfirmButton(
                        label = str("action.close"),
                        id = "$layer.close",
                        onClick = onClose,
                        container = MaterialTheme.colorScheme.primaryContainer,
                        content = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                }
            }
        }
    }
}

/** The send's progress bar and its closing line; nothing when no send ran. */
@Composable
fun SlotSyncStatusLine(modifier: Modifier = Modifier) {
    // The closing line of an earlier send is old news on a screen opened later.
    LaunchedEffect(Unit) {
        val s = SlotSync.status.value
        if (s is SlotSyncStatus.Done || s is SlotSyncStatus.Failed) SlotSync.status.value = null
    }
    val status = SlotSync.status.value ?: return
    Column(modifier) {
        when (status) {
            SlotSyncStatus.Searching -> {
                Text(str("slotsync.send.searching"), fontSize = 13.sp, color = Color(0xFF9AA0A6))
                Spacer(Modifier.height(4.dp))
                LinearProgressIndicator(Modifier.fillMaxWidth())
            }
            is SlotSyncStatus.Sending -> {
                Text(str("slotsync.send.sending").format(status.peer, status.percent), fontSize = 13.sp, color = Color(0xFF9AA0A6))
                Spacer(Modifier.height(4.dp))
                LinearProgressIndicator(progress = { status.percent / 100f }, modifier = Modifier.fillMaxWidth())
            }
            is SlotSyncStatus.Done -> Text(status.text, fontSize = 13.sp, color = Color(0xFF9BE29B))
            is SlotSyncStatus.Failed -> Text(status.text, fontSize = 13.sp, color = Color(0xFFFFB4A2))
        }
    }
}

@Composable
private fun OverlayCard(title: String, content: @Composable () -> Unit) {
    Surface(
        modifier = Modifier.padding(24.dp).widthIn(max = 460.dp),
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surface,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.5f)),
        tonalElevation = 6.dp,
    ) {
        Column(Modifier.padding(20.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(10.dp))
            content()
        }
    }
}

@Composable
private fun ListButton(label: String, id: String, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 3.dp)) {
        ConfirmButton(
            label = label,
            id = id,
            onClick = onClick,
            container = MaterialTheme.colorScheme.surfaceVariant,
            content = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/**
 * Pairing, done once with each device. Open this on both devices: each lists the other; choose it on
 * one of them, check that both show the same six digits, and confirm on both.
 */
@Composable
fun SlotSyncPairingOverlay(onClose: () -> Unit) {
    val context = LocalContext.current
    val access = rememberLocalNetworkAccess()
    var allowed by remember { mutableStateOf<Boolean?>(null) }
    LaunchedEffect(Unit) { access { allowed = it } }
    DisposableEffect(allowed) {
        if (allowed == true) SlotSync.openPairing(context)
        onDispose { if (allowed == true) SlotSync.closePairing() }
    }
    val direct = rememberDirectAccess()
    var peers by remember { mutableStateOf(SlotSync.peers(context)) }
    val notice = SlotSync.pairNotice.value
    LaunchedEffect(notice) { peers = SlotSync.peers(context) }
    var unpair by remember { mutableStateOf<SlotSync.PeerRow?>(null) }
    val layer = "slotsync.pair"

    PadModal(key = layer, onDismiss = onClose, initialFocusId = "$layer.close") {
        OverlayCard(str("slotsync.pair.title")) {
            Column(Modifier.heightIn(max = 420.dp).verticalScroll(rememberScrollState())) {
                Text(str("slotsync.pair.explain"), fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(10.dp))
                if (allowed == false) Text(str("slotsync.send.noNetwork"), fontSize = 13.sp, color = Color(0xFFFFB4A2))
                notice?.let {
                    Text(it, fontSize = 13.sp, color = Color(0xFF9BE29B))
                    Spacer(Modifier.height(6.dp))
                }
                val found = SlotSync.pairingDevices.value
                Text(str("slotsync.pair.nearby"), fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                if (found.isEmpty()) {
                    Text(str("slotsync.pair.searching"), fontSize = 13.sp, color = Color(0xFF9AA0A6))
                } else {
                    found.forEach { d ->
                        val label = if (d.pairing) d.name else "${d.name} · ${str("slotsync.pair.notOpenShort")}"
                        ListButton(label, "$layer.dev.${d.id}") { SlotSync.pairWith(context, d) }
                    }
                }
                Spacer(Modifier.height(10.dp))
                Text(str("slotsync.direct.pairHint"), fontSize = 12.sp, color = Color(0xFF9AA0A6))
                DirectLinkLine()
                ListButton(str("slotsync.direct.create"), "$layer.direct.create") {
                    direct { SlotSyncDirect.host(context, forPairing = true) }
                }
                ListButton(str("slotsync.direct.join"), "$layer.direct.join") {
                    direct { SlotSyncDirect.joinForPairing(context) }
                }
                Spacer(Modifier.height(10.dp))
                Text(str("slotsync.pair.paired"), fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                if (peers.isEmpty()) {
                    Text(str("slotsync.pair.none"), fontSize = 13.sp, color = Color(0xFF9AA0A6))
                } else {
                    peers.forEach { p ->
                        // The tick: whether Send goes to this device. The name beside it unpairs.
                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                            ConfirmButton(
                                label = if (p.enabled) "☑" else "☐",
                                id = "$layer.tick.${p.id}",
                                onClick = {
                                    SlotSync.setPeerEnabled(context, p.id, !p.enabled)
                                    peers = SlotSync.peers(context)
                                },
                                container = if (p.enabled) MaterialTheme.colorScheme.primaryContainer
                                else MaterialTheme.colorScheme.surfaceVariant,
                                content = if (p.enabled) MaterialTheme.colorScheme.onPrimaryContainer
                                else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.width(8.dp))
                            ListButton("${p.name}  ✕", "$layer.peer.${p.id}") { unpair = p }
                        }
                    }
                    Text(str("slotsync.pair.tickHint"), fontSize = 12.sp, color = Color(0xFF9AA0A6))
                    Spacer(Modifier.height(10.dp))
                    // Background receiving: off unless the player turns it on.
                    var background by remember { mutableStateOf(SlotSync.backgroundEnabled(context)) }
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        ConfirmButton(
                            label = if (background) "☑" else "☐",
                            id = "$layer.background",
                            onClick = {
                                background = !background
                                SlotSync.setBackgroundEnabled(context, background)
                            },
                            container = if (background) MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant,
                            content = if (background) MaterialTheme.colorScheme.onPrimaryContainer
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(str("slotsync.bg.label"), fontSize = 14.sp)
                    }
                    Text(str("slotsync.bg.hint"), fontSize = 12.sp, color = Color(0xFF9AA0A6))
                }
                Spacer(Modifier.height(14.dp))
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                    ConfirmButton(
                        label = str("action.close"),
                        id = "$layer.close",
                        onClick = onClose,
                        container = MaterialTheme.colorScheme.primaryContainer,
                        content = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                }
            }
        }
    }

    SlotSync.pairOffer.value?.let { offer ->
        ConfirmOverlay(
            title = str("slotsync.pair.codeTitle"),
            message = str("slotsync.pair.codeBody").format(offer.peerName, offer.code),
            confirmLabel = str("slotsync.pair.match"),
            idPrefix = "slotsync.code",
            onDismiss = { offer.reject(); SlotSync.pairOffer.value = null },
            onConfirm = { offer.accept(); SlotSync.pairOffer.value = null },
        )
    }
    unpair?.let { p ->
        ConfirmOverlay(
            title = str("slotsync.unpair.title"),
            message = str("slotsync.unpair.body").format(p.name),
            confirmLabel = str("slotsync.unpair.confirm"),
            destructive = true,
            idPrefix = "slotsync.unpair",
            onDismiss = { unpair = null },
            onConfirm = {
                SlotSync.unpair(context, p.id)
                peers = SlotSync.peers(context)
                unpair = null
            },
        )
    }
}

/**
 * A game's batches: the sets of ten its slots were switched out of. Choosing one makes it the live
 * set; the live slots become a batch themselves, so switching back and forth loses nothing.
 */
@Composable
fun SlotSyncBatchesOverlay(stem: String, title: String, onClose: () -> Unit, onChanged: () -> Unit) {
    val context = LocalContext.current
    var version by remember { mutableStateOf(0) }
    val batches by produceState(initialValue = emptyList<SlotSyncStore.Batch>(), stem, version) {
        value = withContext(Dispatchers.IO) { runCatching { SlotSync.batches(context, stem) }.getOrDefault(emptyList()) }
    }
    var choose by remember { mutableStateOf<SlotSyncStore.Batch?>(null) }
    val layer = "slotsync.batches"
    val format = remember { java.text.SimpleDateFormat("d MMM yyyy, HH:mm", java.util.Locale.getDefault()) }

    PadModal(key = layer, onDismiss = onClose, initialFocusId = "$layer.close") {
        OverlayCard("${str("slotsync.batches.title")} · $title") {
            Column(Modifier.heightIn(max = 420.dp).verticalScroll(rememberScrollState())) {
                Text(str("slotsync.batches.explain"), fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(10.dp))
                if (batches.isEmpty()) {
                    Text(str("slotsync.batches.none"), fontSize = 13.sp, color = Color(0xFF9AA0A6))
                }
                batches.forEach { b ->
                    val label = "${format.format(java.util.Date(b.time))} · ${str("slotsync.batches.slots").format(b.files.size)}"
                    ListButton(label, "$layer.${b.dir.name}") { choose = b }
                }
                Spacer(Modifier.height(14.dp))
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End, verticalAlignment = Alignment.CenterVertically) {
                    Spacer(Modifier.width(1.dp))
                    ConfirmButton(
                        label = str("action.close"),
                        id = "$layer.close",
                        onClick = onClose,
                        container = MaterialTheme.colorScheme.primaryContainer,
                        content = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                }
            }
        }
    }

    choose?.let { b ->
        ConfirmOverlay(
            title = str("slotsync.batches.useTitle"),
            message = str("slotsync.batches.useBody").format(format.format(java.util.Date(b.time))),
            confirmLabel = str("slotsync.batches.use"),
            idPrefix = "slotsync.batch.use",
            onDismiss = { choose = null },
            onConfirm = {
                choose = null
                val ok = SlotSync.activateBatch(b)
                com.armsx2.ui.ps2.ps2Toast(context, I18n.get(if (ok) "slotsync.batches.used" else "slotsync.batches.failed"))
                version++
                onChanged()
            },
        )
    }
}
