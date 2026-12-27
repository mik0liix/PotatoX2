package com.armsx2.ui.emulation

import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.net.Uri
import android.view.KeyEvent
import android.view.Surface
import android.view.TextureView
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import com.armsx2.EmuState
import com.armsx2.R
import com.armsx2.runtime.MainActivityRuntime
import com.armsx2.ui.WindowImpl
import kotlinx.coroutines.delay

/**
 * What is seen while Potato mode sets itself up. The mode measures the device then, so a still stands over the replayed
 * moments, and only another still takes its place as a trial begins. Once the settings are chosen the game is paused and
 * the warrior's fight plays as a film; any button or a tap ends it, and the game goes on.
 *
 * Everything here is the main thread's.
 */
object PotatoShow {
    private const val READY = -1
    private const val STOPPED = 0

    /** Presses in the first moment are those the player was making already. */
    private const val DEAF_MS = 700L

    /** The film is 13 s. One that will not play, or hangs, must not keep the game paused. */
    private const val LONGEST_MS = 17_000L

    /** The game's own volume, 0..1. Settings puts it here from whatever thread applies them. */
    @Volatile
    var volume = 1f

    private var trial by mutableIntStateOf(0)
    private var film by mutableStateOf(false)
    private var filmSince = 0L

    val up: Boolean get() = film || trial > 0

    @JvmStatic
    fun onSetup(what: Int) {
        when (what) {
            READY -> {
                val seen = trial > 0
                trial = 0
                if (!seen || film || WindowImpl.frontendCovers || MainActivityRuntime.eState.value != EmuState.RUNNING) return
                filmSince = android.os.SystemClock.uptimeMillis()
                film = true
                MainActivityRuntime.userHeldPause.value = true
                MainActivityRuntime.pauseForOverlay()
            }
            STOPPED -> {
                trial = 0
                end()
            }
            else -> trial = what
        }
    }

    private fun end() {
        if (!film) return
        film = false
        MainActivityRuntime.resume()
    }

    /** The app goes to the background: no film, and the game stays paused. True if one was playing. */
    fun leave(): Boolean = film.also { film = false }

    fun onKey(event: KeyEvent): Boolean {
        if (!film) return false
        when (event.keyCode) {
            KeyEvent.KEYCODE_VOLUME_UP, KeyEvent.KEYCODE_VOLUME_DOWN, KeyEvent.KEYCODE_VOLUME_MUTE -> return false
        }
        if (event.action == KeyEvent.ACTION_DOWN && event.repeatCount == 0) skip()
        return true
    }

    private fun skip() {
        if (android.os.SystemClock.uptimeMillis() - filmSince >= DEAF_MS) end()
    }

    @Composable
    fun Overlay() {
        val stopped = MainActivityRuntime.eState.value == EmuState.STOPPED
        LaunchedEffect(stopped) {
            if (stopped) {
                trial = 0
                film = false
            }
        }
        if (!up || stopped || WindowImpl.frontendCovers) return
        val resources = LocalContext.current.resources
        val stills = remember {
            intArrayOf(
                R.drawable.potato_still_0, R.drawable.potato_still_1, R.drawable.potato_still_2,
                R.drawable.potato_still_3, R.drawable.potato_still_4, R.drawable.potato_still_5,
            ).map { BitmapFactory.decodeResource(resources, it).asImageBitmap() }
        }
        Box(
            Modifier
                .fillMaxSize()
                .background(Color.Black)
                .pointerInput(Unit) { detectTapGestures { if (film) skip() } },
        ) {
            // Under the film too, for the moment before its first picture.
            Image(
                stills[if (film) stills.lastIndex else (trial - 1).coerceAtLeast(0) % stills.size], null,
                Modifier.fillMaxSize(), contentScale = ContentScale.Fit,
            )
            if (film) Film()
        }
    }

    @Composable
    private fun Film() {
        var player by remember { mutableStateOf<MediaPlayer?>(null) }
        LaunchedEffect(Unit) {
            delay(LONGEST_MS)
            end()
        }
        DisposableEffect(Unit) {
            onDispose {
                runCatching { player?.release() }
                player = null
            }
        }
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { context ->
                TextureView(context).apply {
                    isOpaque = false
                    surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                        override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
                            runCatching {
                                player = MediaPlayer().apply {
                                    setAudioAttributes(
                                        AudioAttributes.Builder()
                                            .setUsage(AudioAttributes.USAGE_GAME)
                                            .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE)
                                            .build(),
                                    )
                                    setDataSource(context, Uri.parse("android.resource://${context.packageName}/${R.raw.potato_fight}"))
                                    setSurface(Surface(texture))
                                    setVolume(volume, volume)
                                    setOnPreparedListener {
                                        fit(it, width, height)
                                        it.start()
                                    }
                                    setOnCompletionListener { end() }
                                    setOnErrorListener { _, _, _ ->
                                        end()
                                        true
                                    }
                                    prepareAsync()
                                }
                            }.onFailure { end() }
                        }

                        override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
                            player?.let { fit(it, width, height) }
                        }

                        override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean = true

                        override fun onSurfaceTextureUpdated(texture: SurfaceTexture) {}
                    }
                }
            },
        )
    }

    /** The whole picture inside the view, as the stills are shown. */
    private fun TextureView.fit(film: MediaPlayer, width: Int, height: Int) {
        if (film.videoWidth <= 0 || film.videoHeight <= 0 || width <= 0 || height <= 0) return
        val scale = minOf(width.toFloat() / film.videoWidth, height.toFloat() / film.videoHeight)
        setTransform(
            Matrix().apply {
                setScale(film.videoWidth * scale / width, film.videoHeight * scale / height, width / 2f, height / 2f)
            },
        )
    }
}
