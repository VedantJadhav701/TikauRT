// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt

import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.res.Configuration
import java.io.File
import java.util.concurrent.Executors
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext

/** Something the engine could not do; the message says what. */
public class TikauException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * How to run a model. The defaults suit a phone.
 *
 * @property maxThreads the engine uses the phone's fast cores, at most this many, and follows them when Android moves the app.
 * @property contextTokens how much text the model can have in view, question and answer included. The memory it takes grows with
 *   what is used (about 32 MB per 1000 tokens for Llama 3.2 1B).
 */
public class TikauOptions(public val maxThreads: Int = 4, public val contextTokens: Int = 2048)

/**
 * How the next word is chosen.
 *
 * @property temperature 0: always the most likely one, so the same question gets the same answer. Higher: more varied.
 * @property repeatPenalty above 1: words the answer already has get less likely.
 */
public class Sampling(public val temperature: Float = 0.6f, public val repeatPenalty: Float = 1f) {
    public companion object {
        /** The same question in the same chat always gets the same answer. */
        public val Exact: Sampling = Sampling(temperature = 0f)
    }
}

/**
 * A language model running on this phone.
 *
 * ```
 * val tikau = Tikau.load(context, File(context.filesDir, "model.tikau.gguf"))
 * val chat = tikau.chat()
 * chat.send("What is the capital of France?").collect { piece -> textView.append(piece) }
 * ```
 *
 * Load one per app and keep it: chats share it, one answer at a time. While the app is in the background and idle, it gives nearly
 * all of its memory back by itself.
 */
public class Tikau private constructor(private val context: Context, options: TikauOptions, model: File) : AutoCloseable {
    // The engine is used from this one thread only.
    private val executor = Executors.newSingleThreadExecutor { Thread(it, "tikau") }
    internal val dispatcher: CoroutineDispatcher = executor.asCoroutineDispatcher()
    internal val contextTokens: Int = options.contextTokens
    internal val modelName: String = model.name
    private val root = File(context.noBackupFilesDir, "tikau")
    private val chats = HashMap<String, TikauChat>()
    private var open: TikauChat? = null  // whose file the engine has open

    @Volatile
    internal var handle: Long = 0
        private set

    private val memoryCallbacks = object : ComponentCallbacks2 {
        override fun onTrimMemory(level: Int) {
            if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) runCatching { executor.execute { if (handle != 0L) NativeEngine.park(handle) } }
        }
        override fun onConfigurationChanged(newConfig: Configuration) {}
        @Deprecated("Deprecated in Java")
        override fun onLowMemory() {}
    }

    /** What is running, for a log or an about page. */
    public suspend fun info(): String = withContext(dispatcher) { NativeEngine.info(alive()) }

    /**
     * The chat with this name, with everything that was said in it before, also before the app was closed or killed. Letters,
     * digits, '-' and '_' only.
     */
    public fun chat(name: String = "default"): TikauChat = synchronized(chats) {
        require(name.isNotEmpty() && name.all { it.isLetterOrDigit() || it == '-' || it == '_' }) { "not a chat name: $name" }
        chats.getOrPut(name) { TikauChat(this, name, File(root, name)) }
    }

    /** The names of the chats on this phone. */
    public fun chatNames(): List<String> = root.list()?.sorted() ?: emptyList()

    /** Stops what is being written and frees the model. The chats stay on the phone. */
    override fun close() {
        context.unregisterComponentCallbacks(memoryCallbacks)
        if (handle != 0L) NativeEngine.stop(handle)
        runCatching {
            executor.execute {
                val h = handle
                handle = 0
                if (h != 0L) NativeEngine.free(h)
            }
            executor.shutdown()
        }
    }

    internal fun alive(): Long = handle.takeIf { it != 0L } ?: throw TikauException("the model has been closed")

    /** Engine thread. The engine holds one chat at a time; this makes it the given one. */
    internal fun use(chat: TikauChat): Long {
        val h = alive()
        if (open !== chat) {
            open = null
            chat.dir.mkdirs()
            NativeEngine.openState(h, File(chat.dir, "session.kv").path)
            open = chat
        }
        return h
    }

    internal fun lowMemoryThresholdKb(): Long {
        val m = ActivityManager.MemoryInfo()
        context.getSystemService(ActivityManager::class.java).getMemoryInfo(m)
        return m.threshold shr 10
    }

    public companion object {
        /** Opens a model file (GGUF, best one converted with tikau_pack). Takes about a second. */
        public suspend fun load(context: Context, model: File, options: TikauOptions = TikauOptions()): Tikau {
            val tikau = Tikau(context.applicationContext, options, model)
            try {
                withContext(tikau.dispatcher) {
                    tikau.handle = NativeEngine.load(model.path, options.maxThreads, null, options.contextTokens, true, true)
                }
            } catch (e: Throwable) {
                tikau.close()
                throw if (e is RuntimeException && e !is java.util.concurrent.CancellationException) TikauException(e.message ?: "cannot load the model", e) else e
            }
            tikau.context.registerComponentCallbacks(tikau.memoryCallbacks)
            return tikau
        }
    }
}
