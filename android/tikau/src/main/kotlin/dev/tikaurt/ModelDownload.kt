// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt

import android.content.Context
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.CancellationException
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.ProducerScope
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * A model from the internet, kept on the phone.
 *
 * ```
 * val model = ModelDownload(context, "https://.../model-Q4_K_M.gguf", sha256 = "...")
 * if (!model.ready) model.start().collect { progressBar.progress = it.percent }
 * val tikau = Tikau.load(context, model.file)
 * ```
 *
 * A download that was interrupted, by a lost connection or because the app was closed or killed, goes on where it stopped when
 * [start] is called again. The file is used only if its checksum is right. A plain GGUF file is then converted into the layout the
 * engine reads fastest, which needs the model's size once more while it runs.
 *
 * Your app needs the permission `android.permission.INTERNET`. The request contains nothing about the user, the phone or the app.
 *
 * @param url where the file is, https.
 * @param sha256 of that file, 64 hexadecimal digits. Hugging Face shows it on the file's page.
 */
public class ModelDownload(context: Context, private val url: String, sha256: String) {
    /** How far it is. [done] and [total] are bytes; [total] is 0 while it is not known yet. */
    public class Progress internal constructor(public val step: Step, public val done: Long, public val total: Long) {
        public enum class Step { Downloading, Checking, Converting }

        /** Of this step. */
        public val percent: Int get() = if (total > 0) (100 * done / total).toInt() else 0
    }

    private val sha256 = sha256.lowercase()
    private val dir = File(context.applicationContext.noBackupFilesDir, "tikau-models")

    init {
        require(this.sha256.matches(Regex("[0-9a-f]{64}"))) { "not a SHA-256 checksum: $sha256" }
        require(url.startsWith("https://") || url.startsWith("http://")) { "not a web address: $url" }
    }

    // The checksum is in the name: another version of a model is another file.
    private val base = url.substringBefore('?').substringBefore('#').substringAfterLast('/').removeSuffix(".gguf").removeSuffix(".tikau")
        .replace(Regex("[^A-Za-z0-9._-]"), "_").take(80).ifEmpty { "model" } + "-" + this.sha256.take(12)
    private val part = File(dir, "$base.part")        // of the download
    private val whole = File(dir, "$base.gguf")       // checked, not converted
    private val converting = File(dir, "$base.new")

    /** The model, once it is [ready]. */
    public val file: File = File(dir, "$base.tikau.gguf")

    /** The model is on the phone, checked and converted. */
    public val ready: Boolean get() = file.exists()

    /** Bytes of an unfinished download that are on the phone. [start] goes on from there, [delete] removes them. */
    public val unfinished: Long get() = if (ready) 0 else maxOf(part.length(), whole.length())

    /**
     * Gets the model, or what is missing of it. The flow ends when it is [ready]. Cancelling the collection stops it; what is there
     * stays for the next time. A lost connection is tried again for about a minute, then the flow fails with a [TikauException].
     */
    public fun start(): Flow<Progress> = callbackFlow {
        val work = launch(Dispatchers.IO) {
            try {
                locks.getOrPut(file.path) { Mutex() }.withLock { if (!ready) get() }
                close()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                close(e as? TikauException ?: TikauException("the model could not be downloaded: ${e.message ?: e.javaClass.simpleName}", e))
            }
        }
        awaitClose {
            work.cancel()
            connection?.disconnect()  // a read that waits for the network ends here
        }
    }.conflate()

    /** Deletes the model from the phone, and what there is of an unfinished download. Not while it is loaded or being downloaded. */
    public fun delete() {
        for (f in listOf(part, whole, converting, file)) f.delete()
    }

    @Volatile
    private var connection: HttpURLConnection? = null

    private suspend fun ProducerScope<Progress>.get() {
        if (!dir.isDirectory && !dir.mkdirs()) throw IOException("cannot create $dir")
        converting.delete()
        if (!whole.exists()) {
            download()
            check()
            move(part, whole)
        }
        val packed = try {
            needRoom(whole.length())
            NativeEngine.pack(whole.path, converting.path) { done, total ->
                trySend(Progress(Progress.Step.Converting, done, total))
                !isClosedForSend
            }
        } catch (e: RuntimeException) {
            converting.delete()
            coroutineContext.ensureActive()
            throw TikauException("the model could not be converted: ${e.message}", e)
        }
        move(if (packed) converting else whole, file)
        whole.delete()
    }

    private suspend fun ProducerScope<Progress>.download() {
        var tries = 0
        while (true) {
            val before = part.length()
            try {
                fetch()
                return
            } catch (e: IOException) {
                coroutineContext.ensureActive()
                if (e is Refused) throw e
                // Only tries in a row that brought nothing count.
                tries = if (part.length() > before) 1 else tries + 1
                if (tries > 6) throw e
                delay(1000L shl (tries - 1))
            }
        }
    }

    private class Refused(message: String) : IOException(message)

    /** Everything after what is there already. */
    private suspend fun ProducerScope<Progress>.fetch() {
        var have = part.length()
        val c = URL(url).openConnection() as HttpURLConnection
        connection = c
        try {
            c.connectTimeout = 15_000
            c.readTimeout = 30_000
            c.setRequestProperty("User-Agent", "tikau")  // the default one names the phone's model
            c.setRequestProperty("Accept-Encoding", "identity")
            if (have > 0) c.setRequestProperty("Range", "bytes=$have-")
            val code = c.responseCode
            val range = c.getHeaderField("Content-Range").orEmpty()
            val total: Long
            when {
                code == 206 && range.startsWith("bytes $have-") -> total = range.substringAfterLast('/').toLongOrNull() ?: (have + c.contentLengthLong)
                code == 200 -> {  // the server sends all of it
                    have = 0
                    total = c.contentLengthLong.coerceAtLeast(0)
                }
                code == 416 && range.substringAfterLast('/').toLongOrNull() == have -> return  // all there
                code == 206 || code == 416 -> {
                    part.delete()
                    throw IOException("the server's answer does not fit what is there")
                }
                code == 408 || code == 429 || code >= 500 -> throw IOException("the server answered $code")
                else -> throw Refused("the server answered $code")
            }
            RandomAccessFile(part, "rw").use { out ->
                out.setLength(have)
                needRoom(total - have)
                out.seek(have)
                val buf = ByteArray(1 shl 16)
                var told = 0L
                val input = c.inputStream
                while (true) {
                    if (System.nanoTime() - told > 100_000_000) {
                        coroutineContext.ensureActive()
                        trySend(Progress(Progress.Step.Downloading, have, total))
                        told = System.nanoTime()
                    }
                    val n = input.read(buf)
                    if (n < 0) break
                    out.write(buf, 0, n)
                    have += n
                }
                if (have < total) throw IOException("the connection ended early")
                out.fd.sync()
                trySend(Progress(Progress.Step.Downloading, have, have))
            }
        } finally {
            connection = null
            c.disconnect()
        }
    }

    private fun ProducerScope<Progress>.check() {
        val digest = MessageDigest.getInstance("SHA-256")
        val total = part.length()
        var done = 0L
        part.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                digest.update(buf, 0, n)
                done += n
                coroutineContext.ensureActive()
                trySend(Progress(Progress.Step.Checking, done, total))
            }
        }
        if (digest.digest().joinToString("") { "%02x".format(it) } != sha256) {
            part.delete()
            throw TikauException("the downloaded file has another checksum than expected; it was deleted")
        }
    }

    private fun needRoom(bytes: Long) {
        val free = dir.usableSpace
        if (bytes + (64L shl 20) > free) throw TikauException("not enough free storage: ${(bytes shr 20) + 64} MB needed, ${free shr 20} MB free")
    }

    private fun move(from: File, to: File) {
        Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }

    private companion object {
        val locks = ConcurrentHashMap<String, Mutex>()  // two downloads of the same file wait for each other
    }
}
