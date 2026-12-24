package dev.mie

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.random.Random
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject

/** A question with its answer. [answer] is what there is of it; [state] says whether that is all. */
public class Turn internal constructor(
    public val question: String,
    public val answer: String,
    public val state: State,
    /** What the model was given of the [Document] the question was about. */
    public val passages: List<String> = emptyList(),
) {
    public enum class State {
        /** The model has ended its answer. */
        Complete,
        /** Ended early: stopped by the app, or the length limit was reached. */
        Stopped,
        /** Being written now, or cut off because the app was closed or killed: [MieChat.resume] goes on with it. */
        Unfinished,
    }

    internal fun with(answer: String, state: State) = Turn(question, answer, state, passages)

    /**
     * The question as the model reads it. Measured (bench/results/2026-12-24_json_download_documents.md): asked to say when the
     * text has no answer, small models say so of things that are in it.
     */
    internal val asked: String
        get() = if (passages.isEmpty()) question
        else "${passages.joinToString("\n\n")}\n\nUse only the text above to answer in one or two sentences: $question"
}

/**
 * A conversation. It is kept on the phone while it is written, so that nothing is lost when Android kills the app: after a restart,
 * [turns] shows it again, and an answer that was cut off goes on with [resume], with the same words it would have had.
 *
 * The model sees the earlier turns. When they no longer fit its context, it loses the oldest ones; [turns] keeps them.
 */
public class MieChat internal constructor(private val mie: Mie, public val name: String, internal val dir: File) {
    private class Run(val maxTokens: Int, val temperature: Float, val repeatPenalty: Float, val seed: Long, val schema: String?)

    private val file = File(dir, "chat.json")
    private var run: Run? = null  // of the unfinished turn; engine thread, except while loading
    private val _turns = MutableStateFlow(read())

    /** The whole conversation, oldest first; changes when a question is asked and when its answer ends. */
    public val turns: StateFlow<List<Turn>> = _turns.asStateFlow()

    /** The last answer was cut off and can be continued with [resume]. Also true while an answer is being written. */
    public val unfinished: Boolean get() = turns.value.lastOrNull()?.state == Turn.State.Unfinished

    /**
     * Asks a question. The flow gives the answer piece by piece, as it is written, and ends with it. Cancelling the collection
     * stops the model; the answer so far stays in the chat. An unfinished answer before it is kept as far as it was written.
     *
     * @param maxTokens the longest answer; 100 tokens are about 75 words.
     * @param jsonSchema if given, the answer is JSON that fits this schema (docs/LIBRARY.md lists what it may contain). Only the
     *   form is certain, not that the content is right; say in the question what you want in it. An answer that reaches
     *   [maxTokens] is cut off, and then not complete JSON: its [Turn.state] is [Turn.State.Stopped].
     * @param document if given, the model answers with the passages of it that fit the question; [Turn.passages] tells which.
     * @throws IllegalArgumentException if the schema cannot be used.
     */
    public fun send(
        question: String,
        maxTokens: Int = 512,
        sampling: Sampling = Sampling(),
        jsonSchema: String? = null,
        document: Document? = null,
    ): Flow<String> {
        require(question.isNotBlank()) { "empty question" }
        require(maxTokens > 0) { "maxTokens must be positive" }
        if (jsonSchema != null) NativeEngine.schemaError(jsonSchema).let { require(it.isEmpty()) { it } }
        return answer(resume = false) {
            if (unfinished) finish(unfinishedText(it), Turn.State.Stopped)
            run = Run(maxTokens, sampling.temperature, sampling.repeatPenalty, Random.nextLong(), jsonSchema)
            val passages = document?.find(question, _turns.value.lastOrNull()?.takeIf { it.passages.isNotEmpty() }?.question).orEmpty()
            _turns.value += Turn(question, "", Turn.State.Unfinished, passages)
            save()
        }
    }

    /** Goes on with an answer that was cut off. The flow starts with what had been written already. Without one it is empty. */
    public fun resume(): Flow<String> = answer(resume = true) {}

    /** What there is of an answer that was cut off, to show it before [resume]. */
    public suspend fun unfinishedAnswer(): String = withContext(mie.dispatcher) { if (unfinished) unfinishedText(mie.use(this@MieChat)) else "" }

    /** Deletes the conversation from the phone. */
    public suspend fun clear(): Unit = withContext(mie.dispatcher) {
        NativeEngine.forget(mie.use(this@MieChat))
        run = null
        _turns.value = emptyList()
        save()
    }

    private fun answer(resume: Boolean, prepare: (Long) -> Unit): Flow<String> = callbackFlow {
        mie.alive()
        val stopped = AtomicBoolean()
        val started = AtomicBoolean()  // before that, the engine may be busy with another answer
        launch(mie.dispatcher) {
            started.set(true)
            if (stopped.get()) return@launch
            try {
                val h = mie.use(this@MieChat)
                prepare(h)
                val r = run
                if (unfinished && r != null) {
                    val text = StringBuilder()
                    val stats = NativeEngine.generate(h, conversation(), true, r.maxTokens, resume, false, r.temperature, r.repeatPenalty, r.seed, r.schema, mie.lowMemoryThresholdKb()) {
                        val s = String(it, Charsets.UTF_8)
                        text.append(s)
                        trySend(s)
                        !stopped.get()
                    }
                    finish(text.toString(), if (stopped.get() || stats[2] >= r.maxTokens) Turn.State.Stopped else Turn.State.Complete)
                }
                close()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // Trying again would fail again: the question stays without an answer, and the chat goes on without it.
                if (unfinished && mie.handle != 0L) runCatching { finish("", Turn.State.Stopped) }
                close(e as? MieException ?: MieException(e.message ?: "the answer failed", e))
            }
        }
        awaitClose {
            stopped.set(true)
            val h = mie.handle
            if (started.get() && h != 0L) NativeEngine.stop(h)
        }
    }.buffer(Channel.UNLIMITED)

    // ---- Engine thread from here on.

    /** The answered turns and the last question: q, a, q, a, ..., q. More than the model can have in view is left out. */
    private fun conversation(): Array<String> {
        val all = _turns.value.takeLast(200)
        return (all.dropLast(1).filter { it.answer.isNotEmpty() }.flatMap { listOf(it.asked, it.answer) } + all.last().asked).toTypedArray()
    }

    private fun unfinishedText(h: Long): String = run?.let { String(NativeEngine.unfinishedText(h, conversation(), it.maxTokens), Charsets.UTF_8) } ?: ""

    private fun finish(answer: String, state: Turn.State) {
        run = null
        _turns.value = _turns.value.dropLast(1) + _turns.value.last().with(answer, state)
        save()
    }

    private fun save() {
        val a = JSONArray()
        for (t in _turns.value) {
            val o = JSONObject().put("q", t.question).put("a", t.answer).put("state", t.state.name)
            if (t.passages.isNotEmpty()) o.put("passages", JSONArray(t.passages))
            a.put(o)
        }
        val o = JSONObject().put("turns", a)
        run?.let { o.put("run", JSONObject().put("max", it.maxTokens).put("temp", it.temperature.toDouble()).put("penalty", it.repeatPenalty.toDouble()).put("seed", it.seed.toString()).put("schema", it.schema)) }
        try {
            dir.mkdirs()
            val tmp = File(dir, "chat.json.new")
            tmp.writeText(o.toString())
            Files.move(tmp.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } catch (e: IOException) {
            throw MieException("cannot save the chat: ${e.message}", e)
        }
    }

    private fun read(): List<Turn> {
        if (!file.exists()) return emptyList()
        return try {
            val o = JSONObject(file.readText())
            o.optJSONObject("run")?.let {
                run = Run(it.getInt("max"), it.getDouble("temp").toFloat(), it.getDouble("penalty").toFloat(), it.getString("seed").toLong(), if (it.has("schema")) it.getString("schema") else null)
            }
            val a = o.getJSONArray("turns")
            List(a.length()) { i ->
                val t = a.getJSONObject(i)
                val p = t.optJSONArray("passages")
                Turn(t.getString("q"), t.getString("a"), Turn.State.valueOf(t.getString("state")), List(p?.length() ?: 0) { p!!.getString(it) })
            }
        } catch (e: JSONException) {
            unreadable()
        } catch (e: IllegalArgumentException) {
            unreadable()
        } catch (e: IOException) {
            unreadable()
        }
    }

    /** Never seen, since the file is replaced in one step; but if it happens, keep the file instead of writing over it. */
    private fun unreadable(): List<Turn> {
        run = null
        file.renameTo(File(dir, "chat.json.unreadable"))
        return emptyList()
    }
}
