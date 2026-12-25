// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.content.Context
import android.os.Process
import android.widget.Toast
import androidx.work.WorkInfo
import dev.tikaurt.Tikau
import dev.tikaurt.TikauChat
import dev.tikaurt.TikauException
import dev.tikaurt.Turn
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * The model, its chat and the answer being written. Belongs to the process and not to the screen: an answer goes on when the screen is
 * closed, and when the process is killed too, it goes on at the next start. Main thread only.
 */
class Assistant private constructor(private val app: Context) {
    sealed interface Phase {
        /** No model on the phone yet, or none chosen. */
        data object Choose : Phase
        data class Getting(val step: String, val percent: Int, val waitsForWifi: Boolean) : Phase
        data object Loading : Phase
        data object Ready : Phase
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val prefs = app.getSharedPreferences("chat", Context.MODE_PRIVATE)
    private val _phase = MutableStateFlow<Phase>(Phase.Choose)
    private val _turns = MutableStateFlow(emptyList<Turn>())
    private val _live = MutableStateFlow<String?>(null)
    private val _problem = MutableStateFlow<String?>(null)
    private var tikau: Tikau? = null
    private var chat: TikauChat? = null
    private var opening: Job? = null
    private var writing: Job? = null

    val phase: StateFlow<Phase> = _phase
    val turns: StateFlow<List<Turn>> = _turns
    /** The answer being written, as far as it is; null if none is. */
    val live: StateFlow<String?> = _live
    val problem: StateFlow<String?> = _problem

    /** Counts models that were deleted, for whoever shows which there are. */
    private val _deleted = MutableStateFlow(0)
    val deleted: StateFlow<Int> = _deleted

    var model: Model? = Model.of(prefs.getString("model", null))
        private set

    /** The last answer has just gone on after the app was closed, and the screen has not shown it yet. */
    private var fresh = false
    fun takeFresh(): Boolean = fresh.also { fresh = false }

    /** The user has seen an answer go on after the app was closed. */
    val hasSeenKnot: Boolean get() = prefs.getBoolean("seen", false)

    init {
        model?.let { open(it) }
    }

    // ---- The model

    /** Loads the model; while it is not on the phone, follows its download. */
    fun open(m: Model) {
        opening?.cancel()
        opening = scope.launch {
            close()
            _problem.value = null
            model = m
            prefs.edit().putString("model", m.key).apply()
            try {
                val file = m.file(app)
                if (!file.ready && !follow(m)) {
                    _phase.value = Phase.Choose
                    return@launch
                }
                _phase.value = Phase.Loading
                DownloadWorker.forgetReady(app, m)
                val t = Tikau.load(app, file.file).also { tikau = it }
                val c = t.chat(m.key).also { chat = it }
                _turns.value = c.turns.value
                if (c.unfinished) goOn(c)
                _phase.value = Phase.Ready
            } catch (e: TikauException) {
                _problem.value = e.message
                _phase.value = Phase.Choose
            }
        }
    }

    fun get(m: Model, mobileData: Boolean) {
        model = m
        _phase.value = Phase.Getting("Starting the download", 0, false)
        scope.launch {
            DownloadWorker.start(app, m, mobileData)
            open(m)
        }
    }

    fun stopGetting() {
        val m = model ?: return
        scope.launch {
            DownloadWorker.stop(app, m)
            opening?.cancelAndJoin()
            _phase.value = Phase.Choose
        }
    }

    /** Until the download has ended; whether the model is there then. */
    private suspend fun follow(m: Model): Boolean {
        val end = DownloadWorker.state(app, m).first { w ->
            if (w != null && !w.state.isFinished) {
                val step = w.progress.getString("step")
                val waits = w.state == WorkInfo.State.ENQUEUED
                _phase.value = Phase.Getting(if (waits) "Waiting for the network" else step ?: "Starting the download", w.progress.getInt("percent", 0), waits)
            }
            w == null || w.state.isFinished
        }
        end?.outputData?.getString("problem")?.let { _problem.value = it }
        return end?.state == WorkInfo.State.SUCCEEDED
    }

    fun has(m: Model) = m.file(app).ready

    /** Deletes the model from the phone. Its chat stays and is there again with the model. */
    fun delete(m: Model) {
        scope.launch {
            if (m == model) {
                opening?.cancelAndJoin()
                close()
                model = null
                prefs.edit().remove("model").apply()
                _phase.value = Phase.Choose
            }
            DownloadWorker.forgetReady(app, m)
            DownloadWorker.stop(app, m)  // it may have been started since the user was asked
            withContext(Dispatchers.IO) { m.file(app).delete() }
            _deleted.value++
        }
    }

    private suspend fun close() {
        writing?.cancelAndJoin()
        chat = null
        tikau?.close()
        tikau = null
        _turns.value = emptyList()
    }

    // ---- The chat

    fun ask(question: String) {
        val c = chat ?: return
        if (_live.value == null) write(c, c.send(question, maxTokens = 800), "")
    }

    fun stop() {
        writing?.cancel()
    }

    fun clear() {
        val c = chat ?: return
        scope.launch {
            writing?.cancelAndJoin()
            c.clear()
            val old = prefs.all.keys.filter { it.startsWith("knot-${c.name}-") }
            prefs.edit().apply { old.forEach(::remove) }.apply()
            _turns.value = c.turns.value
        }
    }

    /** Where in the answer of turn [i] it went on after the app had been closed, or -1. */
    fun knot(i: Int): Int = prefs.getInt("knot-${chat?.name}-$i", -1)

    /** The app was closed or killed in the middle of the last answer. */
    private suspend fun goOn(c: TikauChat) {
        val already = c.unfinishedAnswer()
        fresh = already.isNotEmpty()
        if (already.isNotEmpty()) prefs.edit().putInt("knot-${c.name}-${c.turns.value.lastIndex}", already.length).putBoolean("seen", true).apply()
        write(c, c.resume(), already)
    }

    private fun write(c: TikauChat, answer: Flow<String>, already: String) {
        _problem.value = null
        _live.value = already
        writing = scope.launch {
            val text = StringBuilder()
            val follow = launch { c.turns.collect { _turns.value = it } }  // the question is there as soon as it was taken
            try {
                AnswerService.around(app, answer).collect {
                    text.append(it)
                    if (text.length >= already.length) _live.value = text.toString()
                }
            } catch (e: TikauException) {
                _problem.value = e.message
            } finally {
                withContext(NonCancellable) {
                    follow.cancel()
                    // A stopped answer is put into the chat a moment later, by the engine's thread.
                    withTimeoutOrNull(3000) { c.turns.first { t -> t.lastOrNull()?.state != Turn.State.Unfinished } }
                    if (chat === c) _turns.value = c.turns.value
                    _live.value = null
                }
            }
        }
    }

    /** What Android does to apps in the background, at the worst moment: no warning, no chance to save anything. */
    fun killThisApp() {
        Toast.makeText(app, "Closed. Now open TikauRT again.", Toast.LENGTH_LONG).show()
        scope.launch {
            delay(250)
            Process.killProcess(Process.myPid())
        }
    }

    companion object {
        private var one: Assistant? = null
        fun of(context: Context) = one ?: Assistant(context.applicationContext).also { one = it }
    }
}
