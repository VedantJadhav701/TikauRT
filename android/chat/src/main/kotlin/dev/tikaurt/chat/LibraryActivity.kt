// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.app.Activity
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.work.WorkInfo
import dev.tikaurt.look.R
import dev.tikaurt.look.Ui
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch

/** All models to choose from. A download goes on while the user chats with another one. */
class LibraryActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val kit by lazy { Kit(this) }
    private val u get() = kit.u
    private lateinit var assistant: Assistant
    private lateinit var room: TextView
    private val running = HashSet<Model>()   // downloads that run now, as this screen has seen it

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        assistant = Assistant.of(this)
        val root = kit.root()
        val page = u.box(LinearLayout.VERTICAL)
        val top = u.box(LinearLayout.HORIZONTAL)
        top.setPadding(u.dp(4f), u.dp(6f), u.dp(12f), u.dp(6f))
        top.addView(u.icon(R.drawable.ic_back, "Back", u.ink2) { finish() })
        top.addView(u.text("Model library", 19f, u.ink, Ui.BOLD).apply { isAccessibilityHeading = true }, Ui.size(0, Ui.WRAP, 1f).apply { leftMargin = u.dp(4f) })
        page.addView(top)

        val list = u.box(LinearLayout.VERTICAL)
        list.setPadding(u.dp(20f), 0, u.dp(20f), u.dp(28f))
        room = u.text("", 16f, u.ink2, Ui.REGULAR)
        list.addView(room, u.wide(4f, 0f))
        for (f in Family.entries) {
            list.addView(u.text(f.title, 28f, u.ink, Ui.BOLD).apply { letterSpacing = -0.01f; isAccessibilityHeading = true }, u.wide(28f, 0f))
            list.addView(u.text(f.about, 16f, u.ink2, Ui.REGULAR), u.wide(0f, 8f))
            for (m in Model.All) if (m.family == f) {
                list.addView(u.rule())
                list.addView(row(m), u.wide(0f, 0f))
            }
        }
        page.addView(ScrollView(this).apply { addView(list); scrollBarStyle = View.SCROLLBARS_OUTSIDE_OVERLAY }, Ui.size(Ui.MATCH, 0, 1f))
        root.addView(page, FrameLayout.LayoutParams(Ui.MATCH, Ui.MATCH))
        setContentView(root)
        showRoom()
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    private fun showRoom() {
        val here = Model.All.filter { assistant.has(it) }
        val free = Model.size(noBackupFilesDir.usableSpace)
        room.text = when (here.size) {
            0 -> "No model on this phone yet. $free free."
            1 -> "1 model on this phone, ${Model.size(here[0].info.bytes)}. $free free."
            else -> "${here.size} models on this phone, ${Model.size(here.sumOf { it.info.bytes })}. $free free."
        }
    }

    /** One size of a family. Drawn anew only where something changes. */
    private fun row(m: Model): View {
        val row = u.box(LinearLayout.VERTICAL)
        row.setPadding(0, u.dp(12f), 0, u.dp(12f))
        row.background = u.touch(null, 12f, u.accent)
        val line = u.box(LinearLayout.HORIZONTAL)
        // As wide as the widest, also when the user has large text.
        val weight = u.text(m.weight, 24f, u.ink, Ui.BOLD).apply { fontFeatureSettings = "tnum" }
        line.addView(weight, Ui.size(weight.paint.measureText("000M").toInt() + u.dp(14f), Ui.WRAP, 0f))
        val words = u.box(LinearLayout.VERTICAL)
        words.addView(u.text("${m.word}, ${m.size}", 17f, u.ink, Ui.MEDIUM))
        val note = u.text(m.about, 15f, u.ink2, Ui.REGULAR)
        words.addView(note)
        line.addView(words, Ui.size(0, Ui.WRAP, 1f).apply { rightMargin = u.dp(12f) })
        val control = FrameLayout(this)
        line.addView(control)
        row.addView(line)
        val thread = ThreadBar(this, u.accent, u.line, u.knot, u.dp(1f).toFloat())
        row.addView(thread, u.wide(8f, 0f).apply { height = u.dp(14f) })

        var shown = ""
        fun set(what: String, make: () -> View) {
            if (what == shown) return
            shown = what
            control.removeAllViews()
            control.addView(make())
        }
        scope.launch {
            combine(DownloadWorker.state(this@LibraryActivity, m), assistant.phase, assistant.deleted) { w, _, _ -> w }.collect { w ->
                val has = assistant.has(m)
                val inUse = has && m == assistant.model
                val loading = !has && w != null && !w.state.isFinished
                val waits = loading && w?.state == WorkInfo.State.ENQUEUED
                val wasRunning = m in running
                if (loading) running += m else running -= m
                val percent = w?.progress?.getInt("percent", 0) ?: 0
                val step = w?.progress?.getString("step") ?: "Starting the download"
                val part = if (has || loading) 0 else m.file(this@LibraryActivity).unfinished
                val problem = w?.takeIf { !has && wasRunning && it.state == WorkInfo.State.FAILED }?.outputData?.getString("problem")
                if (problem != null) {
                    note.text = problem
                } else if (loading || has || wasRunning || shown.isEmpty()) {
                    note.text = if (waits) "Waiting for the network" else if (loading) "$step, $percent%" else if (part > 0) "${100 * part / m.info.bytes}% is on this phone already." else m.about
                }
                note.setTextColor(if (problem != null) u.warn else u.ink2)
                thread.visibility = if (loading) View.VISIBLE else View.GONE
                if (loading) thread.progress(when (step) {
                    "Checking the file" -> 0.9f + percent * 0.0003f
                    "Preparing it for this phone" -> 0.93f + percent * 0.0007f
                    else -> percent * 0.009f
                })
                when {
                    loading -> set("stop") { u.icon(R.drawable.ic_stop, "Stop downloading ${m.name}", u.accent) { stop(m) } }
                    inUse -> set("in use") { u.text("In use", 15f, u.ink2, Ui.MEDIUM).apply { gravity = Gravity.CENTER; minWidth = u.dp(76f) } }
                    has -> set("chat") { pill("Chat", kit.dye, Kit.WHITE, "Chat with ${m.name}") { chat(m) } }
                    part > 0 -> set("go on") { pill("Go on", u.wash, u.accent, "Go on downloading ${m.name}") { get(m) } }
                    else -> set("get") { pill("Get", u.wash, u.accent, "Download ${m.name}, ${m.size}") { if (m.info.openLicence) get(m) else details(m) } }
                }
                showRoom()
            }
        }
        row.setOnClickListener { details(m) }
        return row
    }

    private fun pill(s: String, fill: Int, ink: Int, what: String, act: () -> Unit) = u.button(s, true) { act() }.apply {
        background = u.touch(u.round(fill, 24f), 24f, ink)
        setTextColor(ink)
        textSize = 16f
        minWidth = u.dp(76f)
        minimumWidth = u.dp(76f)
        contentDescription = what
    }.pressable()

    private fun details(m: Model) {
        val has = assistant.has(m)
        val stop = if (m in running) ({ stop(m) }) else null
        kit.details(m, has, m.file(this).unfinished, has && m == assistant.model, stop, { get(m) }, { chat(m) }, { assistant.delete(m) })
    }

    private fun stop(m: Model) {
        scope.launch { DownloadWorker.stop(this@LibraryActivity, m) }
    }

    private fun get(m: Model) = kit.beforeDownload(m) { mobile ->
        // The first model: the start screen shows how it comes. Any other comes while the user goes on.
        if (assistant.phase.value == Assistant.Phase.Choose) {
            assistant.get(m, mobile)
            finish()
        } else scope.launch { DownloadWorker.start(this@LibraryActivity, m, mobile) }
    }

    private fun chat(m: Model) {
        if (m != assistant.model || assistant.phase.value != Assistant.Phase.Ready) assistant.open(m)
        finish()
    }
}
