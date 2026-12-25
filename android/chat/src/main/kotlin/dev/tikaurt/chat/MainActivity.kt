// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.ColorStateList
import android.net.ConnectivityManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.text.Editable
import android.text.InputType
import android.text.TextUtils
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.WindowInsetsController
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import dev.tikaurt.Turn
import dev.tikaurt.look.Markdown
import dev.tikaurt.look.R
import dev.tikaurt.look.Ui
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/** Shows what the [Assistant] has and does. Holds nothing itself, so Android may close and rebuild it at any time. */
class MainActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var assistant: Assistant
    private lateinit var u: Ui
    private lateinit var modelName: TextView
    private lateinit var state: TextView
    private lateinit var clear: ImageButton
    private lateinit var scroll: ScrollView
    private lateinit var content: LinearLayout
    private lateinit var notice: TextView
    private lateinit var field: LinearLayout
    private lateinit var input: EditText
    private lateinit var send: ImageButton
    private var answer: Ui.Answer? = null      // the one being written
    private var answerNote: TextView? = null
    private var bar: ProgressBar? = null       // of the download
    private var barText: TextView? = null
    private var shown = NEWEST                 // how many turns are on the screen

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        assistant = Assistant.of(this)
        build()
        // Everything is drawn anew when something else is to be seen; only progress and the text being written change in place.
        scope.launch {
            combine(assistant.phase.map { p -> if (p is Assistant.Phase.Getting) p.waitsForWifi else p }.distinctUntilChanged(), assistant.turns,
                assistant.live.map { l -> l != null }.distinctUntilChanged()) { _, _, _ -> }.collect { show() }
        }
        scope.launch { assistant.phase.collect { showState(); showProgress() } }
        scope.launch {
            assistant.problem.collect { p ->
                notice.text = p
                notice.visibility = if (p == null) View.GONE else View.VISIBLE
            }
        }
        scope.launch {
            assistant.live.collect {
                showLive(it)
                delay(70)  // not for every piece of a word: drawing takes time from the model
            }
        }
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    // ------------------------------------------------------------------------------------------------ the frame

    private fun build() {
        u = Ui(this)
        val root = FrameLayout(this)
        root.setBackgroundColor(u.ground)
        Ui.insets(root)
        if (Build.VERSION.SDK_INT >= 30) {
            window.setDecorFitsSystemWindows(false)
            val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            window.decorView.post { window.insetsController?.setSystemBarsAppearance(if (resources.getBoolean(R.bool.light_bars)) light else 0, light) }
        }
        window.decorView.setBackgroundColor(u.ground)

        val page = u.box(LinearLayout.VERTICAL)
        val top = u.box(LinearLayout.HORIZONTAL)
        top.setPadding(u.dp(12f), u.dp(6f), u.dp(4f), u.dp(6f))
        modelName = u.text("", 18f, u.ink, Ui.BOLD).apply { setSingleLine(); ellipsize = TextUtils.TruncateAt.END }
        state = u.text("", 13f, u.ink2, Ui.REGULAR)
        val name = u.box(LinearLayout.HORIZONTAL)
        name.addView(modelName, Ui.size(Ui.WRAP, Ui.WRAP, 0f))
        name.addView(ImageView(this).apply { setImageResource(R.drawable.ic_down); imageTintList = ColorStateList.valueOf(u.ink2) }, Ui.size(u.dp(22f), u.dp(22f), 0f))
        val pick = u.box(LinearLayout.VERTICAL)
        pick.addView(name)
        pick.addView(state)
        pick.setPadding(u.dp(8f), u.dp(4f), u.dp(8f), u.dp(4f))
        pick.background = u.touch(null, 12f, u.accent)
        pick.setOnClickListener { chooseModel() }
        top.addView(pick, Ui.size(Ui.WRAP, Ui.WRAP, 0f))
        top.addView(View(this), Ui.size(0, 1, 1f))
        clear = u.icon(R.drawable.ic_trash, "Clear the chat", u.ink2) { clearChat() }
        top.addView(clear)
        top.addView(u.icon(R.drawable.ic_info, "About TikauRT", u.ink2) { about() })
        page.addView(top)
        page.addView(u.rule())

        scroll = ScrollView(this).apply { isFillViewport = true; scrollBarStyle = View.SCROLLBARS_OUTSIDE_OVERLAY }
        content = u.box(LinearLayout.VERTICAL)
        content.setPadding(u.dp(20f), u.dp(8f), u.dp(20f), u.dp(20f))
        scroll.addView(content)
        page.addView(scroll, Ui.size(Ui.MATCH, 0, 1f))

        notice = u.text("", 14f, u.warn, Ui.MEDIUM)
        notice.setPadding(u.dp(20f), u.dp(8f), u.dp(20f), u.dp(4f))
        notice.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        page.addView(notice)

        field = u.box(LinearLayout.HORIZONTAL)
        field.gravity = Gravity.BOTTOM
        field.background = u.round(u.surface, 28f).apply { setStroke(maxOf(1, u.dp(1f)), u.line) }
        field.setPadding(u.dp(18f), u.dp(4f), u.dp(4f), u.dp(4f))
        input = u.style(EditText(this), 16f, u.ink, Ui.REGULAR).apply {
            id = dev.tikaurt.chat.R.id.question
            background = null
            hint = "Ask a question"
            setHintTextColor(u.ink2)
            maxLines = 6
            minHeight = u.dp(48f)
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, u.dp(10f), u.dp(8f), u.dp(10f))
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun afterTextChanged(s: Editable?) = showState()
            })
        }
        field.addView(input, Ui.size(0, Ui.WRAP, 1f))
        send = u.icon(R.drawable.ic_send, "", u.onAccent) { sendOrStop() }
        field.addView(send)
        page.addView(field, u.wide(6f, 10f).apply { leftMargin = u.dp(12f); rightMargin = u.dp(12f) })

        root.addView(page, FrameLayout.LayoutParams(Ui.MATCH, Ui.MATCH))
        setContentView(root)
    }

    /** The bar at the top and the button at the bottom. */
    private fun showState() {
        val phase = assistant.phase.value
        val live = assistant.live.value
        val ready = phase == Assistant.Phase.Ready
        modelName.text = assistant.model?.name ?: "TikauRT"
        state.text = when {
            phase == Assistant.Phase.Choose -> "Choose a model"
            phase is Assistant.Phase.Getting -> "Getting the model"
            phase == Assistant.Phase.Loading -> "Loading"
            live == null -> "Ready, offline"
            live.isEmpty() -> "Reading your question"
            else -> "Writing"
        }
        val can = ready && (live != null || input.text.isNotBlank())
        send.setImageResource(if (live != null) R.drawable.ic_stop else R.drawable.ic_send)
        send.contentDescription = if (live != null) "Stop the answer" else "Send the question"
        send.tooltipText = send.contentDescription
        send.isEnabled = can
        send.background = u.touch(u.round(if (can) u.accent else u.line, 24f), 24f, u.onAccent)
        send.imageTintList = ColorStateList.valueOf(if (can) u.onAccent else u.ink2)
        clear.visibility = if (ready && live == null && assistant.turns.value.isNotEmpty()) View.VISIBLE else View.GONE
        field.visibility = if (ready) View.VISIBLE else View.GONE
        if (live != null) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun show() {
        val follow = atEnd() || assistant.live.value != null
        content.removeAllViews()
        answer = null
        answerNote = null
        bar = null
        barText = null
        when (val phase = assistant.phase.value) {
            Assistant.Phase.Choose -> showModels()
            is Assistant.Phase.Getting -> showDownload(phase.waitsForWifi)
            Assistant.Phase.Loading -> note("Loading the model")
            Assistant.Phase.Ready -> if (assistant.turns.value.isEmpty() && assistant.live.value == null) showWelcome() else showTurns()
        }
        showState()
        showProgress()
        showLive(assistant.live.value)
        if (follow) toEnd()
    }

    private fun note(s: String) {
        content.addView(View(this), Ui.size(1, 0, 1f))
        content.addView(u.text(s, 16f, u.ink2, Ui.REGULAR).apply { gravity = Gravity.CENTER }, u.wide(0f, 0f))
        content.addView(View(this), Ui.size(1, 0, 1f))
    }

    // ------------------------------------------------------------------------------------------------ first start

    private fun showModels() {
        content.addView(View(this), Ui.size(1, 0, 1f))
        content.addView(u.text("An AI chat that stays on this phone", 26f, u.ink, Ui.BOLD), u.wide(24f, 14f))
        thread("It works without internet. If Android closes the app in the middle of an answer, ", "the answer goes on where it stopped.")
        content.addView(u.text("First it needs a model, once. Choose one:", 16f, u.ink, Ui.REGULAR), u.wide(8f, 4f))
        for (m in Model.All) {
            val has = assistant.has(m)
            val card = u.box(LinearLayout.VERTICAL)
            card.background = u.round(u.surface, 20f).apply { setStroke(maxOf(1, u.dp(1f)), u.line) }
            card.setPadding(u.dp(18f), u.dp(16f), u.dp(18f), u.dp(16f))
            card.addView(u.text(m.name, 18f, u.ink, Ui.BOLD))
            card.addView(u.text(m.about, 15f, u.ink2, Ui.REGULAR), u.wide(4f, 12f))
            card.addView(u.button(if (has) "Use it" else "Download, ${m.size}", m == Model.All.first() || has) { if (has) assistant.open(m) else get(m) }, u.wide(0f, 0f))
            content.addView(card, u.wide(12f, 0f))
        }
        content.addView(u.text("Free models by the Qwen team, from huggingface.co. Models this small make mistakes: check what matters.", 13f, u.ink2, Ui.REGULAR), u.wide(14f, 12f))
        content.addView(View(this), Ui.size(1, 0, 1f))
    }

    private fun get(m: Model) {
        // Without the permission the download works too, only the notification is missing.
        if (Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        if (!getSystemService(ConnectivityManager::class.java).isActiveNetworkMetered) return assistant.get(m, mobileData = false)
        AlertDialog.Builder(this).setTitle("No Wi-Fi").setMessage("The model has ${m.size}. Over mobile data that may cost money.")
            .setPositiveButton("Wait for Wi-Fi") { _, _ -> assistant.get(m, mobileData = false) }
            .setNegativeButton("Use mobile data") { _, _ -> assistant.get(m, mobileData = true) }.show()
    }

    private fun showDownload(waits: Boolean) {
        content.addView(View(this), Ui.size(1, 0, 1f))
        barText = u.text("", 20f, u.ink, Ui.BOLD).also { content.addView(it, u.wide(0f, 12f)) }
        bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progressTintList = ColorStateList.valueOf(u.accent)
            progressBackgroundTintList = ColorStateList.valueOf(u.line)
        }.also { content.addView(it, u.wide(0f, 12f)) }
        val m = assistant.model
        content.addView(u.text(if (waits) "It goes on by itself when there is a connection." else "Only this once. You can leave the app; if the connection breaks, it goes on where it was.", 15f, u.ink2, Ui.REGULAR), u.wide(0f, 20f))
        if (waits && m != null) content.addView(u.button("Use mobile data", true) { assistant.get(m, mobileData = true) }, u.wide(0f, 10f))
        content.addView(u.button("Stop", false) { assistant.stopGetting() }, u.wide(0f, 0f))
        content.addView(View(this), Ui.size(1, 0, 1f))
    }

    private fun showProgress() {
        val p = assistant.phase.value as? Assistant.Phase.Getting ?: return
        barText?.text = if (p.waitsForWifi) p.step else "${p.step}: ${p.percent} %"
        bar?.progress = p.percent
    }

    // ------------------------------------------------------------------------------------------------ the chat

    /** Text beside the line with the knot. */
    private fun thread(before: String, after: String) {
        content.addView(Ui.Answer(u).apply { text = before + after; knot(before.length) }, u.wide(0f, 12f))
    }

    private fun showWelcome() {
        content.addView(View(this), Ui.size(1, 0, 1f))
        content.addView(u.text("Ask this phone something", 26f, u.ink, Ui.BOLD), u.wide(24f, 14f))
        thread("Nothing you write leaves this phone. Try it: close the app while it writes, open it again, and ", "the answer goes on.")
        for (s in EXAMPLES) {
            content.addView(u.rule())
            content.addView(u.text(s, 16f, u.accent, Ui.MEDIUM).apply {
                gravity = Gravity.CENTER_VERTICAL
                minHeight = u.dp(52f)
                setPadding(0, u.dp(8f), 0, u.dp(8f))
                background = u.touch(null, 8f, u.accent)
                setOnClickListener { assistant.ask(s) }
            }, u.wide(0f, 0f))
        }
    }

    private fun showTurns() {
        val turns = assistant.turns.value
        val from = maxOf(0, turns.size - shown)
        if (from > 0) content.addView(u.button("Show earlier messages", false) { showEarlier() },
            Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { gravity = Gravity.CENTER_HORIZONTAL; topMargin = u.dp(12f) })
        for (i in from until turns.size) showTurn(i, turns[i], i == turns.lastIndex)
    }

    private fun showTurn(i: Int, t: Turn, last: Boolean) {
        val r = u.dp(20f).toFloat()
        val s = u.dp(6f).toFloat()
        content.addView(u.text(t.question, 16f, u.ink, Ui.REGULAR).apply {
            background = u.round(u.wash, 20f).apply { cornerRadii = floatArrayOf(r, r, r, r, s, s, r, r) }
            setPadding(u.dp(16f), u.dp(10f), u.dp(16f), u.dp(10f))
            maxWidth = (resources.displayMetrics.widthPixels * 0.8f).toInt()
            setTextIsSelectable(true)
        }, Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { gravity = Gravity.END; topMargin = u.dp(20f); bottomMargin = u.dp(14f) })

        val writing = last && assistant.live.value != null && t.state == Turn.State.Unfinished
        val a = Ui.Answer(u)
        a.visibility = if (t.answer.isEmpty()) View.GONE else View.VISIBLE
        content.addView(a, u.wide(0f, 0f))
        val knot = assistant.knot(i)
        val foot = u.box(LinearLayout.HORIZONTAL)
        foot.minimumHeight = u.dp(48f)
        foot.setPadding(u.dp(20f), 0, 0, 0)
        val note = u.text("", 13f, u.ink2, Ui.REGULAR)
        foot.addView(note, Ui.size(0, Ui.WRAP, 1f))
        content.addView(foot, u.wide(0f, 0f))
        if (writing) {
            answer = a
            answerNote = note
            if (!assistant.hasSeenKnot) content.addView(u.button("Try it: close the app now", false) { assistant.killThisApp() },
                Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { leftMargin = u.dp(20f) })
            return
        }
        a.text = Markdown.show(t.answer, u)
        if (knot >= 0) a.knot(Markdown.show(t.answer.take(knot), u).length)
        a.setTextIsSelectable(true)
        note.text = when {
            knot >= 0 -> "The app was closed at the orange knot, and the answer went on there."
            t.state == Turn.State.Stopped && t.answer.isEmpty() -> "No answer"
            t.state == Turn.State.Stopped -> "Stopped here"
            else -> ""
        }
        if (t.answer.isNotEmpty()) foot.addView(u.icon(R.drawable.ic_copy, "Copy the answer", u.ink2) { copy(t.answer) })
    }

    private fun showLive(s: String?) {
        showState()
        val a = answer ?: return
        if (s == null) return
        val follow = atEnd()
        answerNote?.text = if (s.isEmpty()) "Reading your question" else ""
        if (s.isEmpty()) return
        a.text = Markdown.show(s, u)
        val knot = assistant.knot(assistant.turns.value.lastIndex)
        if (knot >= 0) a.knot(Markdown.show(s.take(knot), u).length)
        a.visibility = View.VISIBLE
        if (follow) toEnd()
    }

    private fun showEarlier() {
        val below = content.height - scroll.scrollY
        shown += 2 * NEWEST
        show()
        scroll.post { scroll.scrollTo(0, content.height - below) }
    }

    private fun atEnd() = content.height - scroll.height - scroll.scrollY < u.dp(96f)

    private fun toEnd() {
        scroll.post { scroll.scrollTo(0, content.height) }
    }

    private fun sendOrStop() {
        if (assistant.live.value != null) return assistant.stop()
        val q = input.text.toString().trim()
        if (q.isEmpty() || assistant.phase.value != Assistant.Phase.Ready) return
        input.setText("")
        getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(input.windowToken, 0)
        input.clearFocus()
        assistant.ask(q)
        toEnd()
    }

    private fun clearChat() {
        AlertDialog.Builder(this).setTitle("Clear the chat?").setMessage("All questions and answers are deleted from this phone.")
            .setNegativeButton("Keep", null).setPositiveButton("Clear") { _, _ -> assistant.clear() }.show()
    }

    private fun copy(s: String) {
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Answer", s))
        if (Build.VERSION.SDK_INT < 33) Toast.makeText(this, "Answer copied", Toast.LENGTH_SHORT).show()
    }

    // ------------------------------------------------------------------------------------------------ sheets

    private fun chooseModel() {
        val phase = assistant.phase.value
        if (phase == Assistant.Phase.Choose || phase is Assistant.Phase.Getting) return  // on the screen already
        val list = u.box(LinearLayout.VERTICAL)
        val sheet = u.sheet(list)
        list.addView(u.heading("Models"))
        for (m in Model.All) {
            val has = assistant.has(m)
            val now = m == assistant.model
            val control: View = if (!has) u.button("Get", false) { sheet.dismiss(); get(m) }
                else u.icon(R.drawable.ic_trash, "Delete ${m.name}", u.ink2) { sheet.dismiss(); delete(m) }
            val row = u.row(m.name + if (now) ", in use" else "", "${m.size}. ${m.about}", control)
            if (has && !now) {
                row.background = u.touch(null, 12f, u.accent)
                row.setOnClickListener { sheet.dismiss(); assistant.open(m) }
            }
            list.addView(row)
        }
        list.addView(u.text("Each model has a chat of its own.", 13f, u.ink2, Ui.REGULAR), u.wide(4f, 0f))
        sheet.show()
    }

    private fun delete(m: Model) {
        AlertDialog.Builder(this).setTitle("Delete ${m.name}?").setMessage("Frees ${m.size}. The chat stays, and is there again when you download the model again.")
            .setNegativeButton("Keep", null).setPositiveButton("Delete") { _, _ -> assistant.delete(m) }.show()
    }

    private fun about() {
        val page = u.box(LinearLayout.VERTICAL)
        val sheet = u.sheet(page)
        page.addView(u.text("TikauRT", 24f, u.ink, Ui.BOLD))
        page.addView(u.text("Version ${BuildConfig.VERSION_NAME}, an early version. Made from scratch by Vedant Jadhav.", 15f, u.ink2, Ui.REGULAR), u.wide(2f, 14f))
        page.addView(u.text("Your chat stays on this phone. The internet is used only to download a model.", 16f, u.ink, Ui.REGULAR), u.wide(0f, 10f))
        fun line(s: String, act: () -> Unit) {
            page.addView(u.rule())
            page.addView(u.text(s, 16f, u.accent, Ui.MEDIUM).apply {
                gravity = Gravity.CENTER_VERTICAL
                minHeight = u.dp(52f)
                background = u.touch(null, 8f, u.accent)
                setOnClickListener { act() }
            }, u.wide(0f, 0f))
        }
        if (assistant.live.value != null) line("Close the app in the middle of this answer") { sheet.dismiss(); assistant.killThisApp() }
        line("For app developers: the library and its code") { web("https://github.com/VedantJadhav701/TikauRT") }
        line("Tell us what does not work") { web("https://github.com/VedantJadhav701/TikauRT/issues") }
        line("Vedant Jadhav's website") { web("https://vedantjadhav-ai.vercel.app") }
        line("Licences") { sheet.dismiss(); licences() }
        sheet.show()
    }

    private fun licences() {
        // The library brings these along, see android/tikau/build.gradle.kts.
        val s = listOf("NOTICE", "THIRD_PARTY_NOTICES.md", "LICENSE").joinToString("\n\n\n") { f ->
            javaClass.classLoader?.getResourceAsStream("META-INF/tikaurt/$f")?.use { it.reader().readText() } ?: f
        }
        val text = u.text("$s\n\n\nThis app also uses Kotlin and AndroidX, Apache License 2.0.", 13f, u.ink, Ui.REGULAR)
        text.setPadding(u.dp(24f), u.dp(12f), u.dp(24f), u.dp(12f))
        AlertDialog.Builder(this).setTitle("Licences").setView(ScrollView(this).apply { addView(text) }).setPositiveButton("Close", null).show()
    }

    private fun web(address: String) {
        try {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(address)))
        } catch (e: android.content.ActivityNotFoundException) {
            Toast.makeText(this, address, Toast.LENGTH_LONG).show()
        }
    }

    private companion object {
        const val NEWEST = 10
        val EXAMPLES = listOf("Explain in simple words how a solar panel works", "Write a polite message asking for a day off", "Give me five ideas for a quick dinner")
    }
}
