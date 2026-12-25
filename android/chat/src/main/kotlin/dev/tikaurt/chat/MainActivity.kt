// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.ColorStateList
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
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
    private lateinit var dare: LinearLayout     // to close the app in the middle of an answer, until the user has seen what happens then
    private lateinit var field: LinearLayout
    private lateinit var input: EditText
    private lateinit var send: SendButton
    private val entrances = Entrances()
    private var dye = 0
    private var chosen = Model.All.first()
    private var answer: ThreadAnswer? = null      // the one being written
    private var tiedSince = -10_000L           // when the knot of this answer began to be tied
    private var bar: Weave? = null             // of the download
    private var barText: TextView? = null
    private var barStep: TextView? = null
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
                delay(60)  // not for every piece of a word: drawing takes time from the model
            }
        }
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    // ------------------------------------------------------------------------------------------------ the frame

    private fun build() {
        u = Ui(this, resources.getFont(dev.tikaurt.chat.R.font.anek))
        dye = getColor(dev.tikaurt.chat.R.color.dye)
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
        modelName = u.text("", 19f, u.ink, Ui.BOLD).apply { setSingleLine(); ellipsize = TextUtils.TruncateAt.END }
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

        scroll = ScrollView(this).apply { isFillViewport = true; scrollBarStyle = View.SCROLLBARS_OUTSIDE_OVERLAY }
        content = u.box(LinearLayout.VERTICAL)
        content.setPadding(u.dp(20f), u.dp(8f), u.dp(20f), u.dp(20f))
        content.clipToPadding = false
        content.clipChildren = false
        scroll.addView(content)
        // The keyboard takes from the height: what was at the end stays at the end.
        scroll.addOnLayoutChangeListener { _, _, t, _, b, _, t0, _, b0 ->
            val less = (b0 - t0) - (b - t)
            if (less > 0 && content.height - (b0 - t0) - scroll.scrollY < u.dp(96f)) toEnd()
        }
        page.addView(scroll, Ui.size(Ui.MATCH, 0, 1f))

        notice = u.text("", 14f, u.warn, Ui.MEDIUM)
        notice.setPadding(u.dp(20f), u.dp(8f), u.dp(20f), u.dp(4f))
        notice.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        page.addView(notice)

        dare = u.box(LinearLayout.HORIZONTAL)
        dare.setPadding(u.dp(20f), u.dp(6f), u.dp(12f), u.dp(6f))
        dare.addView(u.text("Try it: close the app now, then open it again.", 15f, u.ink2, Ui.REGULAR), Ui.size(0, Ui.WRAP, 1f).apply { rightMargin = u.dp(12f) })
        dare.addView(button("Close the app", u.knot, getColor(dev.tikaurt.chat.R.color.on_knot)) { assistant.killThisApp() }, Ui.size(Ui.WRAP, Ui.WRAP, 0f))
        page.addView(dare)

        field = u.box(LinearLayout.HORIZONTAL)
        field.gravity = Gravity.BOTTOM
        field.background = u.round(u.surface, 28f).apply { setStroke(maxOf(1, u.dp(1f)), u.line) }
        field.setPadding(u.dp(18f), u.dp(4f), u.dp(4f), u.dp(4f))
        input = u.style(EditText(this), 17f, u.ink, Ui.REGULAR).apply {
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
        send = SendButton(u, dye).pressable()
        send.setOnClickListener { sendOrStop() }
        field.addView(send, Ui.size(u.dp(48f), u.dp(48f), 0f))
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
        send.set(can, live != null)
        clear.visibility = if (ready && live == null && assistant.turns.value.isNotEmpty()) View.VISIBLE else View.GONE
        field.visibility = if (ready) View.VISIBLE else View.GONE
        dare.visibility = if (live != null && !assistant.hasSeenKnot) View.VISIBLE else View.GONE
        if (live != null) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun show() {
        val chat = assistant.phase.value == Assistant.Phase.Ready && (assistant.turns.value.isNotEmpty() || assistant.live.value != null)
        val follow = chat && (atEnd() || assistant.live.value != null)
        content.removeAllViews()
        answer = null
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
        if (follow) toEnd() else if (!chat) scroll.scrollTo(0, 0)
    }

    private fun note(s: String) {
        content.addView(View(this), Ui.size(1, 0, 1f))
        content.addView(u.text(s, 16f, u.ink2, Ui.REGULAR).apply { gravity = Gravity.CENTER }, u.wide(0f, 0f))
        content.addView(View(this), Ui.size(1, 0, 1f))
    }

    // ------------------------------------------------------------------------------------------------ first start

    /** The word on its rope, from one side of the screen to the other. */
    private fun ropeWord(play: Boolean) {
        val w = resources.displayMetrics.widthPixels
        val word = RopeWord(this, resources.getFont(dev.tikaurt.chat.R.font.anek), u.ink, u.knot, play)
        content.addView(word, Ui.size(Ui.MATCH, (w * 0.4f).toInt(), 0f).apply { leftMargin = -u.dp(20f); rightMargin = -u.dp(20f) })
    }

    private fun button(s: String, fill: Int, ink: Int, act: () -> Unit) =
        u.button(s, true) { act() }.apply { background = u.touch(u.round(fill, 26f), 26f, ink); setTextColor(ink); textSize = 17f; minHeight = u.dp(54f) }.pressable()

    private fun showModels() {
        content.addView(View(this), Ui.size(1, 0, 1f))
        ropeWord(play = !greeted)
        greeted = true
        content.addView(u.text("An AI chat that keeps its thread", 34f, u.ink, Ui.BOLD).apply { setLineSpacing(0f, 0.95f); letterSpacing = -0.01f }, u.wide(20f, 10f))
        content.addView(u.text("Tikau is Hindi for durable. The chat runs on this phone, without internet. If Android closes the app in the middle of an answer, the answer goes on where it stopped.", 17f, u.ink2, Ui.REGULAR), u.wide(0f, 22f))
        content.addView(u.text("It needs a model, once:", 17f, u.ink, Ui.MEDIUM), u.wide(0f, 8f))
        val options = u.box(LinearLayout.VERTICAL)
        val go = button("", dye, WHITE) { if (assistant.has(chosen)) assistant.open(chosen) else get(chosen) }
        fun draw() {
            options.removeAllViews()
            for (m in Model.All) {
                val on = m == chosen
                val row = u.box(LinearLayout.HORIZONTAL)
                row.background = u.touch(u.round(if (on) u.wash else 0, 18f), 18f, u.accent)
                row.setPadding(u.dp(16f), u.dp(12f), u.dp(16f), u.dp(12f))
                val words = u.box(LinearLayout.VERTICAL)
                words.addView(u.text(m.word, 19f, if (on) u.accent else u.ink, Ui.BOLD))
                words.addView(u.text(m.about, 15f, u.ink2, Ui.REGULAR))
                row.addView(words, Ui.size(0, Ui.WRAP, 1f))
                row.addView(u.text(m.size, 17f, if (on) u.accent else u.ink2, Ui.MEDIUM), Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { leftMargin = u.dp(12f) })
                row.isSelected = on
                row.contentDescription = "${m.word}, ${m.size}. ${m.about}" + if (on) " Chosen" else ""
                row.setOnClickListener { chosen = m; draw() }
                options.addView(row, u.wide(0f, 4f))
            }
            go.text = if (assistant.has(chosen)) "Use ${chosen.name}" else "Download ${chosen.name}"
        }
        draw()
        content.addView(options, u.wide(0f, 12f).apply { leftMargin = -u.dp(6f); rightMargin = -u.dp(6f) })
        content.addView(go, u.wide(0f, 12f))
        content.addView(u.text("Free models by the Qwen team, from huggingface.co", 14f, u.ink2, Ui.REGULAR).apply { gravity = Gravity.CENTER }, u.wide(0f, 8f))
        content.addView(View(this), Ui.size(1, 0, 1f))
    }

    private fun get(m: Model) {
        // Without the permission the download works too, only the notification is missing.
        if (Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        val net = getSystemService(ConnectivityManager::class.java)
        val mobile = net.getNetworkCapabilities(net.activeNetwork)?.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) == true
        if (!mobile && !net.isActiveNetworkMetered) return assistant.get(m, mobileData = false)
        question("No Wi-Fi", "The model has ${m.size}. Downloading it over mobile data may cost money.",
            "Wait for Wi-Fi", { assistant.get(m, mobileData = false) }, "Use mobile data") { assistant.get(m, mobileData = true) }
    }

    private fun showDownload(waits: Boolean) {
        content.addView(View(this), Ui.size(1, 0, 1f))
        val w = resources.displayMetrics.widthPixels - u.dp(40f)
        bar = Weave(this, dye, u.accent, u.line, u.ink, u.knot).also { content.addView(it, Ui.size(Ui.MATCH, w * 19 / 27, 0f)) }
        barText = u.text("", 64f, u.ink, Ui.BOLD).apply { letterSpacing = -0.02f; fontFeatureSettings = "tnum" }.also { content.addView(it, u.wide(20f, 0f)) }
        barStep = u.text("", 19f, u.ink, Ui.MEDIUM).also { content.addView(it, u.wide(0f, 8f)) }
        val m = assistant.model
        content.addView(u.text(if (waits) "It goes on by itself when there is Wi-Fi." else "Only this once. You can leave the app; if the connection breaks, it goes on where it was.", 17f, u.ink2, Ui.REGULAR), u.wide(0f, 22f))
        if (waits && m != null) content.addView(button("Use mobile data", dye, WHITE) { assistant.get(m, mobileData = true) }, u.wide(0f, 10f))
        content.addView(button("Stop", u.wash, u.accent) { assistant.stopGetting() }, u.wide(0f, 0f))
        content.addView(View(this), Ui.size(1, 0, 1f))
    }

    private fun showProgress() {
        val p = assistant.phase.value as? Assistant.Phase.Getting ?: return
        barText?.text = "${p.percent}%"
        barStep?.text = if (p.step == "Downloading") "Downloading ${assistant.model?.name}" else p.step
        // The three steps on one cloth: nearly all of the time goes into the first.
        bar?.progress(when (p.step) {
            "Checking the file" -> 0.88f + p.percent * 0.0005f
            "Preparing it for this phone" -> 0.93f + p.percent * 0.0007f
            else -> p.percent * 0.0088f
        })
    }

    // ------------------------------------------------------------------------------------------------ the chat

    private fun showWelcome() {
        content.addView(View(this), Ui.size(1, 0, 1f))
        ropeWord(play = !greeted)
        greeted = true
        content.addView(u.text("Ask this phone something", 34f, u.ink, Ui.BOLD).apply { setLineSpacing(0f, 0.95f); letterSpacing = -0.01f }, u.wide(20f, 8f))
        content.addView(u.text("Nothing you write leaves it.", 17f, u.ink2, Ui.REGULAR), u.wide(0f, 24f))
        content.addView(View(this), Ui.size(1, 0, 1f))
        // Questions that are not sent yet: a tap sends them.
        for ((i, s) in EXAMPLES.withIndex()) {
            val r = u.dp(22f).toFloat()
            val b = u.text(s, 17f, u.accent, Ui.MEDIUM).apply {
                val shape = u.round(0, 22f).apply { cornerRadii = floatArrayOf(r, r, r, r, r / 4, r / 4, r, r); setStroke(u.dp(1.5f), u.accent) }
                background = u.touch(shape, 22f, u.accent)
                setPadding(u.dp(18f), u.dp(12f), u.dp(18f), u.dp(12f))
                setOnClickListener { ask(s) }
            }.pressable()
            content.addView(b, Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { gravity = Gravity.END; topMargin = u.dp(10f) })
            entrances.enter(b, "example$i", u.dp(80f).toFloat(), 0f, 120L * i + 200)
        }
    }

    private fun ask(q: String) {
        entrances.forget("q${assistant.turns.value.size}")
        assistant.ask(q)
        toEnd()
    }

    private fun showTurns() {
        val turns = assistant.turns.value
        val from = maxOf(0, turns.size - shown)
        if (from > 0) content.addView(u.button("Show earlier messages", false) { showEarlier() },
            Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { gravity = Gravity.CENTER_HORIZONTAL; topMargin = u.dp(12f) })
        for (i in from until turns.size) showTurn(i, turns[i], i == turns.lastIndex)
    }

    private fun showTurn(i: Int, t: Turn, last: Boolean) {
        val r = u.dp(22f).toFloat()
        val q = u.text(t.question, 17f, WHITE, Ui.MEDIUM).apply {
            background = u.round(dye, 22f).apply { cornerRadii = floatArrayOf(r, r, r, r, r / 4, r / 4, r, r) }
            setPadding(u.dp(18f), u.dp(12f), u.dp(18f), u.dp(12f))
            maxWidth = (resources.displayMetrics.widthPixels * 0.82f).toInt()
            setTextIsSelectable(true)
        }
        content.addView(q, Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { gravity = Gravity.END; topMargin = u.dp(22f); bottomMargin = u.dp(16f) })

        val writing = last && assistant.live.value != null && t.state == Turn.State.Unfinished
        // From the field at the bottom, where it was written.
        if (writing && assistant.knot(i) < 0) entrances.enter(q, "q$i", 0f, u.dp(90f).toFloat())
        val a = ThreadAnswer(u)
        a.visibility = if (t.answer.isEmpty() && !writing) View.GONE else View.VISIBLE
        a.minHeight = if (writing) u.dp(64f) else 0
        content.addView(a, u.wide(0f, 0f))
        val knot = assistant.knot(i)
        val foot = u.box(LinearLayout.HORIZONTAL)
        foot.minimumHeight = u.dp(48f)
        foot.setPadding(u.dp(22f), 0, 0, 0)
        val note = u.text("", 15f, u.ink2, Ui.REGULAR)
        foot.addView(note, Ui.size(0, Ui.WRAP, 1f))
        content.addView(foot, u.wide(0f, 0f))
        if (writing) {
            answer = a
            a.writing = true
            return
        }
        a.show(Markdown.show(t.answer, u), if (knot >= 0) Markdown.show(t.answer.take(knot), u).length else -1, fade = false)
        a.setTextIsSelectable(true)
        note.text = when {
            knot >= 0 -> "Closed at the knot, and went on"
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
        if (s.isEmpty()) return
        val knot = assistant.knot(assistant.turns.value.lastIndex)
        a.show(Markdown.show(s, u), if (knot >= 0) Markdown.show(s.take(knot), u).length else -1, fade = s.length > knot)
        if (assistant.takeFresh()) tiedSince = SystemClock.uptimeMillis()
        a.tie(tiedSince)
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
        ask(q)
    }

    private fun clearChat() {
        question("Clear the chat?", "All questions and answers are deleted from this phone.", "Clear the chat", { assistant.clear() }, "Keep it")
    }

    private fun copy(s: String) {
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Answer", s))
        if (Build.VERSION.SDK_INT < 33) Toast.makeText(this, "Answer copied", Toast.LENGTH_SHORT).show()
    }

    // ------------------------------------------------------------------------------------------------ sheets

    /** From the bottom of the screen; scrolls when it is higher than that. */
    private fun sheet(content: View) = u.sheet(ScrollView(this).apply { addView(content); isVerticalScrollBarEnabled = false })

    private fun question(title: String, about: String, yes: String, onYes: () -> Unit, no: String, onNo: () -> Unit = {}) {
        val page = u.box(LinearLayout.VERTICAL)
        val sheet = sheet(page)
        page.addView(u.text(title, 24f, u.ink, Ui.BOLD))
        page.addView(u.text(about, 17f, u.ink2, Ui.REGULAR), u.wide(4f, 20f))
        page.addView(button(yes, dye, WHITE) { sheet.dismiss(); onYes() }, u.wide(0f, 10f))
        page.addView(button(no, u.wash, u.accent) { sheet.dismiss(); onNo() }, u.wide(0f, 0f))
        sheet.show()
    }

    private fun chooseModel() {
        val phase = assistant.phase.value
        if (phase == Assistant.Phase.Choose || phase is Assistant.Phase.Getting) return  // on the screen already
        val list = u.box(LinearLayout.VERTICAL)
        val sheet = sheet(list)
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
        question("Delete ${m.name}?", "Frees ${m.size}. The chat stays, and is there again when you download the model again.", "Delete the model", { assistant.delete(m) }, "Keep it")
    }

    private fun about() {
        val page = u.box(LinearLayout.VERTICAL)
        val sheet = sheet(page)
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
        val font = resources.openRawResource(dev.tikaurt.chat.R.raw.anek_licence).use { it.reader().readText() }
        val page = u.box(LinearLayout.VERTICAL)
        page.addView(u.text("Licences", 24f, u.ink, Ui.BOLD), u.wide(0f, 12f))
        page.addView(u.text("This app also uses Kotlin and AndroidX (Apache License 2.0) and the font Anek by Ek Type (SIL Open Font License 1.1).\n\n\n" +
            "${s.replace("`", "")}\n\n\nAnek\n\n$font", 14f, u.ink, Ui.REGULAR))
        sheet(page).show()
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
        const val WHITE = 0xFFFFFFFF.toInt()
        var greeted = false  // the rope is cut and tied once in the life of the process
        val EXAMPLES = listOf("Explain in simple words how a solar panel works", "Write a polite message asking for a day off", "Give me five ideas for a quick dinner")
    }
}
