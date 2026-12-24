package dev.mie.sample

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.mie.Mie
import dev.mie.MieChat
import dev.mie.Sampling
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.launch

/**
 * An offline chat that survives being killed. Model: the first .gguf file in the app's files directory
 * (adb push model.mie.gguf /sdcard/Android/data/dev.mie.sample/files/).
 */
class SampleActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var mie: Mie? = null
    private var chat: MieChat? = null
    private var writing: Job? = null
    private lateinit var text: TextView
    private lateinit var input: EditText

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        text = TextView(this).apply { textSize = 16f }
        input = EditText(this).apply { hint = "Ask a question" }
        val send = Button(this).apply { setText("Send or stop"); setOnClickListener { sendOrStop() } }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            fitsSystemWindows = true
            addView(ScrollView(context).apply { addView(text) }, LinearLayout.LayoutParams(-1, 0, 1f))
            addView(input)
            addView(send)
        })
        scope.launch {
            val model = getExternalFilesDir(null)?.listFiles()?.firstOrNull { it.name.endsWith(".gguf") }
            if (model == null) {
                text.text = "Copy a .mie.gguf file to ${getExternalFilesDir(null)}"
                return@launch
            }
            try {
                val m = Mie.load(this@SampleActivity, model).also { mie = it }
                val c = m.chat().also { chat = it }
                showTurns(c)
                // The app was killed in the middle of an answer.
                if (c.unfinished && !intent.getBooleanExtra("leave", false)) show(c.resume())
                command(intent)
            } catch (e: Exception) {
                text.append("\n${e.message}")
            }
        }
    }

    private fun showTurns(c: MieChat) {
        text.text = ""
        for (t in c.turns.value) text.append("\n> ${t.question}\n${t.answer}\n")
    }

    private fun sendOrStop() {
        val c = chat ?: return
        if (writing?.isActive == true) {
            writing?.cancel()
            return
        }
        val question = input.text.toString().ifBlank { return }
        input.setText("")
        text.append("\n> $question\n")
        show(c.send(question))
    }

    private fun show(answer: Flow<String>) {
        writing = scope.launch {
            try {
                answer.collect { text.append(it) }
                Log.i("sample", "answer: " + chat?.turns?.value?.lastOrNull()?.let { "${it.state} ${it.answer.replace("\n", "\\n")}" })
            } catch (e: dev.mie.MieException) {
                text.append("\n${e.message}")
                Log.i("sample", "failed: ${e.message}")
            }
        }
    }

    override fun onDestroy() {
        scope.cancel()
        mie?.close()
        super.onDestroy()
    }

    // For the test script (tools/library_test.sh): am start with --es ask "..." or --es do clear, stop, turns; --ez leave true: do not go on
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        command(intent)
    }

    private fun command(intent: Intent) {
        val c = chat ?: return
        intent.getStringExtra("ask")?.let {
            text.append("\n> $it\n")
            show(c.send(it, maxTokens = intent.getIntExtra("n", 60), sampling = Sampling.Exact))
        }
        when (intent.getStringExtra("do")) {
            "stop" -> writing?.cancel()
            "turns" -> Log.i("sample", "turns: " + c.turns.value.joinToString(" | ") { "${it.state} ${it.question} -> ${it.answer.replace("\n", "\\n")}" })
            "clear" -> scope.launch {
                c.clear()
                showTurns(c)
                Log.i("sample", "cleared")
            }
        }
    }
}
