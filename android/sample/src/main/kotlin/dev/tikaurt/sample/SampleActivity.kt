// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.sample

import android.app.Activity
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.work.NetworkType
import androidx.work.WorkInfo
import dev.tikaurt.Document
import dev.tikaurt.Tikau
import dev.tikaurt.TikauChat
import dev.tikaurt.TikauException
import dev.tikaurt.ModelDownload
import dev.tikaurt.Sampling
import dev.tikaurt.Turn
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.io.File

/**
 * An offline chat that survives being killed and answers questions about a text file. Model: the first .gguf file in the app's files
 * directory (adb push model.tikau.gguf /sdcard/Android/data/dev.tikaurt.sample/files/), or a small one from the internet (380 MB).
 */
class SampleActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var tikau: Tikau? = null
    private var chat: TikauChat? = null
    private var writing: Job? = null
    private var document: Document? = null
    private var pieces = 0  // of the answer being written, for the test of the speed in the background
    private var service = true
    private val early = ArrayList<Intent>()  // came while the model was loading
    private lateinit var text: TextView
    private lateinit var input: EditText

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        text = TextView(this).apply { textSize = 16f }
        input = EditText(this).apply { hint = "Ask a question" }
        val send = Button(this).apply { setText("Send or stop"); setOnClickListener { sendOrStop() } }
        val open = Button(this).apply { setText("Ask about a text file"); setOnClickListener { pickText() } }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            fitsSystemWindows = true
            addView(ScrollView(context).apply { addView(text) }, LinearLayout.LayoutParams(-1, 0, 1f))
            addView(input)
            addView(send)
            addView(open)
        })
        val leave = intent.getBooleanExtra("leave", false)
        scope.launch {
            try {
                val model = getExternalFilesDir(null)?.listFiles()?.firstOrNull { it.name.endsWith(".gguf") } ?: download()
                val m = Tikau.load(this@SampleActivity, model).also { tikau = it }
                val c = m.chat(intent.getStringExtra("chat") ?: "default").also { chat = it }
                showTurns(c)
                // The app was killed in the middle of an answer.
                if (c.unfinished && !leave) show(c.resume())
                command(intent)
                early.forEach(::command)
            } catch (e: TikauException) {
                text.append("\n${e.message}")
                Log.i("sample", "failed: ${e.message}")
            }
        }
    }

    private suspend fun download(): File {
        val url = intent.getStringExtra("url") ?: MODEL_URL
        val sha256 = intent.getStringExtra("sha256") ?: MODEL_SHA256
        val model = ModelDownload(this, url, sha256)
        if (!model.ready && intent.getBooleanExtra("worker", url == MODEL_URL)) {
            downloadInBackground(url, sha256)
        } else if (!model.ready) model.start().collect {
            text.text = "${it.step} the model: ${it.percent} %\nOnly this once. It goes on where it stopped if it is interrupted."
            Log.i("sample", "${it.step} ${it.done} of ${it.total}")
        }
        Log.i("sample", "model: ${model.file.name} ${model.file.length()}")
        return model.file
    }

    private suspend fun downloadInBackground(url: String, sha256: String) {
        if (url == MODEL_URL) {
            // Without the permission the download works too, only the notification is missing.
            if (Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 2)
            DownloadWorker.start(this, url, sha256)
        } else {
            DownloadWorker.start(this, url, sha256, NetworkType.NOT_REQUIRED)  // a test, from the phone itself
        }
        val end = DownloadWorker.state(this, sha256).first {
            val step = it.progress.getString("text") ?: if (it.state == WorkInfo.State.ENQUEUED) "Waiting for Wi-Fi" else "Getting the model"
            text.text = "$step\nOnly this once. You can leave the app meanwhile."
            Log.i("sample", "worker: ${it.state} $step")
            it.state.isFinished
        }
        if (end.state != WorkInfo.State.SUCCEEDED) throw TikauException(end.outputData.getString("text") ?: "the download was stopped")
    }

    private fun pickText() = startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).setType("text/*").addCategory(Intent.CATEGORY_OPENABLE), 1)

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        val uri = data?.data ?: return
        document = contentResolver.openInputStream(uri)?.use { Document(it.reader().readText()) }
        input.hint = "Ask about the text"
    }

    private fun showTurns(c: TikauChat) {
        text.text = ""
        for (t in c.turns.value) text.append("\n> ${t.question}\n${t.answer}\n${hint(t)}")
    }

    private fun hint(t: Turn?) = if (t?.unsure == true) "(Not sure: the text may not say this.)\n" else ""

    private fun sendOrStop() {
        val c = chat ?: return
        if (writing?.isActive == true) {
            writing?.cancel()
            return
        }
        val question = input.text.toString().ifBlank { return }
        input.setText("")
        text.append("\n> $question\n")
        show(c.send(question, document = document))
    }

    private fun show(answer: Flow<String>) {
        writing = scope.launch {
            try {
                pieces = 0
                (if (service) AnswerService.around(this@SampleActivity, answer) else answer).collect {
                    text.append(it)
                    pieces++
                }
                Log.i("sample", "pieces: $pieces")
                text.append("\n" + hint(chat?.turns?.value?.lastOrNull()))
                Log.i("sample", "answer: " + chat?.turns?.value?.lastOrNull()?.let { "${it.state} ${it.answer.replace("\n", "\\n")}" })
            } catch (e: TikauException) {
                text.append("\n${e.message}")
                Log.i("sample", "failed: ${e.message}")
            }
        }
    }

    override fun onStop() {
        super.onStop()
        if (writing?.isActive == true) Log.i("sample", "left: $pieces")
    }

    override fun onDestroy() {
        scope.cancel()
        tikau?.close()
        super.onDestroy()
    }

    // For the test scripts (scripts/phone/library_test.sh, download_test.sh): am start with --es ask "..." [--es schema '{...}'] [--es doc file] [--es chat name] or
    // --es do clear, stop, turns; --ez leave true: do not go on; --es url, --es sha256: get this model, --ez worker true: in the background; --ez service false: without AnswerService
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (chat == null) early += intent else command(intent)
    }

    private fun command(intent: Intent) {
        intent.getStringExtra("chat")?.let { name -> chat = tikau?.chat(name)?.also(::showTurns) }
        val c = chat ?: return
        service = intent.getBooleanExtra("service", true)
        intent.getStringExtra("ask")?.let {
            text.append("\n> $it\n")
            val doc = intent.getStringExtra("doc")?.let { name -> Document(File(getExternalFilesDir(null), name).readText()) }
            try {
                show(c.send(it, intent.getIntExtra("n", 60), Sampling.Exact, intent.getStringExtra("schema"), doc))
            } catch (e: IllegalArgumentException) {
                Log.i("sample", "refused: ${e.message}")
            }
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

    private companion object {
        // Qwen2.5 0.5B Instruct, Apache-2.0.
        const val MODEL_URL = "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        const val MODEL_SHA256 = "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"
    }
}
