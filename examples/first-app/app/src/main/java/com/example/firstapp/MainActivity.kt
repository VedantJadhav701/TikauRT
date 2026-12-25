package com.example.firstapp

import android.app.Application
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.tikaurt.ModelDownload
import dev.tikaurt.Tikau
import dev.tikaurt.TikauChat
import dev.tikaurt.TikauException
import dev.tikaurt.Turn
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.launch

// Qwen 2.5 0.5B, 398 MB, Apache 2.0. The checksum is on the file's page at Hugging Face.
private const val MODEL = "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
private const val SHA256 = "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"

/** Holds the model and the chat, also while the screen is turned. */
class ChatModel(app: Application) : AndroidViewModel(app) {
    private val download = ModelDownload(app, MODEL, SHA256)
    private var tikau: Tikau? = null
    private var chat: TikauChat? = null
    private var writing: Job? = null

    var message by mutableStateOf<String?>(null)               // what the user waits for, or what went wrong
    var ready by mutableStateOf(false)                         // for questions
    var needsDownload by mutableStateOf(!download.ready)
    var turns by mutableStateOf(emptyList<Turn>())             // questions with their answers
    var answer by mutableStateOf("")                           // the one being written
    var busy by mutableStateOf(false)

    init { if (download.ready) start() }

    fun start() {
        needsDownload = false
        message = "Starting"
        viewModelScope.launch {
            try {
                download.start().collect { message = "${it.step} the model: ${it.percent} %" }  // nothing to do if it is there
                message = "Loading the model"
                val chat = Tikau.load(getApplication(), download.file).also { tikau = it }.chat().also { chat = it }
                message = null
                ready = true
                launch { chat.turns.collect { turns = it } }
                if (chat.unfinished) show(chat.resume())       // Android closed the app in the middle of an answer
            } catch (e: TikauException) {
                message = e.message
                needsDownload = !download.ready                // offers the button again; the download goes on where it was
            }
        }
    }

    fun ask(question: String) { chat?.let { show(it.send(question)) } }

    fun stop() { writing?.cancel() }

    private fun show(pieces: Flow<String>) {
        busy = true
        answer = ""
        message = null
        writing = viewModelScope.launch {
            try {
                pieces.collect { answer += it }
            } catch (e: TikauException) {
                message = e.message
            } finally {
                busy = false
            }
        }
    }

    override fun onCleared() { tikau?.close() }
}

class MainActivity : ComponentActivity() {
    private val model by viewModels<ChatModel>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MaterialTheme(if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()) {
                Surface(Modifier.fillMaxSize()) { ChatScreen(model) }
            }
        }
    }
}

@Composable
fun ChatScreen(model: ChatModel) {
    var question by remember { mutableStateOf("") }
    Column(Modifier.safeDrawingPadding().padding(16.dp)) {
        LazyColumn(Modifier.weight(1f), reverseLayout = true, verticalArrangement = Arrangement.spacedBy(12.dp)) {
            items(model.turns.reversed()) { turn ->
                Column {
                    Text(turn.question, style = MaterialTheme.typography.titleMedium)
                    Text(if (turn.state == Turn.State.Unfinished) model.answer else turn.answer)
                }
            }
        }
        model.message?.let { Text(it, Modifier.padding(vertical = 12.dp)) }
        if (model.needsDownload) {
            Button({ model.start() }, Modifier.fillMaxWidth()) { Text("Get the model (398 MB, better on Wi-Fi)") }
        } else if (model.ready) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(question, { question = it }, Modifier.weight(1f), placeholder = { Text("Ask something") })
                TextButton(
                    onClick = { if (model.busy) model.stop() else { model.ask(question); question = "" } },
                    enabled = model.busy || question.isNotBlank(),
                ) { Text(if (model.busy) "Stop" else "Send") }
            }
        }
    }
}
