// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.content.Context
import dev.tikaurt.ModelInfo
import dev.tikaurt.Models

/** A model of the library, with what the app says about it. */
class Model(name: String, val word: String, val about: String, key: String? = null) {
    val info: ModelInfo = Models[name]

    /** Of its chat, its download and the settings. Never changes: the chats of older versions of the app are found by it. */
    val key: String = key ?: name.replace(".", "").replace(':', '-')
    val name: String get() = info.title

    /** "1.5B": how many numbers the model has. The bigger ones know more and are slower. */
    val weight: String = name.substringAfter(':').uppercase()
    val size: String get() = size(info.bytes)
    val family: Family get() = Family.entries.first { info.name.substringBefore(':') == it.of }

    fun file(context: Context) = info.download(context)

    companion object {
        /** The first two are offered at the first start. */
        val All = listOf(
            Model("qwen2.5:0.5b", "Quick", "Good to try it. Often gets facts wrong.", key = "qwen-05b"),
            Model("qwen2.5:1.5b", "Better", "Better answers, but slower. Makes mistakes too.", key = "qwen-15b"),
            Model("llama3.2:1b", "Balanced", "Writes well, in Hindi too. Gets facts wrong."),
            Model("llama3.2:3b", "Biggest", "Knows the most of these, and is the slowest. For phones with much memory."),
            Model("gemma3:270m", "Tiny", "Very fast. For short and simple things."),
            Model("gemma3:1b", "Balanced", "Friendly, clear answers. Gets facts wrong."),
            Model("smollm2:360m", "Tiny", "Fast, English only. Often gets facts wrong."),
            Model("smollm2:1.7b", "Better", "Better answers in English, but slower."),
            Model("qwen2.5-coder:0.5b", "Quick", "Small pieces of code. Check what it writes."),
            Model("qwen2.5-coder:1.5b", "Better", "Better code, but slower. Check what it writes."),
        )

        fun of(key: String?) = All.firstOrNull { it.key == key }

        /** With a space at which the line does not break. */
        fun size(bytes: Long) = if (bytes >= 950_000_000) "%.1f\u00A0GB".format(java.util.Locale.US, bytes / 1e9) else "${(bytes + 500_000) / 1_000_000}\u00A0MB"
    }
}

/** Models that belong together, in the order of the library. */
enum class Family(
    val of: String,
    val title: String,
    val about: String,
    /** Questions to begin with. */
    val examples: List<String> = listOf("Explain in simple words how a solar panel works", "Write a polite message asking for a day off", "Give me five ideas for a quick dinner"),
) {
    Qwen("qwen2.5", "Qwen 2.5", "All-rounders that know many languages, by the Qwen team"),
    Llama("llama3.2", "Llama 3.2", "Good writers, by Meta. Built with Llama"),
    Gemma("gemma3", "Gemma 3", "Small and friendly, by Google DeepMind"),
    Smol("smollm2", "SmolLM2", "Made for small devices, by Hugging Face"),
    Coder(
        "qwen2.5-coder", "Qwen 2.5 Coder", "For program code, by the Qwen team",
        listOf("Write a Python function that turns a text around", "What does a for loop do? Show an example in Java", "Make a small web page with a red button"),
    ),
}
