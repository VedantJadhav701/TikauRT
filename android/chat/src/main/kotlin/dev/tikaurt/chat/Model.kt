// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.content.Context
import dev.tikaurt.ModelDownload

/** A model the app offers. Only ones that everybody may use for anything (Apache 2.0). */
class Model(val key: String, val name: String, val about: String, val bytes: Long, private val url: String, val sha256: String) {
    val size: String get() = if (bytes >= 950_000_000) "%.1f GB".format(java.util.Locale.US, bytes / 1e9) else "${bytes / 1_000_000} MB"

    fun file(context: Context) = ModelDownload(context, url, sha256)

    companion object {
        private const val FROM = "https://huggingface.co/bartowski"
        val All = listOf(
            Model(
                "qwen-05b", "Qwen 2.5 0.5B", "Small and quick. Good to see how it works; it often gets facts wrong.", 397_808_192,
                "$FROM/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
                "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
            ),
            Model(
                "qwen-15b", "Qwen 2.5 1.5B", "Better answers, but slower, and it needs more memory. It makes mistakes too.", 986_048_768,
                "$FROM/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
                "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
            ),
        )

        fun of(key: String?) = All.firstOrNull { it.key == key }
    }
}
