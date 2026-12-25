// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt

import android.content.Context

/**
 * A model that TikauRT knows by name and was tested with.
 *
 * Each has its own licence, not the one of TikauRT. Read it before your app offers the model.
 */
public class ModelInfo internal constructor(
    /** Short name, for example `qwen2.5:0.5b`. Never changes. */
    public val name: String,
    /** Name for people to read. */
    public val title: String,
    /** Who made the model. */
    public val maker: String,
    /** Size of the download. The model takes as much on the phone, and twice that while it is being converted. */
    public val bytes: Long,
    public val licence: String,
    public val licenceUrl: String,
    /** The licence is Apache 2.0: use it for anything. Otherwise it has rules of its own, for you and for the people who use your app. */
    public val openLicence: Boolean,
    /** The address of exactly this version of the file. */
    public val url: String,
    public val sha256: String,
) {
    /** The model on this phone, or on its way there. */
    public fun download(context: Context): ModelDownload = ModelDownload(context, url, sha256)

    override fun toString(): String = name
}

/**
 * The models that TikauRT knows by name.
 *
 * ```
 * val model = Models["qwen2.5:0.5b"].download(context)
 * if (!model.ready) model.start().collect { progressBar.progress = it.percent }
 * val tikau = Tikau.load(context, model.file)
 * ```
 *
 * The files are on Hugging Face, in the version that was tested. Any other model of these families works with [ModelDownload] and its
 * address.
 */
public object Models {
    private const val APACHE = "Apache License 2.0"

    private fun qwen(name: String, title: String, bytes: Long, file: String, commit: String, sha256: String) = ModelInfo(
        name, title, "Qwen team, Alibaba Cloud", bytes, APACHE, "https://huggingface.co/Qwen/$file/blob/main/LICENSE", true, at(file, commit, "$file-Q4_K_M"), sha256,
    )

    private fun smol(name: String, title: String, bytes: Long, file: String, quant: String, commit: String, sha256: String) = ModelInfo(
        name, title, "Hugging Face", bytes, APACHE, "https://www.apache.org/licenses/LICENSE-2.0", true, at(file, commit, "$file-$quant"), sha256,
    )

    private fun llama(name: String, title: String, bytes: Long, file: String, commit: String, sha256: String) = ModelInfo(
        name, title, "Meta", bytes, "Llama 3.2 Community License", "https://www.llama.com/llama3_2/license/", false, at(file, commit, "$file-Q4_K_M"), sha256,
    )

    private fun gemma(name: String, title: String, bytes: Long, file: String, quant: String, commit: String, sha256: String) = ModelInfo(
        name, title, "Google DeepMind", bytes, "Gemma Terms of Use", "https://ai.google.dev/gemma/terms", false, at(file, commit, "$file-$quant"), sha256,
    )

    private fun at(repo: String, commit: String, file: String) = "https://huggingface.co/bartowski/$repo-GGUF/resolve/$commit/$file.gguf"

    /** All of them, the smallest of each family first. */
    public val all: List<ModelInfo> = listOf(
        qwen("qwen2.5:0.5b", "Qwen 2.5 0.5B", 397_808_192, "Qwen2.5-0.5B-Instruct",
            "41ba88dbac95fed2528c92514c131d73eb5a174b", "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"),
        qwen("qwen2.5:1.5b", "Qwen 2.5 1.5B", 986_048_768, "Qwen2.5-1.5B-Instruct",
            "9eadc66189c7641e1ddd226b8267a9119b2ce2d4", "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370"),
        qwen("qwen2.5-coder:0.5b", "Qwen 2.5 Coder 0.5B", 397_808_288, "Qwen2.5-Coder-0.5B-Instruct",
            "69a2c192eed24297fb09a34d8ba948b8624cc3e2", "0128e77564e43d40682f82d7ebe8a9abdf0c24c8f55fa85629f8cc156b1b6560"),
        qwen("qwen2.5-coder:1.5b", "Qwen 2.5 Coder 1.5B", 986_048_800, "Qwen2.5-Coder-1.5B-Instruct",
            "1af47f78b1f9b0c242fabe43f7a365d5a67f3207", "f530705d447660a4336c329981af164b471b60b974b1d808d57e8ec9fe23b239"),
        smol("smollm2:360m", "SmolLM2 360M", 386_405_280, "SmolLM2-360M-Instruct", "Q8_0",
            "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec", "c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b"),
        smol("smollm2:1.7b", "SmolLM2 1.7B", 1_055_609_824, "SmolLM2-1.7B-Instruct", "Q4_K_M",
            "1f03464768bfcc0319fc50da8ff5fb20b6417ba2", "77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7"),
        llama("llama3.2:1b", "Llama 3.2 1B", 807_694_464, "Llama-3.2-1B-Instruct",
            "067b946cf014b7c697f3654f621d577a3e3afd1c", "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83"),
        llama("llama3.2:3b", "Llama 3.2 3B", 2_019_377_696, "Llama-3.2-3B-Instruct",
            "5ab33fa94d1d04e903623ae72c95d1696f09f9e8", "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff"),
        gemma("gemma3:270m", "Gemma 3 270M", 291_545_888, "google_gemma-3-270m-it", "Q8_0",
            "d127a4e2c6ed47fdf409a956867b604c040432f9", "2fd6d1f8cf6b0b09a24c3b85af5c76cced2de37de8436fab96a6126a8a52a703"),
        gemma("gemma3:1b", "Gemma 3 1B", 806_058_496, "google_gemma-3-1b-it", "Q4_K_M",
            "116f76234503685a98f572982177b11d44ec8ff1", "12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d"),
    )

    /** The model with this [name][ModelInfo.name], or null. */
    public fun find(name: String): ModelInfo? = all.firstOrNull { it.name.equals(name, ignoreCase = true) }

    /** The model with this [name][ModelInfo.name]; an [IllegalArgumentException] if there is none. */
    public operator fun get(name: String): ModelInfo =
        find(name) ?: throw IllegalArgumentException("no model called '$name'; there are ${all.joinToString { it.name }}")

    /** Those that are on this phone, ready to be loaded. */
    public fun onPhone(context: Context): List<ModelInfo> = all.filter { it.download(context).ready }
}
