// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt

import kotlin.math.ln
import kotlin.math.min

/**
 * A text to ask questions about, of any length: [TikauChat.send] gives the model the passages that fit the question best.
 *
 * ```
 * val contract = Document(File(...).readText())
 * chat.send("When is the rent due?", document = contract).collect { ... }
 * chat.turns.value.last().passages     // where the answer comes from
 * ```
 *
 * Passages are found by the words they share with the question, rare ones counting most; nothing is loaded for that, and it takes
 * milliseconds. A question in other words than the text's ("cost" for "price") can miss. Making one takes about as long as reading
 * the text; keep it while questions are asked. Safe to use from any thread.
 */
public class Document(text: String) {
    /** The text in pieces of about a paragraph, in order. */
    public val passages: List<String> = split(text)

    private val counts: List<Map<String, Int>> = passages.map { p -> terms(p).groupingBy { it }.eachCount() }
    private val lengths = counts.map { it.values.sum() }
    private val meanLength = lengths.average().coerceAtLeast(1.0)
    private val spread = HashMap<String, Int>().also { m -> for (c in counts) for (t in c.keys) m.merge(t, 1, Int::plus) }

    /**
     * The passages that fit the question best, in the order of the text, together at most [maxChars] long (but at least one). The
     * whole text if it is short enough, and its beginning if no word of the question is in it.
     *
     * @param before the question before this one: "And when does it end?" is about what that one was about.
     */
    public fun find(question: String, before: String? = null, maxChars: Int = 1600): List<String> {
        if (passages.sumOf { it.length } <= maxChars) return passages
        val weights = HashMap<String, Double>()
        before?.let { b -> terms(b).forEach { weights[it] = 0.3 } }
        terms(question).forEach { weights[it] = 1.0 }
        val scores = passages.indices.associateWith { score(it, weights) }.filterValues { it > 0 }
        val best = if (scores.isEmpty()) passages.indices.toList() else scores.entries.sortedByDescending { it.value }.map { it.key }
        val chosen = ArrayList<Int>()
        var chars = 0
        for (i in best) {
            // Not one that hardly fits, only because there is room.
            if (chosen.size > 0 && (chars + passages[i].length > maxChars || (scores.isNotEmpty() && scores.getValue(i) < 0.25 * scores.getValue(best[0])))) break
            chosen += i
            chars += passages[i].length
        }
        return chosen.sorted().map { passages[it] }
    }

    /** BM25. */
    private fun score(i: Int, weights: Map<String, Double>): Double {
        var s = 0.0
        for ((t, w) in weights) {
            val n = counts[i][t] ?: continue
            val df = spread.getValue(t)
            s += w * ln(1 + (passages.size - df + 0.5) / (df + 0.5)) * n * 2.2 / (n + 1.2 * (0.25 + 0.75 * lengths[i] / meanLength))
        }
        return s
    }

    internal companion object {
        private const val PASSAGE = 500  // characters
        private val PARAGRAPH = Regex("\\n\\s*\\n")
        private val SENTENCE = Regex("(?<=[.!?\u0964])\\s+|(?<=[\u3002\uFF01\uFF1F])\\s*|\\n")
        private val SPACE = Regex("\\s+")
        private val WORD = Regex("[\\p{L}\\p{M}\\p{N}]+")
        // Written without spaces between words.
        private val UNSPACED = setOf(Character.UnicodeScript.HAN, Character.UnicodeScript.HIRAGANA, Character.UnicodeScript.KATAKANA, Character.UnicodeScript.THAI, Character.UnicodeScript.LAO, Character.UnicodeScript.KHMER, Character.UnicodeScript.MYANMAR)

        /** Whole sentences, where they are not too long, and paragraphs together where they fit. */
        fun split(text: String): List<String> {
            val out = ArrayList<String>()
            val now = StringBuilder()
            fun end() {
                if (now.isNotEmpty()) out += now.toString()
                now.setLength(0)
            }
            for (paragraph in text.replace("\r\n", "\n").split(PARAGRAPH)) {
                val sentences = paragraph.split(SENTENCE).map { it.replace(SPACE, " ").trim() }.filter { it.isNotEmpty() }.flatMap(::cut)
                if (sentences.isEmpty()) continue
                if (now.isNotEmpty() && now.length + 1 + sentences.sumOf { it.length + 1 } > PASSAGE) {
                    // A heading stays with what follows it.
                    if (now.length > 80) end()
                }
                var glue = "\n"
                for (s in sentences) {
                    if (now.isNotEmpty() && now.length + 1 + s.length > PASSAGE) end()
                    if (now.isNotEmpty()) now.append(glue)
                    now.append(s)
                    glue = " "
                }
            }
            end()
            return out
        }

        private fun cut(sentence: String): List<String> {
            if (sentence.length <= PASSAGE) return listOf(sentence)
            val out = ArrayList<String>()
            var at = 0
            while (at < sentence.length) {
                var end = min(at + PASSAGE, sentence.length)
                if (end < sentence.length) {
                    val space = sentence.lastIndexOf(' ', end)
                    if (space > at + PASSAGE / 2) end = space
                    else if (Character.isLowSurrogate(sentence[end])) --end
                }
                sentence.substring(at, end).trim().let { if (it.isNotEmpty()) out += it }
                at = end
            }
            return out
        }

        private val NUMBER = Regex("\\d+(?:[.,]\\d+)*")
        private val LIST = Regex("(?m)^\\s*\\d+[.)]\\s")

        private fun numbers(text: String) = NUMBER.findAll(text).map { it.value.replace(Regex("[.,]"), "") }.toSet()

        /**
         * Whether the passages may not have the answer: half of the question's words are not in them, or a number of the question or of
         * the answer is not.
         */
        fun doubtful(question: String, answer: String, passages: List<String>): Boolean {
            val text = passages.joinToString("\n")
            val known = numbers(text)
            if (!known.containsAll(numbers(question)) || !(known + numbers(question)).containsAll(numbers(answer.replace(LIST, "")))) return true
            val asked = terms(question).toSet()
            val there = terms(text).toHashSet()
            return asked.isNotEmpty() && asked.count { it in there } <= 0.5 * asked.size
        }

        /** Words, cut to their beginning so that forms of a word are one ("payments", "payment"); pairs of characters where words are not separated. */
        fun terms(text: String): List<String> {
            val out = ArrayList<String>()
            for (m in WORD.findAll(text.lowercase())) {
                val w = m.value
                if (Character.UnicodeScript.of(w.codePointAt(0)) in UNSPACED) {
                    if (w.length == 1) out += w
                    for (i in 0 until w.length - 1) out += w.substring(i, i + 2)
                } else if (w !in COMMON) {
                    out += if (w[0].isDigit()) w else w.removeSuffix("s").ifEmpty { w }.take(6)
                }
            }
            return out
        }

        // Rare words count more by themselves, but in a short text these are not frequent enough to tell.
        private val COMMON = ("a an the is are was were be been am do does did has have had will would can could should shall may might must of in on at to for from by with as " +
            "and or not no if than then that this these those it its he she they we you i me my your our their his her who whom what when where which why how " +
            "there here so but about into over under much many long often any some all please tell s").split(' ').toHashSet()
    }
}
