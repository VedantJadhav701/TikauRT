// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DocumentTest {
    private val lease = File("../../tests/data/lease.txt").readText()

    @Test
    fun findsThePassageThatAnswers() {
        val d = Document(lease)
        val expected = listOf(
            "When is the rent due?" to "third working day",
            "How much is the deposit?" to "1,680 euros",
            "Can I keep a dog?" to "Dogs and cats",
            "When are the quiet hours?" to "10 in the evening",
            "Who services the boiler?" to "Nordlicht",
            "How many keys did I get?" to "two for the front door",
            "What does heating cost?" to "160 euros",
            "Is an e-mail enough to give notice?" to "an e-mail is not enough",
            "What is the fee for a late payment?" to "fee of 5 euros",
            "Are charcoal barbecues allowed?" to "Barbecues",
            "Which repairs do I pay?" to "75 euros",
            "When does the lease begin?" to "1 March 2026",
        )
        for ((q, a) in expected) assertTrue("$q -> ${d.find(q)}", d.find(q).any { a in it })
        // The best passage alone already has most of them.
        assertTrue(expected.count { (q, a) -> d.find(q, maxChars = 1).single().contains(a) } >= 10)
        assertTrue(d.find("And by how much can it be raised?", before = "How high is the rent?").any { "inflation" in it })
    }

    @Test
    fun knowsWhenTheTextMayNotSay() {
        val d = Document(lease)
        fun doubtful(q: String, a: String = "") = Document.doubtful(q, a, d.find(q))
        for (q in listOf("When is the rent due?", "Which company services the boiler?", "How long is the tenant's notice period?", "When does the lease of 14 Harbour Street begin?"))
            assertTrue(q, !doubtful(q))
        for (q in listOf("Is there a swimming pool?", "What is the landlord's name?", "What happens in 2031?")) assertTrue(q, doubtful(q))
        assertTrue(!doubtful("How much is the deposit?", "The deposit is 1680 euros:\n1. three instalments"))
        assertTrue(doubtful("How much is the deposit?", "The deposit is 2,000 euros."))
        assertTrue(!Document.doubtful("And when?", "", listOf("Something.")))  // no word to go by
    }

    /** Not a test: the input of scripts/phone/question_test.sh, when TIKAU_QUESTIONS names the file to write. */
    @Test
    fun writesTheQuestionsWithTheirPassages() {
        val out = File(System.getenv("TIKAU_QUESTIONS") ?: return)
        out.bufferedWriter().use { w ->
            for (set in listOf("tune", "check")) for (f in File("../../tests/data/questions/$set").listFiles()!!.filter { it.extension == "tsv" }.sorted()) {
                val d = Document(File(f.path.removeSuffix("tsv") + "txt").readText())
                for (line in f.readLines()) {
                    val (has, question, pattern) = line.split('\t').let { Triple(it[0], it[1], it.getOrElse(2) { "" }) }
                    val p = d.find(question)
                    w.write("$set${if (Document.doubtful(question, "", p)) "?" else ""}\t$has\t$question\t$pattern\n${p.joinToString("\n\n")}\n%%\n")
                }
            }
        }
    }

    @Test
    fun keepsToTheLimitAndTheOrder() {
        val d = Document(lease.repeat(20))
        for (q in listOf("rent", "What does the tenant pay the landlord?", "xyzzy", "")) {
            val p = d.find(q)
            assertTrue(p.isNotEmpty() && p.sumOf { it.length } <= 1600)
            var at = -1
            for (x in p) at = d.passages.withIndex().first { it.index > at && it.value == x }.index
        }
        assertEquals(d.passages.first(), d.find("xyzzy").first())  // nothing fits: the beginning
        assertEquals(listOf("Short text."), Document("Short text.").find("anything"))
    }

    @Test
    fun losesNothingOfTheText() {
        val texts = listOf(lease, "", "\n\n \n", "one", "x".repeat(5000), "word ".repeat(3000), "\uD83D\uDE00".repeat(1200), "第一条 房东将房屋出租给租客。租金每月三千元。租客每月五日前付款。".repeat(40), "a\r\nb\r\n\r\nc")
        for (t in texts) {
            val p = Document(t).passages
            assertTrue(p.all { it.length <= 581 && it.isNotBlank() })
            assertEquals(t.filterNot { it.isWhitespace() }, p.joinToString("").filterNot { it.isWhitespace() })
            for (x in p) assertTrue(!x.first().isLowSurrogate() && !x.last().isHighSurrogate())
        }
    }

    @Test
    fun worksWithoutSpacesBetweenWordsAndInOtherScripts() {
        val zh = Document(("房东把二楼的房屋出租给租客。" + "房屋有三个房间。".repeat(60) + "\n\n租金每月三千元，每月五日前付款。\n\n" + "楼梯由租客轮流打扫。".repeat(60)))
        assertTrue(zh.find("租金是多少？", maxChars = 600).any { "三千元" in it })
        val hi = Document(("मकान में तीन कमरे हैं। ".repeat(60) + "\n\nकिराया हर महीने आठ हज़ार रुपये है।\n\n" + "सीढ़ियाँ साफ़ रखें। ".repeat(60)))
        assertTrue(hi.find("किराया कितना है?", maxChars = 600).any { "आठ हज़ार" in it })
    }
}
