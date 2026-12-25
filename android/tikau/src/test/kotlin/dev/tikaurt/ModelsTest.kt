// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelsTest {
    @Test
    fun everyModelIsComplete() {
        for (m in Models.all) {
            assertTrue(m.name, m.name.matches(Regex("[a-z0-9.-]+:[0-9.]+[bm]")))
            assertTrue(m.name, m.sha256.matches(Regex("[0-9a-f]{64}")))
            // A commit and not "main": the file at this address stays the one with the checksum.
            assertTrue(m.name, m.url.matches(Regex("https://huggingface\\.co/bartowski/[^/]+/resolve/[0-9a-f]{40}/[^/]+\\.gguf")))
            assertTrue(m.name, m.bytes > 50_000_000)
            assertEquals(m.name, m.openLicence, m.licence.startsWith("Apache"))
        }
        for (unique in listOf(Models.all.map { it.name }, Models.all.map { it.title }, Models.all.map { it.sha256 }, Models.all.map { it.url }))
            assertEquals(unique.size, unique.toSet().size)
    }

    @Test
    fun byName() {
        assertEquals("Qwen 2.5 0.5B", Models["qwen2.5:0.5b"].title)
        assertEquals("llama3.2:1b", Models["Llama3.2:1B"].name)
        assertNull(Models.find("gpt-2"))
        val e = assertThrows(IllegalArgumentException::class.java) { Models["gpt-2"] }
        assertTrue(e.message, "qwen2.5:0.5b" in e.message!!)
    }
}
