// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.animation.ValueAnimator
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.os.SystemClock
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.style.CharacterStyle
import android.text.style.UpdateAppearance
import android.view.HapticFeedbackConstants
import android.widget.TextView
import dev.tikaurt.look.Ui
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.sin

/**
 * An answer with its thread on the left. The thread swings while the model reads the question and grows with the text; new words fade in.
 * Where the app was closed, the thread is cut, and tied with a knot when the answer goes on. Draws at most 30 times a second and only
 * while something changes, since the model needs the phone's cores.
 */
class ThreadAnswer(private val u: Ui) : TextView(u.a) {
    /** Being written now. */
    var writing = false
        set(on) { field = on; invalidate() }

    private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeCap = Paint.Cap.ROUND; strokeWidth = u.dp(2.5f).toFloat(); strokeJoin = Paint.Join.ROUND }
    private val path = Path()
    private val moving = ValueAnimator.areAnimatorsEnabled()
    private var knotAt = -1
    private var tieFrom = 0L                     // when the knot began to be tied; 0: long ago
    private var buzzed = true
    private var swing = 0f                       // how far the thread swings, in px
    private var tip = 0f                         // how far down it reaches
    private var last = 0L
    private var length = 0
    private val young = ArrayDeque<Triple<Int, Int, Long>>()  // characters that are fading in: from, to, since

    private class Fade(val since: Long) : CharacterStyle(), UpdateAppearance {
        override fun updateDrawState(t: TextPaint) {
            t.alpha = (t.alpha * min(1f, (SystemClock.uptimeMillis() - since) / FADE)).toInt()
        }
    }

    init {
        u.style(this, 17f, u.ink, Ui.REGULAR)
        setLineSpacing(0f, 1.22f)
        setPadding(u.dp(22f), 0, 0, 0)
    }

    /** [knot]: character of [text] where the answer went on, or -1. [fade]: what is new fades in. */
    fun show(text: CharSequence, knot: Int, fade: Boolean) {
        val now = SystemClock.uptimeMillis()
        if (fade && moving && text.length > length) young.addLast(Triple(length, text.length, now))
        length = text.length
        while (young.isNotEmpty() && now - young.first().third > FADE) young.removeFirst()
        knotAt = knot
        val s = SpannableStringBuilder(text)
        for ((from, to, since) in young) if (from < s.length) s.setSpan(Fade(since), from, min(to, s.length), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        this.text = s
    }

    /** Ties the knot, for the user to see. [since]: when that began; a view that takes the place of another one goes on where it was. */
    fun tie(since: Long) {
        if (!moving || since == tieFrom || SystemClock.uptimeMillis() - since >= TIE) return
        tieFrom = since
        buzzed = false
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val now = SystemClock.uptimeMillis()
        val dt = if (last == 0L) 33L else min(100L, now - last)
        last = now
        val waiting = writing && length == 0
        val x = u.dp(6f).toFloat()
        val top = u.dp(5f).toFloat()
        val end = height - u.dp(5f).toFloat()
        swing = if (!moving) 0f else if (waiting) min(u.dp(3.6f).toFloat(), swing + u.dp(0.4f)) else swing * exp(-dt / 220f)
        tip = if (writing && moving && tip > 0 && tip < end) min(end, tip + (end - tip) * (1 - exp(-dt / 110f)) + 0.5f) else end

        val tying = if (tieFrom == 0L) 1f else min(1f, (now - tieFrom) / TIE)
        val l = layout
        p.color = u.accent
        if (knotAt >= 0 && l != null && length > 0) {
            val row = l.getLineForOffset(min(knotAt, length))
            val y = totalPaddingTop + (l.getLineTop(row) + l.getLineBottom(row)) / 2f
            // First the two ends swing apart, then they are pulled together.
            val pull = ((tying - 0.4f) / 0.35f).coerceIn(0f, 1f)
            val loose = 1 - pull * pull * (3 - 2 * pull)
            val gap = u.dp(9f) + u.dp(9f) * loose
            val off = u.dp(6f) * loose * sin(tying * 16f)
            line(c, x, top, y - gap, off, 0f)
            if (tip > y + gap) line(c, x, y + gap, tip, -off, swing)
            val k = ((tying - 0.7f) / 0.3f).coerceIn(0f, 1f)
            if (k > 0) {
                if (!buzzed) { buzzed = true; performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY) }
                val s = 1 + 2.2f * (k - 1) * (k - 1) * (k - 1) + 1.2f * (k - 1) * (k - 1)
                p.color = u.knot
                c.drawCircle(x, y, u.dp(4.5f) * s, p)
                if (k < 1) {
                    p.style = Paint.Style.STROKE
                    p.alpha = (200 * (1 - k)).toInt()
                    c.drawCircle(x, y, u.dp(5f) + u.dp(14f) * k, p)
                    p.style = Paint.Style.FILL
                    p.alpha = 255
                }
            }
        } else {
            line(c, x, top, tip, 0f, swing)
        }
        super.onDraw(c)
        val busy = moving && (waiting || swing > 0.4f || tip < end - 1 || tying < 1 || young.isNotEmpty() && now - young.last().third < FADE)
        if (busy) postInvalidateDelayed(if (tying < 1) 8 else 33) else last = 0
    }

    /** From a to b. [bend]: how far its free end is off, [wave]: how far it swings in the middle. */
    private fun line(c: Canvas, x: Float, a: Float, b: Float, bend: Float, wave: Float) {
        if (b <= a) return
        if (wave < 0.4f && bend == 0f) return c.drawLine(x, a, x, b, p)
        val t = SystemClock.uptimeMillis() / 1000f
        path.rewind()
        path.moveTo(x + if (bend < 0) bend else 0f, a)
        for (i in 1..16) {
            val f = i / 16f
            path.lineTo(x + wave * sin(f * 3.14159f) * sin(f * 7f - t * 9f) * 1.4f + (if (bend < 0) bend * (1 - f) * (1 - f) else bend * f * f), a + (b - a) * f)
        }
        p.style = Paint.Style.STROKE
        c.drawPath(path, p)
        p.style = Paint.Style.FILL
    }

    private companion object {
        const val FADE = 260f
        const val TIE = 1300f
    }
}
