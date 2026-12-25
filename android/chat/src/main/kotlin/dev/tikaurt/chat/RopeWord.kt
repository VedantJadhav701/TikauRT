// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * टिकाऊ, "tikau", durable. Hindi letters hang from a line at the top; here that line is a rope from one side of the screen to the other.
 * It is cut once, the letters fall, and it is tied again with a knot: what the app does with an answer. The rope can be pulled with a
 * finger, and a tap cuts it again. Rests when nothing moves.
 */
class RopeWord(context: Context, face: Typeface, ink: Int, knot: Int, private val play: Boolean) : View(context) {
    private class Letter(val text: String, val em: Float) { var x = 0f }

    private enum class State { Whole, Cut, Tying }

    private val letters = listOf(Letter("टि", 0.8175f), Letter("का", 1.129f), Letter("ऊ", 0.8025f))
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { typeface = Typeface.create(face, 700, false); color = ink }
    private val rope = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; color = ink; strokeJoin = Paint.Join.ROUND; strokeCap = Paint.Cap.ROUND }
    private val tie = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = knot }
    private val path = Path()

    // Points of the rope, now and one step before (Verlet integration).
    private val x = FloatArray(N)
    private val y = FloatArray(N)
    private val px = FloatArray(N)
    private val py = FloatArray(N)
    private var em = 0f
    private var y0 = 0f
    private var seg = 0f
    private var cutAt = 0
    private var state = State.Whole
    private var since = 0f       // seconds in this state
    private var apart = 0f       // the ends, when tying began
    private var tied = 1f        // seconds since the knot, for its size; below 0: there is none yet
    private var held = -1
    private var fx = 0f
    private var fy = 0f
    private var moved = false
    private var last = 0L
    private var calm = 0
    private var due = -1f        // seconds until the rope is cut by itself
    private val moving = ValueAnimator.areAnimatorsEnabled()

    init {
        contentDescription = "Tikau, Hindi for durable: a word on a rope that was cut and tied again"
    }

    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) {
        em = w * 0.8f / WORD
        text.textSize = em
        rope.strokeWidth = em * 0.108f
        y0 = em * 0.62f
        seg = (w + 2 * em * 0.2f) / (N - 1)
        var at = (w - em * WORD) / 2
        for ((i, l) in letters.withIndex()) {
            l.x = at
            at += l.em * em
            if (i == 0) {
                // The knot goes here.
                cutAt = node(at + GAP * em / 2).toInt()
                at += GAP * em
            }
        }
        val drop = if (play && moving) em * 0.55f else 0f
        for (i in 0 until N) {
            x[i] = i * seg - em * 0.2f
            y[i] = y0 - drop * min(1f, min(i, N - 1 - i) / 6f)
            px[i] = x[i]
            py[i] = y[i]
        }
        if (play && moving) { due = 1.1f; tied = Float.NEGATIVE_INFINITY }
        repeat(if (play && moving) 0 else 400) { step() }
        wake()
    }

    private fun node(x: Float) = ((x + em * 0.2f) / seg).coerceIn(0f, N - 1.001f)

    private fun cut() {
        if (state != State.Whole || !moving) return
        state = State.Cut
        since = 0f
        performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        // The tension goes: both ends jump away.
        for (i in 0..5) {
            px[cutAt - i] = x[cutAt - i] + em * 0.01f * (6 - i) / 6
            px[cutAt + 1 + i] = x[cutAt + 1 + i] - em * 0.01f * (6 - i) / 6
        }
        wake()
    }

    private fun step() {
        val g = em * 16f * DT * DT
        for (i in 1 until N - 1) {
            val vx = (x[i] - px[i]) * 0.9965f
            val vy = (y[i] - py[i]) * 0.9965f
            px[i] = x[i]
            py[i] = y[i]
            x[i] += vx
            y[i] += vy + g
        }
        since += DT
        if (due > 0) { due -= DT; if (due <= 0) cut() }
        if (state == State.Cut && since > 0.42f) {
            state = State.Tying
            since = 0f
            apart = hypot(x[cutAt + 1] - x[cutAt], y[cutAt + 1] - y[cutAt])
        }
        if (state == State.Tying && since > 0.5f) {
            state = State.Whole
            tied = 0f
            performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        }
        tied += DT
        repeat(40) {
            for (i in 0 until N - 1) {
                if (i != cutAt || state == State.Whole) pull(i, i + 1, seg * 1.003f)
                else if (state == State.Tying) { val t = since / 0.5f; pull(i, i + 1, seg + (apart - seg) * (1 - t * t * (3 - 2 * t))) }
            }
            if (held > 0) { x[held] = fx; y[held] = fy }
        }
    }

    private fun pull(a: Int, b: Int, length: Float) {
        val dx = x[b] - x[a]
        val dy = y[b] - y[a]
        val d = max(0.001f, hypot(dx, dy))
        if (d < length) return  // a rope does not push
        val fixedA = a == 0
        val fixedB = b == N - 1
        val k = (d - length) / d * if (fixedA || fixedB) 1f else 0.5f
        if (!fixedA) { x[a] += dx * k; y[a] += dy * k }
        if (!fixedB) { x[b] -= dx * k; y[b] -= dy * k }
    }

    private fun wake() {
        calm = 0
        last = 0
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val now = System.nanoTime()
        if (moving && calm < 30) {
            if (last != 0L) repeat(min(12, ((now - last) / 1e9f / DT + 0.5f).toInt())) { step() }
            last = now
            var speed = 0f
            for (i in 1 until N - 1) speed = max(speed, abs(x[i] - px[i]) + abs(y[i] - py[i]))
            calm = if (speed < em * 0.0002f && state == State.Whole && due <= 0 && held < 0 && (tied > 1 || tied < 0)) calm + 1 else 0
            postInvalidateOnAnimation()
        }
        val whole = state == State.Whole
        path.rewind()
        for (i in 0 until N) if (i == 0 || i == cutAt + 1 && !whole) path.moveTo(x[i], y[i]) else path.lineTo(x[i], y[i])
        c.drawPath(path, rope)
        for (l in letters) {
            // Hangs from the rope between its two sides. Its own line lies on the rope.
            val a = node(l.x)
            val b = node(l.x + l.em * em)
            val ax = at(x, a); val ay = at(y, a)
            c.save()
            c.translate(ax, ay)
            c.rotate(Math.toDegrees(atan2(at(y, b) - ay, at(x, b) - ax).toDouble()).toFloat())
            c.drawText(l.text, 0f, em * 0.5875f, text)
            c.restore()
        }
        if (whole && tied > 0) {
            val k = min(1f, tied / 0.34f)
            val s = 1 + 2.2f * (k - 1) * (k - 1) * (k - 1) + 1.2f * (k - 1) * (k - 1)  // a little too large, then right
            val r = em * 0.135f * s
            val cx = (x[cutAt] + x[cutAt + 1]) / 2
            val cy = (y[cutAt] + y[cutAt + 1]) / 2
            c.drawCircle(cx, cy, r, tie)
        }
    }

    private fun at(v: FloatArray, f: Float): Float {
        val i = f.toInt()
        return v[i] + (v[i + 1] - v[i]) * (f - i)
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val i = (1 until N - 1).minBy { hypot(x[it] - e.x, y[it] - e.y) }
                if (hypot(x[i] - e.x, y[i] - e.y) > em * 0.9f) return false
                parent.requestDisallowInterceptTouchEvent(true)
                held = i
                fx = x[i]
                fy = y[i]
                moved = false
                wake()
            }
            MotionEvent.ACTION_MOVE -> if (held > 0) {
                if (hypot(e.x - fx, e.y - fy) > em * 0.1f) moved = true
                if (moved) { fx = e.x; fy = min(e.y, height * 1f) }
            }
            MotionEvent.ACTION_UP -> { held = -1; if (!moved) performClick() }
            MotionEvent.ACTION_CANCEL -> held = -1
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        cut()
        return true
    }

    private companion object {
        const val N = 34
        const val DT = 1 / 240f
        const val GAP = 0.42f                                  // for the knot, in em
        const val WORD = 0.8175f + 1.129f + 0.8025f + GAP
    }
}
