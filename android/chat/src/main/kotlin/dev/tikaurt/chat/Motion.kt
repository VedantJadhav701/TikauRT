// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.animation.AnimatorSet
import android.animation.ObjectAnimator
import android.animation.StateListAnimator
import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.os.SystemClock
import android.view.View
import android.view.animation.PathInterpolator
import dev.tikaurt.look.Ui
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.min

/** Gets a little smaller while it is pressed. */
fun <T : View> T.pressable(): T {
    fun to(s: Float, ms: Long) = AnimatorSet().apply {
        playTogether(ObjectAnimator.ofFloat(this@pressable, View.SCALE_X, s), ObjectAnimator.ofFloat(this@pressable, View.SCALE_Y, s))
        duration = ms
    }
    stateListAnimator = StateListAnimator().apply {
        addState(intArrayOf(android.R.attr.state_pressed), to(0.96f, 80))
        addState(intArrayOf(), to(1f, 220).apply { interpolator = BACK })
    }
    return this
}

/** Goes a little too far and comes back. */
val BACK = PathInterpolator(0.3f, 1.6f, 0.5f, 1f)

/**
 * Lets views come in once. The screen is built anew whenever something changes; a view that is still coming in goes on where its
 * predecessor was.
 */
class Entrances {
    private val since = HashMap<String, Long>()

    /** [dx], [dy]: from where, in px. */
    fun enter(v: View, key: String, dx: Float, dy: Float, wait: Long = 0) {
        if (!ValueAnimator.areAnimatorsEnabled()) return
        val age = SystemClock.uptimeMillis() - since.getOrPut(key) { SystemClock.uptimeMillis() } - wait
        if (age >= MS) return
        ValueAnimator.ofFloat(0f, 1f).apply {
            duration = MS
            interpolator = PathInterpolator(0.2f, 1.25f, 0.4f, 1f)
            addUpdateListener {
                val t = it.animatedValue as Float
                v.translationX = dx * (1 - t)
                v.translationY = dy * (1 - t)
                v.alpha = min(1f, it.animatedFraction * 2.5f)
            }
            v.alpha = 0f
            if (age < 0) startDelay = -age
            start()
            if (age > 0) currentPlayTime = age
        }
    }

    fun forget(key: String) { since.remove(key) }

    private companion object { const val MS = 420L }
}

/** The download as a cloth that is woven, row by row, with the mark of TikauRT in it. */
class Weave(context: Context, private val threadA: Int, private val threadB: Int, private val warp: Int, private val ink: Int, private val knot: Int) : View(context) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private var shown = -1f
    private var target = 0f
    private var last = 0L

    /** 0 to 1. */
    fun progress(f: Float) {
        target = f
        if (shown < 0 || f < shown - 0.02f || !ValueAnimator.areAnimatorsEnabled()) shown = f
        last = 0
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val now = SystemClock.uptimeMillis()
        if (last != 0L) shown += (target - shown) * (1 - exp(-(now - last) / 350f))
        last = now
        val w = width.toFloat() / COLS
        val h = height.toFloat() / ROWS
        p.color = warp
        for (k in 0 until COLS) c.drawRect((k + 0.32f) * w, 0f, (k + 0.68f) * w, height.toFloat(), p)
        val done = shown * COLS * ROWS
        val full = done.toInt()
        for (n in 0..min(full, COLS * ROWS - 1)) {
            val part = if (n < full) 1f else done - full
            if (part <= 0.02f) break
            val row = ROWS - 1 - n / COLS                              // from the bottom up, there and back
            val col = (n % COLS).let { if (row % 2 == 0) it else COLS - 1 - it }
            val dy = row - KNOT
            val mark = when {
                hypot((col - MID).toFloat(), dy * h / w) < 2.1f -> knot
                row in 3..4 && abs(col - MID) <= 5 || (row in 5..KNOT - 3 || row in KNOT + 3..KNOT + 5) && col == MID -> ink
                else -> 0
            }
            val over = (row + col) % 2 == 0
            p.color = if (mark != 0) mark else if (over) threadA else threadB
            val x = col * w
            val y = row * h
            if (over || mark != 0) c.drawRoundRect(x + w * 0.02f, y + h * 0.16f, x + w * (0.02f + 0.96f * part), y + h * 0.84f, h * 0.3f, h * 0.3f, p)
            else c.drawRoundRect(x + w * 0.2f, y + h * 0.02f, x + w * 0.8f, y + h * (0.02f + 0.96f * part), w * 0.3f, w * 0.3f, p)
        }
        if (abs(target - shown) > 0.0005f) postInvalidateOnAnimation() else last = 0
    }

    private companion object {
        const val COLS = 27
        const val ROWS = 19
        const val MID = 13
        const val KNOT = 10
    }
}

/** Sends the question or stops the answer: the arrow turns into the square. */
class SendButton(private val u: Ui, private val dye: Int) : View(u.a) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeWidth = u.dp(2.4f).toFloat(); strokeCap = Paint.Cap.ROUND }
    private var stop = 0f
    private var on = 0f
    private var a: ValueAnimator? = null
    private var toStop = false
    private var toOn = false

    fun set(canPress: Boolean, stops: Boolean) {
        contentDescription = if (stops) "Stop the answer" else "Send the question"
        tooltipText = contentDescription
        isEnabled = canPress
        if (canPress == toOn && stops == toStop) return
        toOn = canPress
        toStop = stops
        a?.cancel()
        val s0 = stop
        val o0 = on
        a = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 260
            interpolator = PathInterpolator(0.3f, 0f, 0.2f, 1f)
            addUpdateListener {
                val t = it.animatedValue as Float
                stop = s0 + ((if (toStop) 1f else 0f) - s0) * t
                on = o0 + ((if (toOn) 1f else 0f) - o0) * t
                invalidate()
            }
            start()
        }
    }

    override fun onDraw(c: Canvas) {
        val x = width / 2f
        val y = height / 2f
        val r = min(x, y) - u.dp(1f)
        p.color = mix(u.line, dye, on)
        c.drawCircle(x, y, r * (0.9f + 0.1f * on), p)
        p.color = mix(u.ink2, 0xFFFFFFFF.toInt(), on)
        val arrow = 1 - stop
        c.save()
        c.translate(x, y)
        c.rotate(90 * stop)
        if (arrow > 0.02f) {
            val h = u.dp(7f) * arrow
            c.drawLine(0f, h, 0f, -h, p)
            c.drawLine(0f, -h, -h * 0.85f, -h * 0.15f, p)
            c.drawLine(0f, -h, h * 0.85f, -h * 0.15f, p)
        }
        if (stop > 0.02f) {
            val h = u.dp(5.5f) * stop
            c.drawRoundRect(-h, -h, h, h, u.dp(2f).toFloat(), u.dp(2f).toFloat(), p)
        }
        c.restore()
    }

    private fun mix(a: Int, b: Int, t: Float): Int {
        fun ch(s: Int) = ((a ushr s and 255) + ((b ushr s and 255) - (a ushr s and 255)) * t).toInt() shl s
        return ch(24) or ch(16) or ch(8) or ch(0)
    }
}

/** A download as a thread that grows from left to right, with the knot at its end. */
class ThreadBar(context: Context, private val thread: Int, private val rest: Int, private val knot: Int, private val dp: Float) : View(context) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeCap = Paint.Cap.ROUND }
    private var shown = -1f
    private var target = 0f
    private var last = 0L

    /** 0 to 1. */
    fun progress(f: Float) {
        target = f
        if (shown < 0 || f < shown - 0.02f || !ValueAnimator.areAnimatorsEnabled()) shown = f
        last = 0
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val now = SystemClock.uptimeMillis()
        if (last != 0L) shown += (target - shown) * (1 - exp(-(now - last) / 350f))
        last = now
        val r = 4.5f * dp
        val y = height / 2f
        val x = r + (width - 2 * r) * shown
        p.strokeWidth = dp
        p.color = rest
        c.drawLine(r, y, width - r, y, p)
        p.strokeWidth = 2.5f * dp
        p.color = thread
        c.drawLine(r, y, x, y, p)
        p.color = knot
        c.drawCircle(x, y, r, p)
        if (abs(target - shown) > 0.0005f) postInvalidateOnAnimation() else last = 0
    }
}
