// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.Manifest
import android.app.Activity
import android.app.ActivityManager
import android.app.Dialog
import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.Build
import android.view.Gravity
import android.view.View
import android.view.WindowInsetsController
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import dev.tikaurt.look.Ui

/** What the screens of the app have in common. */
class Kit(private val a: Activity) {
    val u = Ui(a, a.resources.getFont(R.font.anek))
    val dye = a.getColor(R.color.dye)

    /** The view that fills the screen, clear of the system bars. */
    fun root(): FrameLayout {
        val root = FrameLayout(a)
        root.setBackgroundColor(u.ground)
        Ui.insets(root)
        if (Build.VERSION.SDK_INT >= 30) {
            a.window.setDecorFitsSystemWindows(false)
            val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            val on = a.resources.getBoolean(dev.tikaurt.look.R.bool.light_bars)
            a.window.decorView.post { a.window.insetsController?.setSystemBarsAppearance(if (on) light else 0, light) }
        }
        a.window.decorView.setBackgroundColor(u.ground)
        return root
    }

    fun button(s: String, fill: Int, ink: Int, act: () -> Unit): TextView =
        u.button(s, true) { act() }.apply { background = u.touch(u.round(fill, 26f), 26f, ink); setTextColor(ink); textSize = 17f; minHeight = u.dp(54f) }.pressable()

    /** From the bottom of the screen; scrolls when it is higher than that. */
    fun sheet(content: View): Dialog = u.sheet(ScrollView(a).apply { addView(content); isVerticalScrollBarEnabled = false })

    fun question(title: String, about: String, yes: String, onYes: () -> Unit, no: String, onNo: () -> Unit = {}) {
        val page = u.box(LinearLayout.VERTICAL)
        val sheet = sheet(page)
        page.addView(u.text(title, 24f, u.ink, Ui.BOLD))
        page.addView(u.text(about, 17f, u.ink2, Ui.REGULAR), u.wide(4f, 20f))
        page.addView(button(yes, dye, WHITE) { sheet.dismiss(); onYes() }, u.wide(0f, 10f))
        page.addView(button(no, u.wash, u.accent) { sheet.dismiss(); onNo() }, u.wide(0f, 0f))
        sheet.show()
    }

    /** A line to tap, below a thin rule. */
    fun line(page: LinearLayout, s: String, act: () -> Unit) {
        page.addView(u.rule())
        page.addView(u.text(s, 16f, u.accent, Ui.MEDIUM).apply {
            gravity = Gravity.CENTER_VERTICAL
            minHeight = u.dp(52f)
            background = u.touch(null, 8f, u.accent)
            setOnClickListener { act() }
        }, u.wide(0f, 0f))
    }

    fun web(address: String) {
        try {
            a.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(address)))
        } catch (e: ActivityNotFoundException) {
            Toast.makeText(a, address, Toast.LENGTH_LONG).show()
        }
    }

    /** Asks what has to be asked before [m] is downloaded; then [go], with whether mobile data may be used. */
    fun beforeDownload(m: Model, go: (Boolean) -> Unit) {
        // Without the permission the download works too, only the notification is missing.
        if (Build.VERSION.SDK_INT >= 33) a.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        val net = a.getSystemService(ConnectivityManager::class.java)
        val mobile = net.getNetworkCapabilities(net.activeNetwork)?.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) == true
        if (!mobile && !net.isActiveNetworkMetered) return go(false)
        val part = m.file(a).unfinished
        val what = if (part > 0) "${Model.size(m.info.bytes - part)} are still missing. Downloading them" else "The model has ${m.size}. Downloading it"
        question("No Wi-Fi", "$what over mobile data may cost money.", "Wait for Wi-Fi", { go(false) }, "Use mobile data") { go(true) }
    }

    /** All about one model, and what can be done with it. [onStop] is there while it is downloading. */
    fun details(m: Model, has: Boolean, part: Long, inUse: Boolean, onStop: (() -> Unit)?, onGet: () -> Unit, onChat: () -> Unit, onDelete: () -> Unit) {
        val page = u.box(LinearLayout.VERTICAL)
        val sheet = sheet(page)
        page.addView(u.text(m.name, 24f, u.ink, Ui.BOLD))
        page.addView(u.text(m.about, 17f, u.ink2, Ui.REGULAR), u.wide(2f, 14f))
        fun fact(what: String, value: String, act: (() -> Unit)? = null) {
            page.addView(u.rule())
            val row = u.box(LinearLayout.HORIZONTAL)
            row.minimumHeight = u.dp(48f)
            row.addView(u.text(what, 16f, u.ink2, Ui.REGULAR), Ui.size(Ui.WRAP, Ui.WRAP, 0f).apply { rightMargin = u.dp(16f) })
            row.addView(u.text(value, 16f, if (act == null) u.ink else u.accent, Ui.MEDIUM).apply { gravity = Gravity.END }, Ui.size(0, Ui.WRAP, 1f))
            if (act != null) {
                row.background = u.touch(null, 8f, u.accent)
                row.setOnClickListener { act() }
            }
            page.addView(row, u.wide(0f, 0f))
        }
        fact("Made by", m.info.maker)
        fact("Size", m.size)
        fact("Name for developers", m.info.name)
        fact("Licence", m.info.licence) { web(m.info.licenceUrl) }
        val notes = ArrayList<String>()
        if (!has && !m.info.openLicence) notes += "This model has rules of its own. By downloading it you accept its licence, the ${m.info.licence}."
        val memory = ActivityManager.MemoryInfo().also { a.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }.totalMem
        if (m.info.bytes > memory * 3 / 10) notes += "It is big for the memory of this phone and may be very slow here."
        if (notes.isNotEmpty()) page.addView(u.text(notes.joinToString("\n\n"), 15f, u.ink2, Ui.REGULAR), u.wide(8f, 0f))
        if (onStop != null) page.addView(button("Stop the download", u.wash, u.accent) { sheet.dismiss(); onStop() }, u.wide(18f, 0f))
        else page.addView(button(if (inUse) "Go to the chat" else if (has) "Chat with it" else if (part > 0) "Go on downloading" else "Download ${m.size}", dye, WHITE) {
            sheet.dismiss()
            if (has) onChat() else onGet()
        }, u.wide(18f, 0f))
        if (has) page.addView(button("Delete it", u.wash, u.accent) {
            sheet.dismiss()
            question("Delete ${m.name}?", "Frees ${m.size}. The chat stays, and is there again when you download the model again.", "Delete the model", onDelete, "Keep it")
        }, u.wide(10f, 0f))
        if (part > 0 && onStop == null) page.addView(button("Delete the unfinished ${Model.size(part)}", u.wash, u.accent) { sheet.dismiss(); onDelete() }, u.wide(10f, 0f))
        sheet.show()
    }

    companion object { const val WHITE = 0xFFFFFFFF.toInt() }
}
