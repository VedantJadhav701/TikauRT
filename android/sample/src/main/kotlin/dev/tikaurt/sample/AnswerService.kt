// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.sample

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.flow.onStart

/**
 * Lets an answer be finished while the user does something else: Android takes the fast cores from an app that has left the screen, and
 * freezes it soon after another one is opened, unless a service like this one runs. It is of the short kind: about 3 minutes and no
 * permission of its own. If that is not enough, nothing is lost: the answer goes on when the app is opened again.
 */
class AnswerService : Service() {
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Also if the answer has ended already: Android wants to see the notification of every service that was started this way.
        if (Build.VERSION.SDK_INT >= 34) startForeground(ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SHORT_SERVICE)
        else startForeground(ID, notification())
        running = this
        if (answers == 0) stopSelf()
        return START_NOT_STICKY
    }

    /** The 3 minutes are over. */
    override fun onTimeout(startId: Int) {
        Log.i("sample", "service: time is up")
        stopSelf()
    }

    override fun onDestroy() {
        running = null
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun notification(): Notification {
        getSystemService(NotificationManager::class.java)
            .createNotificationChannel(NotificationChannel("answer", "Answers being written", NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, SampleActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, "answer").setContentTitle("Writing the answer").setContentIntent(open)
            .setSmallIcon(android.R.drawable.ic_menu_edit).setOngoing(true).build()
    }

    companion object {
        private const val ID = 2
        // Both are used on the main thread only.
        private var answers = 0
        private var running: AnswerService? = null

        /** The same answer, with the service running while it is written. Collect it on the main thread. */
        fun around(context: Context, answer: Flow<String>): Flow<String> = answer
            .onStart {
                answers++
                try {
                    context.startForegroundService(Intent(context, AnswerService::class.java))
                } catch (e: IllegalStateException) {
                    // The app is not on the screen: not allowed then. The answer is written without it.
                    Log.i("sample", "service: not now")
                }
            }
            .onCompletion { if (--answers == 0) running?.stopSelf() }
    }
}
