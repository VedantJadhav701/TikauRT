// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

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
import dev.tikaurt.look.R
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.flow.onStart

/** Lets an answer be finished while the user does something else, for about 3 minutes. The same as in ../sample, where it is explained. */
class AnswerService : Service() {
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (Build.VERSION.SDK_INT >= 34) startForeground(ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SHORT_SERVICE)
        else startForeground(ID, notification())
        running = this
        if (answers == 0) stopSelf()
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int) = stopSelf()

    override fun onDestroy() {
        running = null
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun notification(): Notification {
        getSystemService(NotificationManager::class.java)
            .createNotificationChannel(NotificationChannel("answer", "Answers being written", NotificationManager.IMPORTANCE_LOW))
        return Notification.Builder(this, "answer").setContentTitle("Writing the answer").setContentIntent(open(this))
            .setSmallIcon(R.drawable.ic_mark).setOngoing(true).build()
    }

    companion object {
        private const val ID = 2
        // Both are used on the main thread only.
        private var answers = 0
        private var running: AnswerService? = null

        fun open(context: Context): PendingIntent =
            PendingIntent.getActivity(context, 0, Intent(context, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)

        /** The same answer, with the service running while it is written. Collect it on the main thread. */
        fun around(context: Context, answer: Flow<String>): Flow<String> = answer
            .onStart {
                answers++
                try {
                    context.startForegroundService(Intent(context, AnswerService::class.java))
                } catch (e: IllegalStateException) {
                    // The app is not on the screen: not allowed then. The answer is written without it.
                }
            }
            .onCompletion { if (--answers == 0) running?.stopSelf() }
    }
}
