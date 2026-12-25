// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.sample

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.util.Log
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import dev.tikaurt.TikauException
import dev.tikaurt.ModelDownload
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.mapNotNull

/**
 * Gets the model while the user does something else, with a notification that shows how far it is. If Android stops the work or the app's
 * process, WorkManager starts it again and the download goes on where it was.
 */
class DownloadWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {
    private val notifications = context.getSystemService(NotificationManager::class.java)

    override suspend fun doWork(): Result {
        val model = ModelDownload(applicationContext, inputData.getString("url")!!, inputData.getString("sha256")!!)
        if (model.ready) return Result.success()
        var front = true
        try {
            setForeground(ForegroundInfo(ID, notification("Getting the model", 0), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC))
        } catch (e: IllegalStateException) {
            // Started again while the app is in the background: not allowed. The work then goes on in pieces of some minutes.
            front = false
        }
        Log.i("sample", "background: start, with notification: $front")
        var shown = ""
        return try {
            model.start().collect {
                val now = "${it.step} the model: ${it.percent} %"
                if (now != shown) {
                    shown = now
                    setProgress(workDataOf("text" to now))
                    notifications.notify(ID, notification(now, it.percent))
                }
            }
            Log.i("sample", "background: done")
            Result.success()
        } catch (e: TikauException) {
            Log.i("sample", "background: ${e.message}")
            // Tried again after 30 s, 1 min, 2 min, 4 min.
            if (runAttemptCount < 4) Result.retry() else Result.failure(workDataOf("text" to e.message))
        }
    }

    private fun notification(text: String, percent: Int): Notification {
        notifications.createNotificationChannel(NotificationChannel("model", "Model download", NotificationManager.IMPORTANCE_LOW))
        return Notification.Builder(applicationContext, "model").setContentTitle(text).setProgress(100, percent, false)
            .setSmallIcon(android.R.drawable.stat_sys_download).setOngoing(true).setOnlyAlertOnce(true).build()
    }

    companion object {
        private const val ID = 1

        /** Starts it, or leaves it alone if it is running already. By default only on networks that do not cost per megabyte. */
        fun start(context: Context, url: String, sha256: String, network: NetworkType = NetworkType.UNMETERED) {
            val work = OneTimeWorkRequestBuilder<DownloadWorker>()
                .setInputData(workDataOf("url" to url, "sha256" to sha256))
                .setConstraints(Constraints.Builder().setRequiredNetworkType(network).build())
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(sha256, ExistingWorkPolicy.KEEP, work)
        }

        fun state(context: Context, sha256: String): Flow<WorkInfo> =
            WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(sha256).mapNotNull { it.firstOrNull() }
    }
}
