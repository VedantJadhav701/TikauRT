// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.await
import androidx.work.workDataOf
import dev.tikaurt.ModelDownload
import dev.tikaurt.TikauException
import dev.tikaurt.look.R
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

/** Gets a model while the user does something else. If Android stops it, it is started again and goes on where it was. As in ../sample. */
class DownloadWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {
    private val notifications = context.getSystemService(NotificationManager::class.java)

    override suspend fun doWork(): Result {
        val model = Model.of(inputData.getString("model")) ?: return Result.failure()
        val file = model.file(applicationContext)
        if (file.ready) return Result.success()
        try {
            setForeground(ForegroundInfo(ID, notification("Getting ${model.name}", 0), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC))
        } catch (e: IllegalStateException) {
            // Started again while the app is in the background: not allowed. The work then goes on in pieces of some minutes.
        }
        var shown = ""
        return try {
            file.start().collect {
                val now = when (it.step) {
                    ModelDownload.Progress.Step.Downloading -> "Downloading"
                    ModelDownload.Progress.Step.Checking -> "Checking the file"
                    ModelDownload.Progress.Step.Converting -> "Preparing it for this phone"
                }
                if (now + it.percent != shown) {
                    shown = now + it.percent
                    setProgress(workDataOf("step" to now, "percent" to it.percent))
                    notifications.notify(ID, notification("$now: ${it.percent} %", it.percent))
                }
            }
            Result.success()
        } catch (e: TikauException) {
            // Tried again after 30 s, 1 min, 2 min, 4 min.
            if (runAttemptCount < 4) Result.retry() else Result.failure(workDataOf("problem" to e.message))
        }
    }

    private fun notification(text: String, percent: Int): Notification {
        notifications.createNotificationChannel(NotificationChannel("model", "Model download", NotificationManager.IMPORTANCE_LOW))
        return Notification.Builder(applicationContext, "model").setContentTitle(text).setProgress(100, percent, false)
            .setContentIntent(AnswerService.open(applicationContext)).setSmallIcon(R.drawable.ic_mark).setOngoing(true).setOnlyAlertOnce(true).build()
    }

    companion object {
        private const val ID = 1
        // Not "unmetered": Android says that of some mobile networks too.
        private val WIFI = Constraints.Builder().setRequiredNetworkRequest(
            NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET).build(),
            NetworkType.UNMETERED,
        ).build()

        /** Starts it, or changes on which networks it may run. */
        suspend fun start(context: Context, model: Model, mobileData: Boolean) {
            val work = OneTimeWorkRequestBuilder<DownloadWorker>()
                .setInputData(workDataOf("model" to model.key))
                .setConstraints(if (mobileData) Constraints(NetworkType.CONNECTED) else WIFI)
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(model.key, ExistingWorkPolicy.REPLACE, work).await()
        }

        suspend fun stop(context: Context, model: Model) {
            WorkManager.getInstance(context).cancelUniqueWork(model.key).await()
        }

        /** The last start of this download; null if there was none. */
        fun state(context: Context, model: Model): Flow<WorkInfo?> =
            WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(model.key).map { it.firstOrNull() }
    }
}
