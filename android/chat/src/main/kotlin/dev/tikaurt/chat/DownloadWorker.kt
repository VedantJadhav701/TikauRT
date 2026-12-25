// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.chat

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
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
        val id = ID + Model.All.indexOf(model)
        try {
            setForeground(ForegroundInfo(id, notification("Getting ${model.name}", 0), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC))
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
                    notifications.notify(id, notification("${model.name}, ${now.lowercase()}: ${it.percent} %", it.percent))
                }
            }
            // The user is waiting for the first model; one that came beside a chat is announced.
            if (Assistant.of(applicationContext).model != model) tell(READY + Model.All.indexOf(model), "${model.name} is ready to chat")
            Result.success()
        } catch (e: TikauException) {
            // Tried again after 30 s, 1 min, 2 min, 4 min.
            if (runAttemptCount < 4) Result.retry() else Result.failure(workDataOf("problem" to e.message))
        }
    }

    private fun tell(id: Int, text: String) {
        notifications.createNotificationChannel(NotificationChannel("ready", "Models that are ready", NotificationManager.IMPORTANCE_DEFAULT))
        notifications.notify(id, Notification.Builder(applicationContext, "ready").setContentTitle(text).setSmallIcon(R.drawable.ic_mark).setAutoCancel(true)
            .setContentIntent(PendingIntent.getActivity(applicationContext, 1, Intent(applicationContext, LibraryActivity::class.java), PendingIntent.FLAG_IMMUTABLE)).build())
    }

    private fun notification(text: String, percent: Int): Notification {
        notifications.createNotificationChannel(NotificationChannel("model", "Model download", NotificationManager.IMPORTANCE_LOW))
        return Notification.Builder(applicationContext, "model").setContentTitle(text).setProgress(100, percent, false)
            .setContentIntent(AnswerService.open(applicationContext)).setSmallIcon(R.drawable.ic_mark).setOngoing(true).setOnlyAlertOnce(true).build()
    }

    companion object {
        private const val ID = 10  // and the next ones: each model has its own notification
        private const val READY = 110
        // Not "unmetered": Android says that of some mobile networks too.
        private val WIFI = Constraints.Builder().setRequiredNetworkRequest(
            NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET).build(),
            NetworkType.UNMETERED,
        ).build()

        /** Takes "is ready to chat" away: the user is there already, or the model is gone. */
        fun forgetReady(context: Context, model: Model) =
            context.getSystemService(NotificationManager::class.java).cancel(READY + Model.All.indexOf(model))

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
