// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.testapp;

import android.app.Service;
import android.content.Intent;
import android.os.IBinder;
import android.os.Process;
import android.os.SystemClock;
import android.util.Log;

/**
 * For the low-memory test only: another app that takes too much memory while ours is on screen. It runs in a process of
 * its own (:hog), as an ordinary background service, so Android knows it and can kill it. tikau_memhog, started from adb
 * shell, does the same from a process that Android's low-memory killer does not know and never kills.
 *   am start -n dev.tikaurt.testapp/.MainActivity --ei hog 12000     (MB at most)
 * 256 MB of random data at a time, down to 400 MB available, then holds it for 10 s. Ends its process after 90 s at the latest.
 */
public class HogService extends Service {
    static {
        System.loadLibrary("tikauhog");
    }

    private static boolean running;

    /** Take this much memory for good, filled with random data (zram cannot shrink it). */
    private static native boolean takeMemory(int mb);

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        final int max = intent == null ? 0 : intent.getIntExtra("mb", 0);
        if (max > 0 && !running) {
            running = true;
            new Thread(() -> {
                final long end = SystemClock.elapsedRealtime() + 90_000;
                int mb = 0;
                String why = "max reached";
                while (mb < max && SystemClock.elapsedRealtime() < end) {
                    long avail = DeviceStats.systemMemory(this)[0];
                    Log.i("tikauhog", "hog " + mb + " MB, available " + avail + " MB");
                    if (avail < 400) { why = "floor"; break; }
                    if (!takeMemory(256)) { why = "no more memory"; break; }
                    mb += 256;
                    SystemClock.sleep(400);
                }
                Log.i("tikauhog", "stop: " + why + " at " + mb + " MB");
                SystemClock.sleep(10_000);
                Process.killProcess(Process.myPid());
            }, "hog").start();
        }
        return START_NOT_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
