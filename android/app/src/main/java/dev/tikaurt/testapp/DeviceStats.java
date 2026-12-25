// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.testapp;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.List;

/** What the app can see of the device's state without special permissions. */
final class DeviceStats {
    private DeviceStats() {}

    static long readLong(String path) {
        try (BufferedReader r = new BufferedReader(new FileReader(path))) {
            return Long.parseLong(r.readLine().trim());
        } catch (Exception e) {
            return -1;
        }
    }

    /** Android's view of system memory: {available MB, low-memory threshold MB, 1 if lowMemory else 0}. */
    static long[] systemMemory(Context ctx) {
        android.app.ActivityManager am = (android.app.ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        android.app.ActivityManager.MemoryInfo mi = new android.app.ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return new long[] {mi.availMem >> 20, mi.threshold >> 20, mi.lowMemory ? 1 : 0};
    }

    /** onTrimMemory level as a name. */
    static String trimLevelName(int level) {
        switch (level) {
            case 5: return "RUNNING_MODERATE";
            case 10: return "RUNNING_LOW";
            case 15: return "RUNNING_CRITICAL";
            case 20: return "UI_HIDDEN";
            case 40: return "BACKGROUND";
            case 60: return "MODERATE";
            case 80: return "COMPLETE";
            default: return "LEVEL_" + level;
        }
    }

    static int cpuCount() {
        return Runtime.getRuntime().availableProcessors();
    }

    /** Current clock of a CPU in kHz, or -1 if the kernel does not expose it to apps. */
    static long cpuKhz(int cpu) {
        return readLong("/sys/devices/system/cpu/cpu" + cpu + "/cpufreq/scaling_cur_freq");
    }

    /** The CPUs with the highest maximum clock (the "big" cores), e.g. {6, 7} on a Dimensity 7020. */
    static int[] bigCores() {
        long best = -1;
        List<Integer> ids = new ArrayList<>();
        for (int c = 0; c < 16; c++) {
            long f = readLong("/sys/devices/system/cpu/cpu" + c + "/cpufreq/cpuinfo_max_freq");
            if (f < 0) continue;
            if (f > best) {
                best = f;
                ids.clear();
            }
            if (f == best) ids.add(c);
        }
        int[] out = new int[ids.size()];
        for (int i = 0; i < out.length; i++) out[i] = ids.get(i);
        return out;
    }

    static final class Battery {
        float tempC = Float.NaN;
        int pct = -1;
        String plugged = "?";
    }

    static Battery battery(Context ctx) {
        Battery b = new Battery();
        Intent i = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (i == null) return b;
        int t = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
        if (t != Integer.MIN_VALUE) b.tempC = t / 10f;
        int level = i.getIntExtra(BatteryManager.EXTRA_LEVEL, -1), scale = i.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
        if (level >= 0 && scale > 0) b.pct = level * 100 / scale;
        int p = i.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1);
        b.plugged = p == 0 ? "no" : p == BatteryManager.BATTERY_PLUGGED_USB ? "usb"
                : p == BatteryManager.BATTERY_PLUGGED_AC ? "ac" : p == BatteryManager.BATTERY_PLUGGED_WIRELESS ? "wireless" : "?";
        return b;
    }

    /** Android's thermal status (0 = none ... 6 = shutdown). */
    static int thermalStatus(Context ctx) {
        PowerManager pm = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        return pm.getCurrentThermalStatus();
    }

    /** Android's forecast of thermal headroom 10 s ahead (1.0 = throttling starts), NaN if unsupported. */
    static float thermalHeadroom(Context ctx) {
        if (Build.VERSION.SDK_INT < 30) return Float.NaN;
        PowerManager pm = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        return pm.getThermalHeadroom(10);
    }
}
