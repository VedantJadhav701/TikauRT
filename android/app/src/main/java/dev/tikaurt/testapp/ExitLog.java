// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.testapp;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Build;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * How earlier runs of this app ended, from Android's own record (ApplicationExitInfo, Android 11+): low-memory
 * kill, crash, ANR, killed by the user... Each new record is appended once to exit_log.csv in the app's files
 * directory, with what the app said it was doing at the time ({@link #setState}).
 */
final class ExitLog {
    static final String FILE = "exit_log.csv";
    private static final String PREFS = "exitlog", LAST = "last_ts";

    private ExitLog() {}

    static String reasonName(int r) {
        switch (r) {
            case ApplicationExitInfo.REASON_LOW_MEMORY: return "LOW_MEMORY";
            case ApplicationExitInfo.REASON_CRASH: return "CRASH";
            case ApplicationExitInfo.REASON_CRASH_NATIVE: return "CRASH_NATIVE";
            case ApplicationExitInfo.REASON_ANR: return "ANR";
            case ApplicationExitInfo.REASON_EXIT_SELF: return "EXIT_SELF";
            case ApplicationExitInfo.REASON_SIGNALED: return "SIGNALED";
            case ApplicationExitInfo.REASON_USER_REQUESTED: return "USER_REQUESTED";
            case ApplicationExitInfo.REASON_USER_STOPPED: return "USER_STOPPED";
            case ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE: return "EXCESSIVE_RESOURCE_USAGE";
            case ApplicationExitInfo.REASON_FREEZER: return "FREEZER";
            case ApplicationExitInfo.REASON_DEPENDENCY_DIED: return "DEPENDENCY_DIED";
            case ApplicationExitInfo.REASON_INITIALIZATION_FAILURE: return "INITIALIZATION_FAILURE";
            case ApplicationExitInfo.REASON_PERMISSION_CHANGE: return "PERMISSION_CHANGE";
            case 15: return "PACKAGE_STATE_CHANGE";  // REASON_PACKAGE_STATE_CHANGE (API 34)
            case 16: return "PACKAGE_UPDATED";       // REASON_PACKAGE_UPDATED (API 34)
            case ApplicationExitInfo.REASON_OTHER: return "OTHER";
            default: return "UNKNOWN(" + r + ")";
        }
    }

    /** Appends exits not logged before; returns human-readable lines for them (newest first). */
    static List<String> collect(Context ctx, File dir) {
        List<String> lines = new ArrayList<>();
        if (Build.VERSION.SDK_INT < 30) return lines;
        ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        List<ApplicationExitInfo> infos = am.getHistoricalProcessExitReasons(ctx.getPackageName(), 0, 32);
        SharedPreferences prefs = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        long last = prefs.getLong(LAST, 0), newest = last;
        File f = new File(dir, FILE);
        boolean header = !f.exists();
        SimpleDateFormat fmt = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US);
        try (FileWriter w = new FileWriter(f, true)) {
            if (header) w.write("time,reason,status,importance,pss_kb,rss_kb,state,description\n");
            for (int i = infos.size() - 1; i >= 0; i--) {  // oldest first, so the file stays in time order
                ApplicationExitInfo e = infos.get(i);
                if (e.getTimestamp() <= last || !ctx.getPackageName().equals(e.getProcessName())) continue;  // not HogService's
                newest = Math.max(newest, e.getTimestamp());
                String state = e.getProcessStateSummary() == null ? "" : new String(e.getProcessStateSummary());
                String desc = e.getDescription() == null ? "" : e.getDescription().replace(',', ';').replace('\n', ' ');
                String when = fmt.format(new Date(e.getTimestamp()));
                w.write(when + "," + reasonName(e.getReason()) + "," + e.getStatus() + "," + e.getImportance() + ","
                        + e.getPss() + "," + e.getRss() + "," + state.replace(',', ';') + "," + desc + "\n");
                lines.add(0, when + "  " + reasonName(e.getReason()) + "  (importance " + e.getImportance()
                        + ", rss " + e.getRss() / 1024 + " MB" + (state.isEmpty() ? "" : ", was: " + state) + ")");
            }
        } catch (IOException ignored) {
        }
        prefs.edit().putLong(LAST, newest).apply();
        return lines;
    }

    /** The last n exits from exit_log.csv, newest first, for the screen: {how it ended, when and what it was doing}. */
    static List<String[]> recent(File dir, int n) {
        List<String[]> out = new ArrayList<>();
        try {
            List<String> all = java.nio.file.Files.readAllLines(new File(dir, FILE).toPath());
            for (int i = all.size() - 1; i > 0 && out.size() < n; i--) {
                String[] c = all.get(i).split(",", 8);
                if (c.length > 6) out.add(new String[] {inWords(c[1]), c[0].substring(0, 16) + (c[6].isEmpty() ? "" : ", " + plain(c[6]))});
            }
        } catch (IOException | java.io.UncheckedIOException ignored) {  // no exits yet
        }
        return out;
    }

    /** The state with the model's short name instead of its file name. */
    private static String plain(String state) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("\\S+\\.gguf").matcher(state);
        return m.find() ? state.replace(m.group(), MainActivity.shortName(m.group())) : state;
    }

    private static String inWords(String reason) {
        switch (reason) {
            case "LOW_MEMORY": return "Closed by Android, the phone was short of memory";
            case "CRASH": case "CRASH_NATIVE": return "Crashed";
            case "ANR": return "Closed by Android, the app did not respond";
            case "SIGNALED": return "Killed by a signal";
            case "USER_REQUESTED": case "USER_STOPPED": return "Closed by you, or by a test";
            case "EXIT_SELF": return "Closed itself";
            case "PACKAGE_UPDATED": case "PACKAGE_STATE_CHANGE": return "Closed for an update";
            default: return "Closed by Android (" + reason + ")";
        }
    }

    /** Recorded by Android with this process and handed back in its ApplicationExitInfo if it dies. */
    static void setState(Context ctx, String state) {
        if (Build.VERSION.SDK_INT < 30) return;
        ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        byte[] b = state.getBytes();
        if (b.length > 128) b = java.util.Arrays.copyOf(b, 128);  // the platform keeps at most 128 bytes
        try {
            am.setProcessStateSummary(b);
        } catch (RuntimeException ignored) {
        }
    }
}
