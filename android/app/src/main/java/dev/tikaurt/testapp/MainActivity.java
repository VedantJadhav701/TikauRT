// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.testapp;

import android.app.Activity;
import android.app.AlertDialog;
import android.app.Dialog;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.Configuration;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import android.window.OnBackInvokedCallback;
import android.window.OnBackInvokedDispatcher;

import dev.tikaurt.NativeEngine;
import dev.tikaurt.look.Markdown;
import dev.tikaurt.look.R;
import dev.tikaurt.look.Ui;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;

/**
 * TikauRT test app: ask a model on the phone, and run the sustained-load test from the phone itself (no adb process,
 * so it keeps running when the cable is pulled). The chat is the first screen; tests and settings are behind the button at the
 * top right. Models are read from the app's files directory:
 *   adb push model.tikau.gguf /sdcard/Android/data/dev.tikaurt.testapp/files/
 *
 * Scriptable from adb (all extras optional; settings not given take their defaults, not what was chosen on screen):
 *   adb shell am start -n dev.tikaurt.testapp/.MainActivity --es model X.tikau.gguf --ei threads 2 \
 *       --es action sustained --ei minutes 20 --ei delay 60 --ei pp 128 --ei tg 128 [--ez background false] [--ez adapt false] [--ez kv16 false]
 *   adb shell am start -n dev.tikaurt.testapp/.MainActivity --es model X.tikau.gguf --es action generate --es prompt "Hi" [--ez keep true] [--ez chat true]
 *       [--ef temp 0.6 --ef penalty 1.1 --el seed 1]
 * A question from adb is answered on its own unless chat is true, and always with the most likely words unless temp is given;
 * one typed on screen always belongs to the chat.
 * Results: sustained_*.csv, exit_log.csv and app_log.txt in the files directory.
 */
public class MainActivity extends Activity {
    private static final String TAG = "tikau";

    private final Handler ui = new Handler(Looper.getMainLooper());
    // Every engine call runs on this one thread: a handle is single-threaded, and the engine pins the thread that
    // created the session (with the workers) to the chosen cores.
    private final ExecutorService worker = Executors.newSingleThreadExecutor();

    private File dir;
    private long handle;
    private String loadedName = "";
    private enum Mode { IDLE, LOADING, GENERATING, SUSTAINED }
    private volatile Mode mode = Mode.IDLE;
    private volatile boolean stopRequested;

    // Settings. Changes on screen are kept (settings()); values from an adb intent hold until the app is closed.
    private static final int THREADS = 2, LONGEST = 256;  // of an intent
    private static final int LONGEST_ON_SCREEN = 512;
    private static final float TEMPERATURE = 0.6f, PENALTY = 1;  // of "Varied wording"; with top-p 0.9 what Meta gives for Llama 3.2
    private static final String DEFAULT_PROMPT = "What is the capital of France?";
    private String model;  // selected file name, null if there is none
    private List<String> modelNames = Collections.emptyList();
    private int threads = THREADS, maxNew = LONGEST_ON_SCREEN, minutes = 20, delay = 0, ppTokens = 128, tgTokens = 128;
    private boolean varied = true, chatFormat = true, background = true, adapt = true, kv16 = true;
    private String loadedKey = "";  // model and settings of the handle

    private Transcript transcript;
    private Transcript.Entry running;  // the question being answered
    private final StringBuilder live = new StringBuilder();  // its answer so far; written by the worker, guarded by itself
    private volatile boolean drawPending;
    private String info = "", problem;
    private final List<double[]> testRows = Collections.synchronizedList(new ArrayList<>());  // {write, prompt tok/s, s}
    private String testLine = "";
    private int testSeconds;

    // Views, made anew by buildUi().
    private Ui u;
    private FrameLayout root;
    private View settingsPage;
    private LinearLayout messages;
    private static final int NEWEST = 6;
    private int shown = NEWEST;  // entries on screen: every one costs memory, 40 long ones 16 MB and more
    private ScrollView scroll;
    private TextView modelName, state, notice;
    private EditText input;
    private ImageButton send, clear;
    private Ui.Answer runningView;
    private TextView runningNote;
    private LinearLayout testBox;
    private OnBackInvokedCallback back;

    // ------------------------------------------------------------------------------------------------ lifecycle

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        dir = getExternalFilesDir(null);
        SharedPreferences p = settings();
        threads = p.getInt("threads", THREADS);
        maxNew = p.getInt("n", LONGEST_ON_SCREEN);
        chatFormat = p.getBoolean("fmt", true);
        varied = p.getBoolean("varied", true);
        adapt = p.getBoolean("adapt", true);
        kv16 = p.getBoolean("kv16", true);
        model = p.getString("model", null);
        transcript = new Transcript(new File(getNoBackupFilesDir(), "transcript.json"));
        refreshModels();
        for (String l : ExitLog.collect(this, dir)) appLog("previous exit: " + l);
        ExitLog.setState(this, "idle");
        findInterrupted();
        buildUi();
        // Recreated after a kill (saved != null) or reopened from Recents, Android hands us the intent of the first launch
        // again. Acting on it would start that old request over and replace the interrupted answer.
        if (saved == null && (getIntent().getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) handleIntent(getIntent());
    }

    /** The settings chosen on screen. */
    private SharedPreferences settings() {
        return getSharedPreferences("settings", MODE_PRIVATE);
    }

    @Override
    public void onConfigurationChanged(Configuration c) {
        super.onConfigurationChanged(c);
        if (getColor(R.color.ground) != u.ground) {  // light <-> dark; everything shown is kept outside the views
            boolean open = settingsPage != null;
            String draft = input.getText().toString();
            buildUi();
            input.setText(draft);
            if (open) openSettings(mode == Mode.SUSTAINED);
        }
    }

    /** Android's memory warnings (from Android 14 only UI_HIDDEN and BACKGROUND reach apps); logged with our state. */
    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        long[] sys = DeviceStats.systemMemory(this);
        String eng = "";
        if (handle != 0) {
            long[] m = NativeEngine.memory(handle);
            eng = String.format(Locale.US, ", engine anon %d MB file %d MB swap %d MB", m[0] >> 10, m[1] >> 10, m[2] >> 10);
        }
        appLog("onTrimMemory " + DeviceStats.trimLevelName(level) + ": system avail " + sys[0] + " MB (threshold "
                + sys[1] + ", low " + (sys[2] == 1) + ")" + eng + ", mode " + mode);
        // Out of sight and idle: save the session and free its cache, so Android has less reason to kill us. The next
        // generate reads it back. (While generating, the engine saves as it goes.)
        if (level >= TRIM_MEMORY_UI_HIDDEN && mode == Mode.IDLE && handle != 0 && !worker.isShutdown())
            worker.execute(() -> {
                if (handle == 0 || mode != Mode.IDLE) return;
                String before = memoryLine();
                boolean saved = NativeEngine.park(handle);
                appLog("parked (" + (saved ? "session saved" : "no session") + "): " + before + " -> " + memoryLine());
            });
    }

    // The generation in progress, kept so that it can go on after a kill. Cleared when it ends in any other way.
    private SharedPreferences chat() {
        return getSharedPreferences("chat", MODE_PRIVATE);
    }

    /** How to choose the words; a continued answer needs the values it was started with. */
    private static final class Choice {
        final float temp, penalty;
        final long seed;

        Choice(float temp, float penalty, long seed) {
            this.temp = temp;
            this.penalty = penalty;
            this.seed = seed;
        }
    }

    private Choice onScreen() {
        return varied ? new Choice(TEMPERATURE, PENALTY, new java.util.Random().nextLong()) : new Choice(0, 1, 0);
    }

    private Choice interruptedChoice() {
        return new Choice(chat().getFloat("temp", 0), chat().getFloat("penalty", 1), chat().getLong("seed", 0));
    }

    private void markRunning(String model, String user, int n, boolean chatFmt, boolean inChat, Choice c) {
        chat().edit().putString("model", model).putString("prompt", user).putInt("n", n).putBoolean("fmt", chatFmt)
                .putBoolean("chat", inChat).putFloat("temp", c.temp).putFloat("penalty", c.penalty).putLong("seed", c.seed).commit();
    }

    private void markEnded() {
        chat().edit().clear().commit();
    }

    /** After a kill: the question that was being answered gets a button to go on with it. */
    private void findInterrupted() {
        String m = chat().getString("model", null), q = chat().getString("prompt", "");
        Transcript.Entry e = transcript.last();
        if (m != null) {
            if (e == null || !e.question.equals(q)) {
                e = new Transcript.Entry();
                e.question = q;
                transcript.add(e);
            }
            e.state = Transcript.State.INTERRUPTED;
            if (modelNames.contains(m)) model = m;
            appLog("found an interrupted generation with " + m);
        }
        for (Transcript.Entry x : transcript.entries)
            if (x.state == Transcript.State.RUNNING || x.state == Transcript.State.INTERRUPTED && (m == null || x != e)) {
                x.state = Transcript.State.STOPPED;
                x.note = "Not answered.";
            }
    }

    private void goOn() {
        String m = chat().getString("model", null);
        if (mode != Mode.IDLE || m == null) return;
        model = m;
        maxNew = chat().getInt("n", LONGEST);
        chatFormat = chat().getBoolean("fmt", true);
        ask(chat().getString("prompt", ""), chat().getBoolean("chat", false), interruptedChoice());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }

    @Override
    protected void onDestroy() {
        stopRequested = true;
        if (handle != 0) NativeEngine.stop(handle);
        final long h = handle;
        worker.execute(() -> { if (h != 0) NativeEngine.free(h); });
        worker.shutdown();
        super.onDestroy();
    }

    /** am start extras: model, threads, action (generate | sustained | bench) and the action's parameters. */
    private void handleIntent(Intent in) {
        Bundle x = in.getExtras();
        if (x != null && x.getInt("hog", 0) > 0) {  // low-memory test, also while generating
            startService(new Intent(this, HogService.class).putExtra("mb", x.getInt("hog")));
            return;
        }
        if (x == null || !x.containsKey("model")) return;
        if (mode != Mode.IDLE) {
            appLog("intent ignored: busy (" + mode + ")");
            return;
        }
        String name = x.getString("model");
        threads = x.getInt("threads", THREADS);
        minutes = x.getInt("minutes", 20);
        delay = x.getInt("delay", 0);
        ppTokens = x.getInt("pp", 128);
        tgTokens = x.getInt("tg", 128);
        maxNew = x.getInt("n", LONGEST);
        background = x.getBoolean("background", true);
        adapt = x.getBoolean("adapt", true);
        kv16 = x.getBoolean("kv16", true);
        chatFormat = true;
        final String user = x.getString("prompt", DEFAULT_PROMPT);
        final boolean inChat = x.getBoolean("chat", false);
        final Choice how = new Choice(x.getFloat("temp", 0), x.getFloat("penalty", 1), x.getLong("seed", 0));
        String action = x.getString("action", "");
        appLog("intent: model=" + name + " action=" + action);
        refreshModels();  // the model may have been pushed after launch
        if (modelNames.contains(name)) model = name;
        if (action.equals("sustained")) openSettings(true);
        else closeSettings();
        if (action.equals("generate")) begin(user);
        Runnable act = () -> {
            if (action.equals("sustained")) startSustained();
            else if (action.equals("generate")) startGenerate(user, inChat, how);
        };
        // --ez keep true: the next question in the same process, without loading the model again.
        if (x.getBoolean("keep", false) && handle != 0 && name.equals(loadedName)) act.run();
        else load(act);
    }

    // ------------------------------------------------------------------------------------------------ actions

    /** Answers a question typed on screen; loads the model first if needed. */
    private void ask(String user, boolean inChat, Choice how) {
        if (mode != Mode.IDLE || !haveModel()) return;
        begin(user);
        withModel(() -> startGenerate(user, inChat, how));
    }

    /** The answered questions before the one being answered, oldest first, then this one: q, a, q, a, ..., q. */
    private String[] conversation(Transcript.Entry until) {
        List<String> c = new ArrayList<>();
        for (Transcript.Entry e : transcript.entries) {
            if (e == until) break;
            if (!e.counts()) continue;
            c.add(e.question);
            c.add(e.answer);
        }
        c.add(until.question);
        return c.toArray(new String[0]);
    }

    private boolean haveModel() {
        if (model == null) chooseModel();  // shows how to add one
        return model != null;
    }

    private String key() {
        return model + "|" + threads + "|" + adapt + "|" + kv16;
    }

    private void withModel(Runnable then) {
        if (handle != 0 && loadedKey.equals(key())) then.run();
        else load(then);
    }

    private void load(Runnable then) {
        if (model == null) {
            fail("load", new RuntimeException("no model in " + dir.getAbsolutePath()));
            return;
        }
        final String name = model, wanted = key();
        final int nth = threads;
        final boolean follow = adapt;
        final boolean half = kv16;
        setMode(Mode.LOADING);
        worker.execute(() -> {
            try {
                if (handle != 0) {
                    NativeEngine.free(handle);
                    handle = 0;
                    loadedKey = "";
                }
                int[] big = DeviceStats.bigCores();
                // Pin to the fastest cores when the threads fit on them (2 A78 on the G54); otherwise leave the
                // placement to the scheduler.
                int[] cpus = nth <= big.length ? Arrays.copyOfRange(big, big.length - nth, big.length) : null;
                long t0 = SystemClock.elapsedRealtime();
                handle = NativeEngine.load(new File(dir, name).getAbsolutePath(), nth, cpus, 2048, follow, half);
                loadedName = name;
                loadedKey = wanted;
                info = NativeEngine.info(handle);
                appLog("loaded " + name + " in " + (SystemClock.elapsedRealtime() - t0) + " ms: " + info);
                appLog("state: " + NativeEngine.openState(handle, new File(getNoBackupFilesDir(), "session.kv").getAbsolutePath()));
                appLog("memory after load: " + memoryLine());
                ExitLog.setState(this, "loaded " + name);
                ui.post(() -> {
                    setMode(Mode.IDLE);
                    if (then != null) then.run();
                });
            } catch (RuntimeException e) {
                fail("load", e);
            }
        });
    }

    /** Puts the question on screen; an interrupted one goes on in its place. */
    private void begin(String user) {
        problem = null;
        Transcript.Entry e = transcript.last();
        if (e == null || e.state != Transcript.State.INTERRUPTED || !e.question.equals(user)) {
            if (e != null && e.state == Transcript.State.INTERRUPTED) {
                e.state = Transcript.State.STOPPED;
                e.note = "Not answered.";
            }
            e = new Transcript.Entry();
            e.question = user;
            transcript.add(e);
        }
        e.state = Transcript.State.RUNNING;
        e.answer = "";
        running = e;
        synchronized (live) {
            live.setLength(0);
        }
        transcript.save();
        shown = NEWEST;
        showMessages();
    }

    private void startGenerate(String user, boolean inChat, Choice how) {
        if (mode != Mode.IDLE || handle == 0) return;
        if (running == null) begin(user);
        final Transcript.Entry e = running;
        final int n = maxNew;
        final boolean chat = chatFormat;
        final String[] talk = inChat && chat ? conversation(e) : new String[] {user};
        final int before = talk.length / 2;
        stopRequested = false;
        setMode(Mode.GENERATING);
        keepScreenOn(true);
        worker.execute(() -> {
            try {
                ExitLog.setState(this, "generating with " + loadedName);
                List<Integer> ends = new ArrayList<>();  // length of the text after each piece (about one token)
                boolean resume = loadedName.equals(chat().getString("model", null)) && user.equals(chat().getString("prompt", null))
                        && chat == chat().getBoolean("fmt", true) && inChat == chat().getBoolean("chat", false)
                        && how.temp == chat().getFloat("temp", 0) && how.penalty == chat().getFloat("penalty", 1) && how.seed == chat().getLong("seed", 0);
                markRunning(loadedName, user, n, chat, inChat, how);
                double[] r = NativeEngine.generate(handle, talk, chat, n, resume, !inChat, how.temp, how.penalty, how.seed, null, DeviceStats.systemMemory(this)[1] << 10, utf8 -> {
                    String s = new String(utf8, StandardCharsets.UTF_8);
                    synchronized (live) {
                        live.append(s);
                        ends.add(live.length());
                    }
                    if (!drawPending) {  // at most 10 redraws a second: each one takes time from the model
                        drawPending = true;
                        ui.postDelayed(this::drawLive, 100);
                    }
                    return !stopRequested;
                });
                String stats = String.format(Locale.US, "prompt %d tok, %.1f tok/s | wrote %d tok, %.1f tok/s",
                        (int) r[0], r[0] / r[1], (int) r[2], r[3] > 0 ? (r[2] - r[5]) / r[3] : 0.0)
                        + (r[4] > 0 ? String.format(Locale.US, " | went on after an interruption: %d prompt + %d written tokens back in %.0f ms",
                                (int) r[4], (int) r[5], r[6]) : "")
                        + String.format(Locale.US, " | %d saves, %.1f ms each", (int) r[7], r[7] > 0 ? r[8] / r[7] : 0.0)
                        + (before > 0 ? String.format(Locale.US, " | chat of %d earlier turns, %d out of view, %d tokens kept", before,
                                (int) r[10], (int) r[9]) : "");
                final String text;
                synchronized (live) {
                    text = live.toString();
                }
                final int back = Math.min((int) r[5], ends.size());
                e.state = stopRequested ? Transcript.State.STOPPED : Transcript.State.DONE;
                e.answer = text;
                e.note = String.format(Locale.US, "%d tokens at %.1f per second%s", (int) r[2], r[3] > 0 ? (r[2] - r[5]) / r[3] : 0.0,
                        r[4] > 0 ? ". Interrupted, continued at the mark" : stopRequested ? ". Stopped"
                                : (int) r[2] >= n ? ". Stopped at the length limit" : "");
                e.knot = r[4] > 0 && back > 0 ? ends.get(back - 1) : -1;
                e.seen = inChat && chat ? before - (int) r[10] : -1;
                transcript.save();  // before markEnded: a kill in between must not lose the answer
                markEnded();
                appLog("output: " + text.replace("\n", "\\n"));
                appLog("generate: " + stats);
                String mem = NativeEngine.memoryEvents(handle);
                if (!mem.isEmpty()) appLog(mem.replace("\n", "; "));
                appLog("memory after generate: " + memoryLine());
                ui.post(this::ended);
            } catch (RuntimeException ex) {
                markEnded();
                fail("generate", ex);
                return;
            }
            done();
        });
    }

    /**
     * Back-to-back rounds of {pp prompt tokens, tg generated tokens} for N minutes, one CSV row per round: speeds,
     * the big cores' clock during the round, battery temperature, Android's thermal status and headroom, charging.
     */
    private void startSustained() {
        if (mode != Mode.IDLE) return;
        if (handle == 0) return;
        // The notification of the test needs this on Android 13+ (the service runs either way).
        if (Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[] {android.Manifest.permission.POST_NOTIFICATIONS}, 1);
        final int mins = minutes, wait = delay, pp = ppTokens, tg = tgTokens;
        testRows.clear();
        testSeconds = mins * 60;
        stopRequested = false;
        setMode(Mode.SUSTAINED);
        keepScreenOn(true);
        if (background) RunService.start(this, "Speed test with " + shortName(loadedName));
        testStatus("Starting");
        final int[] big = DeviceStats.bigCores();
        final int clockCpu = big.length > 0 ? big[big.length - 1] : DeviceStats.cpuCount() - 1;
        worker.execute(() -> {
            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            File csv = new File(dir, "sustained_" + stamp + "_" + loadedName.replace(".gguf", "") + ".csv");
            for (int s = wait; s > 0 && !stopRequested; s--) {
                final int left = s;
                ui.post(() -> testStatus("Starts in " + left + " s. Unplug the phone now to test on battery."));
                SystemClock.sleep(1000);
            }
            // Clock sampler: the cpufreq value during the round, not between rounds.
            final AtomicLong khzSum = new AtomicLong(), khzN = new AtomicLong(), khzMin = new AtomicLong(Long.MAX_VALUE);
            final boolean[] sampling = {true};
            Thread sampler = new Thread(() -> {
                while (sampling[0]) {
                    long f = DeviceStats.cpuKhz(clockCpu);
                    if (f > 0) {
                        khzSum.addAndGet(f);
                        khzN.incrementAndGet();
                        khzMin.accumulateAndGet(f, Math::min);
                    }
                    SystemClock.sleep(500);
                }
            }, "clock-sampler");
            sampler.start();
            try (FileWriter w = new FileWriter(csv)) {
                w.write("t_sec,tg_tps,pp_tps,thermal_status,thermal_headroom,battery_c,cpu" + clockCpu
                        + "_khz_avg,cpu" + clockCpu + "_khz_min,plugged,battery_pct,cpu_plans,cpu_plan,engine_top_khz,engine_max_khz,"
                        + "rss_anon_mb,rss_file_mb,swap_mb,majflt_per_s,engine_buffers_mb,sys_avail_mb,sys_low_memory\n");
                appLog("sustained start: " + loadedName + ", " + mins + " min, pp " + pp + " tg " + tg + " -> " + csv.getName());
                long t0 = SystemClock.elapsedRealtime();
                String lastPlan = null;
                ui.post(() -> testStatus("First round running"));
                while (!stopRequested) {
                    long el = (SystemClock.elapsedRealtime() - t0) / 1000;
                    if (el >= mins * 60L) break;
                    ExitLog.setState(this, "sustained " + loadedName + " t=" + el + "s");
                    khzSum.set(0);
                    khzN.set(0);
                    khzMin.set(Long.MAX_VALUE);
                    double[] r = NativeEngine.bench(handle, pp, tg);
                    DeviceStats.Battery b = DeviceStats.battery(this);
                    int st = DeviceStats.thermalStatus(this);
                    float head = DeviceStats.thermalHeadroom(this);
                    long n = khzN.get();
                    long avg = n > 0 ? khzSum.get() / n : -1, min = n > 0 ? khzMin.get() : -1;
                    String plan = NativeEngine.cpuPlan(handle);
                    int plans = NativeEngine.cpuReplans(handle);
                    if (!plan.equals(lastPlan)) {  // a re-plan, or the decode tuner dropped or restored a core
                        appLog("cpu plan at " + el + " s: " + plan);
                        lastPlan = plan;
                    }
                    long[] clk = NativeEngine.clock(handle);
                    long[] mem = NativeEngine.memory(handle);
                    long[] sys = DeviceStats.systemMemory(this);
                    String line = String.format(Locale.US, "%d,%.2f,%.2f,%d,%.3f,%.1f,%d,%d,%s,%d,%d,\"%s\",%d,%d", el, r[1], r[0], st, head,
                            b.tempC, avg, min, b.plugged, b.pct, plans, plan.replace(" | plans " + plans, ""), clk[0], clk[1])
                            + String.format(Locale.US, ",%d,%d,%d,%.1f,%.1f,%d,%d", mem[0] >> 10, mem[1] >> 10, mem[2] >> 10,
                                    mem[4] / 1000.0, mem[5] / 1048576.0, sys[0], sys[2]);
                    w.write(line + "\n");
                    w.flush();
                    testRows.add(new double[] {r[1], r[0], el});
                    String shown = String.format(Locale.US, "Minute %d of %d%nWriting %.1f, prompt %.1f tokens per second%nClock %.2f GHz, "
                                    + "battery %.1f °C%s", el / 60 + 1, mins, r[1], r[0], avg / 1e6, b.tempC, "no".equals(b.plugged) ? "" : ", charging");
                    ui.post(() -> testStatus(shown));
                }
                String sum = summary(new ArrayList<>(testRows));
                appLog("sustained end: " + sum);
                ui.post(() -> testStatus(result(csv.getName())));
            } catch (IOException | RuntimeException e) {
                sampling[0] = false;
                fail("sustained", e);
                return;
            }
            sampling[0] = false;
            done();
        });
    }

    /** First round vs the mean of the last third: how much speed the run lost. */
    private static String summary(List<double[]> rows) {
        if (rows.size() < 2) return rows.size() + " round(s)";
        int k = Math.max(1, rows.size() / 3);
        double tg = 0, pp = 0;
        for (int i = rows.size() - k; i < rows.size(); i++) {
            tg += rows.get(i)[0] / k;
            pp += rows.get(i)[1] / k;
        }
        double[] f = rows.get(0);
        return String.format(Locale.US, "%d rounds; write %.2f -> %.2f tok/s (%+.1f%%), prompt %.2f -> %.2f tok/s (%+.1f%%)",
                rows.size(), f[0], tg, 100 * (tg / f[0] - 1), f[1], pp, 100 * (pp / f[1] - 1));
    }

    /** The same for the screen. */
    private String result(String file) {
        List<double[]> rows = new ArrayList<>(testRows);
        if (rows.isEmpty()) return "Stopped before the first round was done.";
        int k = Math.max(1, rows.size() / 3);
        double tg = 0, pp = 0;
        for (double[] r : rows.subList(rows.size() - k, rows.size())) {
            tg += r[0] / k;
            pp += r[1] / k;
        }
        return String.format(Locale.US, "%s after %d rounds%nWriting: %.1f tokens per second at first, %.1f at the end%n"
                        + "Prompt: %.1f at first, %.1f at the end%nSaved as %s", stopRequested ? "Stopped" : "Done", rows.size(),
                rows.get(0)[0], tg, rows.get(0)[1], pp, file);
    }

    private void done() {
        ExitLog.setState(this, "loaded " + loadedName);
        ui.post(() -> {
            keepScreenOn(false);
            RunService.stop(this);
            setMode(Mode.IDLE);
        });
    }

    private void fail(String what, Throwable e) {
        Log.e(TAG, what, e);
        appLog(what + " failed: " + e.getMessage());
        ui.post(() -> {
            String why = (what.equals("load") ? "The model could not be loaded: " : what.equals("generate") ? "The answer failed: "
                    : "The test failed: ") + e.getMessage();
            problem = why;
            if (what.equals("sustained")) testStatus(why);
            keepScreenOn(false);
            RunService.stop(this);
            if (running != null) {
                running.state = Transcript.State.FAILED;
                running.note = "Not answered.";
                transcript.save();
                ended();
            }
            setMode(Mode.IDLE);
        });
    }

    // ------------------------------------------------------------------------------------------------ helpers

    /** Our process's memory (kernel accounting) and Android's view of the system's, in one line for app_log. */
    private String memoryLine() {
        long[] sys = DeviceStats.systemMemory(this);
        String s = String.format(Locale.US, "system avail %d MB (threshold %d, low %b)", sys[0], sys[1], sys[2] == 1);
        if (handle == 0) return s;
        long[] m = NativeEngine.memory(handle);
        return String.format(Locale.US, "anon %d MB, file %d MB, swap %d MB, engine buffers %.1f MB, %d major faults; ",
                m[0] >> 10, m[1] >> 10, m[2] >> 10, m[5] / 1048576.0, m[3]) + s;
    }

    private void appLog(String msg) {
        Log.i(TAG, msg);
        String when = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(new Date());
        try (FileWriter w = new FileWriter(new File(dir, "app_log.txt"), true)) {
            w.write(when + "  " + msg + "\n");
        } catch (IOException ignored) {
        }
    }

    private void keepScreenOn(boolean on) {
        if (on) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private void refreshModels() {
        List<String> names = new ArrayList<>();
        File[] files = dir.listFiles();
        if (files != null)
            for (File f : files)
                if (f.getName().endsWith(".gguf")) names.add(f.getName());
        names.sort(null);
        modelNames = names;
        if (!names.contains(model)) model = names.isEmpty() ? null : names.get(0);
    }

    /** "Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf" -> "Llama 3.2 1B". */
    static String shortName(String file) {
        String s = file.replaceAll("(\\.(tikau|mie))?\\.gguf$", "").replaceAll("(?i)[-._](I?Q\\d\\w*|B?F16|F32)$", "")
                .replaceAll("^[a-z]+_", "").replaceAll("(?i)[-_](instruct|it|chat)\\b", "").replaceAll("[-_]+", " ").trim();
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("(?<=\\d)[bm]\\b").matcher(s);  // 1b -> 1B
        s = m.replaceAll(x -> x.group().toUpperCase(Locale.US));
        return s.isEmpty() ? file : Character.toUpperCase(s.charAt(0)) + s.substring(1);
    }

    /** "Q4_K_M, 770 MB". */
    private String modelDetail(String file) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("(?i)[-._](I?Q\\d\\w*|B?F16|F32)(\\.(tikau|mie))?\\.gguf$").matcher(file);
        return (m.find() ? m.group(1) + ", " : "") + (new File(dir, file).length() >> 20) + " MB";
    }

    private void copy(String what, String s) {
        getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText(what, s));
        if (Build.VERSION.SDK_INT < 33) Toast.makeText(this, what + " copied", Toast.LENGTH_SHORT).show();
    }

    // ------------------------------------------------------------------------------------------------ state on screen

    /** What can be pressed follows the mode. Main thread only. */
    private void setMode(Mode m) {
        mode = m;
        showState();
    }

    private void showState() {
        modelName.setText(model == null ? "No model" : shortName(model));
        state.setText(mode == Mode.LOADING ? "Loading" : mode == Mode.GENERATING ? (live.length() == 0 ? "Reading your question" : "Writing")
                : mode == Mode.SUSTAINED ? "Speed test running" : model == null ? "Tap to see how to add one"
                : handle != 0 && loadedKey.equals(key()) ? "Ready" : transcript.entries.isEmpty() ? "Loads with your first question" : "Loads with your next question");
        boolean stop = mode == Mode.GENERATING, can = stop || mode == Mode.IDLE && input.getText().toString().trim().length() > 0;
        send.setImageResource(stop ? R.drawable.ic_stop : R.drawable.ic_send);
        send.setContentDescription(stop ? "Stop the answer" : "Send the question");
        send.setTooltipText(send.getContentDescription());
        send.setEnabled(can);
        send.setBackground(u.touch(u.round(can ? u.accent : u.line, 24), 24, u.onAccent));
        send.setImageTintList(android.content.res.ColorStateList.valueOf(can ? u.onAccent : u.ink2));
        clear.setVisibility(transcript.entries.isEmpty() || mode != Mode.IDLE ? View.GONE : View.VISIBLE);
        notice.setText(problem);
        notice.setVisibility(problem == null ? View.GONE : View.VISIBLE);
        if (runningNote != null && running != null) runningNote.setText(waiting());
        if (settingsPage != null) showTest();
    }

    private String waiting() {
        return mode == Mode.LOADING ? "Loading " + shortName(model) : live.length() == 0 ? "Reading your question" : "";
    }

    /** The answer so far, while it is written. */
    private void drawLive() {
        drawPending = false;
        if (running == null || runningView == null) return;
        String s;
        synchronized (live) {
            s = live.toString();
        }
        if (s.isEmpty()) return;
        boolean first = runningView.getVisibility() != View.VISIBLE, follow = atEnd();
        runningView.setText(Markdown.show(s, u));
        if (first) {
            runningView.setVisibility(View.VISIBLE);
            showState();
        }
        if (follow) toEnd();
    }

    private void ended() {
        boolean follow = atEnd();
        running = null;
        showMessages();
        if (follow) toEnd();
    }

    private boolean atEnd() {
        return messages.getHeight() - scroll.getHeight() - scroll.getScrollY() < u.dp(64);
    }

    private void toEnd() {
        scroll.post(() -> scroll.scrollTo(0, messages.getHeight()));
    }

    // ------------------------------------------------------------------------------------------------ chat screen

    private void buildUi() {
        u = new Ui(this);
        root = new FrameLayout(this);
        root.setBackgroundColor(u.ground);
        Ui.insets(root);
        settingsPage = null;
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            int light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
            getWindow().getDecorView().post(() -> {
                WindowInsetsController c = getWindow().getInsetsController();
                if (c != null) c.setSystemBarsAppearance(getResources().getBoolean(R.bool.light_bars) ? light : 0, light);
            });
        }
        getWindow().getDecorView().setBackgroundColor(u.ground);

        LinearLayout page = u.box(LinearLayout.VERTICAL), bar = u.box(LinearLayout.HORIZONTAL);
        bar.setPadding(u.dp(12), u.dp(6), u.dp(4), u.dp(6));
        LinearLayout pick = u.box(LinearLayout.VERTICAL), name = u.box(LinearLayout.HORIZONTAL);
        modelName = u.text("", 18, u.ink, Ui.BOLD);
        modelName.setSingleLine();
        modelName.setEllipsize(TextUtils.TruncateAt.END);
        ImageView down = new ImageView(this);
        down.setImageResource(R.drawable.ic_down);
        down.setImageTintList(android.content.res.ColorStateList.valueOf(u.ink2));
        name.addView(modelName, Ui.size(Ui.WRAP, Ui.WRAP, 0));
        name.addView(down, Ui.size(u.dp(22), u.dp(22), 0));
        state = u.text("", 13, u.ink2, Ui.REGULAR);
        pick.addView(name);
        pick.addView(state);
        pick.setPadding(u.dp(8), u.dp(4), u.dp(8), u.dp(4));
        pick.setBackground(u.touch(null, 12, u.accent));
        pick.setOnClickListener(v -> chooseModel());
        bar.addView(pick, Ui.size(Ui.WRAP, Ui.WRAP, 0));
        bar.addView(new View(this), Ui.size(0, 1, 1));
        clear = u.icon(R.drawable.ic_trash, "Clear the chat", u.ink2, this::clearChat);
        bar.addView(clear);
        bar.addView(u.icon(R.drawable.ic_tune, "Settings and speed test", u.ink2, () -> openSettings(mode == Mode.SUSTAINED)));
        page.addView(bar);
        page.addView(u.rule());

        scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setScrollBarStyle(View.SCROLLBARS_OUTSIDE_OVERLAY);
        messages = u.box(LinearLayout.VERTICAL);
        messages.setPadding(u.dp(20), u.dp(8), u.dp(20), u.dp(20));
        scroll.addView(messages);
        page.addView(scroll, Ui.size(Ui.MATCH, 0, 1));

        notice = u.text("", 14, u.warn, Ui.MEDIUM);
        notice.setPadding(u.dp(20), u.dp(8), u.dp(20), u.dp(4));
        notice.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        page.addView(notice);

        LinearLayout field = u.box(LinearLayout.HORIZONTAL);
        field.setGravity(Gravity.BOTTOM);
        android.graphics.drawable.GradientDrawable g = u.round(u.surface, 28);
        g.setStroke(Math.max(1, u.dp(1)), u.line);
        field.setBackground(g);
        field.setPadding(u.dp(18), u.dp(4), u.dp(4), u.dp(4));
        input = u.style(new EditText(this), 16, u.ink, Ui.REGULAR);
        input.setBackground(null);
        input.setHint("Ask a question");
        input.setHintTextColor(u.ink2);
        input.setMaxLines(6);
        input.setMinHeight(u.dp(48));
        input.setGravity(Gravity.CENTER_VERTICAL);
        input.setPadding(0, u.dp(10), u.dp(8), u.dp(10));
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        input.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            public void onTextChanged(CharSequence s, int a, int b, int c) {}
            public void afterTextChanged(Editable s) {
                showState();
            }
        });
        field.addView(input, Ui.size(0, Ui.WRAP, 1));
        send = u.icon(R.drawable.ic_send, "", u.onAccent, this::sendOrStop);
        field.addView(send);
        LinearLayout.LayoutParams fp = u.wide(6, 10);
        fp.leftMargin = fp.rightMargin = u.dp(12);
        page.addView(field, fp);

        root.addView(page, new FrameLayout.LayoutParams(Ui.MATCH, Ui.MATCH));
        setContentView(root);
        input.clearFocus();
        showMessages();
        showState();
        toEnd();
    }

    private void sendOrStop() {
        if (mode == Mode.GENERATING) {
            stopRequested = true;
            if (handle != 0) NativeEngine.stop(handle);
            return;
        }
        String q = input.getText().toString().trim();
        if (q.isEmpty() || mode != Mode.IDLE || !haveModel()) return;
        input.setText("");
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(input.getWindowToken(), 0);
        input.clearFocus();
        ask(q, true, onScreen());
    }

    private void clearChat() {
        new AlertDialog.Builder(this).setTitle("Clear the chat?")
                .setMessage("All questions and answers on this screen are deleted from the phone, and the model starts a new chat.")
                .setNegativeButton("Keep", null)
                .setPositiveButton("Clear", (d, w) -> {
                    if (mode != Mode.IDLE) return;
                    transcript.entries.clear();
                    transcript.save();
                    markEnded();
                    // The engine's file has the conversation too. A file without a loaded model is not open anywhere.
                    if (handle != 0) worker.execute(() -> { if (handle != 0) NativeEngine.forget(handle); });
                    else if (!new File(getNoBackupFilesDir(), "session.kv").delete()) Log.i(TAG, "no session file to delete");
                    showMessages();
                    showState();
                }).show();
    }

    private void showMessages() {
        fillMessages();
        if (running != null) toEnd();
    }

    /** Puts older entries above those on screen, which stay where they are. */
    private void showEarlier() {
        int below = messages.getHeight() - scroll.getScrollY();
        shown += 2 * NEWEST;
        fillMessages();
        messages.getViewTreeObserver().addOnPreDrawListener(new android.view.ViewTreeObserver.OnPreDrawListener() {
            @Override
            public boolean onPreDraw() {
                messages.getViewTreeObserver().removeOnPreDrawListener(this);
                scroll.scrollTo(0, messages.getHeight() - below);
                return true;
            }
        });
    }

    private void fillMessages() {
        messages.removeAllViews();
        runningView = null;
        runningNote = null;
        if (transcript.entries.isEmpty()) {
            showWelcome();
            return;
        }
        int firstSeen = firstSeen();
        int from = Math.max(0, transcript.entries.size() - shown);
        if (from > 0) {
            LinearLayout.LayoutParams p = Ui.size(Ui.WRAP, Ui.WRAP, 0);
            p.gravity = Gravity.CENTER_HORIZONTAL;
            p.topMargin = u.dp(12);
            messages.addView(u.button("Show earlier messages", false, this::showEarlier), p);
        }
        for (int i = from; i < transcript.entries.size(); i++) {
            Transcript.Entry e = transcript.entries.get(i);
            if (i == firstSeen) {
                messages.addView(u.rule(), u.wide(20, 0));
                messages.addView(u.text("The chat got long: the model no longer sees the messages above this line.", 13, u.ink2, Ui.REGULAR), u.wide(8, 0));
            }
            TextView q = u.text(e.question, 16, u.ink, Ui.REGULAR);
            android.graphics.drawable.GradientDrawable g = u.round(u.wash, 20);
            float r = u.dp(20), s = u.dp(6);
            g.setCornerRadii(new float[] {r, r, r, r, s, s, r, r});
            q.setBackground(g);
            q.setPadding(u.dp(16), u.dp(10), u.dp(16), u.dp(10));
            q.setMaxWidth(Math.round(getResources().getDisplayMetrics().widthPixels * 0.8f));
            q.setTextIsSelectable(true);
            LinearLayout.LayoutParams qp = Ui.size(Ui.WRAP, Ui.WRAP, 0);
            qp.gravity = Gravity.END;
            qp.topMargin = u.dp(20);
            qp.bottomMargin = u.dp(14);
            messages.addView(q, qp);

            Ui.Answer a = new Ui.Answer(u);
            CharSequence shown = Markdown.show(e.answer, u);
            a.setText(shown);
            if (e.knot >= 0)
                a.knot(Markdown.show(e.answer.substring(0, Math.min(e.knot, e.answer.length())), u).length());
            a.setVisibility(e.answer.isEmpty() ? View.GONE : View.VISIBLE);
            messages.addView(a, u.wide(0, 0));

            LinearLayout foot = u.box(LinearLayout.HORIZONTAL);
            foot.setMinimumHeight(u.dp(48));
            TextView note = u.text(e.note, 13, u.ink2, Ui.REGULAR);
            foot.setPadding(u.dp(20), 0, 0, 0);
            foot.addView(note, Ui.size(0, Ui.WRAP, 1));
            messages.addView(foot, u.wide(0, 0));
            if (e == running) {
                runningView = a;
                runningNote = note;
                note.setText(waiting());
            } else if (e.state == Transcript.State.INTERRUPTED) {
                note.setText("The app was closed in the middle of this answer.");
                note.setTextSize(14);
                note.setTextColor(u.ink);
                LinearLayout.LayoutParams p = Ui.size(Ui.WRAP, Ui.WRAP, 0);
                p.leftMargin = u.dp(20);
                messages.addView(u.button("Continue the answer", true, this::goOn), p);
            } else if (!e.answer.isEmpty()) {
                a.setTextIsSelectable(true);
                foot.addView(u.icon(R.drawable.ic_copy, "Copy the answer", u.ink2, () -> copy("Answer", e.answer)));
            }
        }
    }

    /** Index of the oldest entry the model had in view for its last answer; -1 if that is all of them. */
    private int firstSeen() {
        List<Transcript.Entry> all = transcript.entries;
        for (int i = all.size() - 1; i > 0; i--) {
            int left = all.get(i).seen;
            if (left < 0) continue;
            int first = i;
            for (int k = i - 1; k >= 0 && left > 0; k--)
                if (all.get(k).counts()) {
                    first = k;
                    left--;
                }
            for (int k = 0; k < first; k++)
                if (all.get(k).counts()) return first;
            return -1;
        }
        return -1;
    }

    private void showWelcome() {
        messages.addView(new View(this), Ui.size(1, 0, 1));
        messages.addView(u.text("Ask this phone something", 26, u.ink, Ui.BOLD), u.wide(24, 14));
        Ui.Answer a = new Ui.Answer(u);
        String cut = "The model runs on this phone, and the app cannot reach the internet. If Android closes the app in the middle of an answer, ";
        a.setText(cut + "the answer goes on from where it stopped.");
        a.knot(cut.length());
        messages.addView(a, u.wide(0, 12));
        messages.addView(u.text("The model remembers this chat, so you can ask about earlier answers. When a chat gets long, it forgets the oldest messages first.", 14, u.ink2, Ui.REGULAR), u.wide(4, 20));
        for (String s : new String[] {"Explain in simple words how a solar panel works", "Write a polite message asking for a day off",
                "Give me five ideas for a quick dinner"}) {
            messages.addView(u.rule());
            TextView t = u.text(s, 16, u.accent, Ui.MEDIUM);
            t.setGravity(Gravity.CENTER_VERTICAL);
            t.setMinHeight(u.dp(52));
            t.setPadding(0, u.dp(8), 0, u.dp(8));
            t.setBackground(u.touch(null, 8, u.accent));
            t.setOnClickListener(v -> ask(s, true, onScreen()));
            messages.addView(t, u.wide(0, 0));
        }
    }

    /** The models on the phone; a tap loads one. */
    private void chooseModel() {
        refreshModels();
        LinearLayout c = u.box(LinearLayout.VERTICAL);
        ScrollView sv = new ScrollView(this);
        c.addView(u.text("Models on this phone", 20, u.ink, Ui.BOLD), u.wide(0, 8));
        Dialog[] d = new Dialog[1];
        for (String m : modelNames) {
            ImageView tick = new ImageView(this);
            tick.setImageResource(R.drawable.ic_check);
            tick.setImageTintList(android.content.res.ColorStateList.valueOf(u.accent));
            tick.setVisibility(m.equals(model) ? View.VISIBLE : View.INVISIBLE);
            LinearLayout r = u.row(shortName(m), modelDetail(m), tick);
            r.setBackground(u.touch(null, 12, u.accent));
            r.setSelected(m.equals(model));
            r.setEnabled(mode == Mode.IDLE);
            r.setOnClickListener(v -> {
                d[0].dismiss();
                if (mode != Mode.IDLE) return;
                model = m;
                problem = null;
                settings().edit().putString("model", m).apply();
                withModel(this::showState);
            });
            c.addView(r);
        }
        if (mode != Mode.IDLE) c.addView(u.text("You can change the model when the current work is done.", 14, u.warn, Ui.MEDIUM), u.wide(4, 8));
        c.addView(u.rule(), u.wide(8, 12));
        c.getChildAt(c.getChildCount() - 1).getLayoutParams().height = Math.max(1, u.dp(0.75f));
        c.addView(u.text(modelNames.isEmpty() ? "There is no model yet. Copy a .tikau.gguf file into this folder:" : "To add a model, copy a .tikau.gguf file into this folder:",
                14, u.ink2, Ui.REGULAR));
        LinearLayout path = u.box(LinearLayout.HORIZONTAL);
        TextView p = u.text(dir.getAbsolutePath(), 14, u.ink, Ui.REGULAR);
        path.addView(p, Ui.size(0, Ui.WRAP, 1));
        path.addView(u.icon(R.drawable.ic_copy, "Copy the folder's path", u.accent, () -> copy("Path", dir.getAbsolutePath())));
        c.addView(path);
        sv.addView(c);
        d[0] = u.sheet(sv);
        d[0].show();
        showState();
    }

    // ------------------------------------------------------------------------------------------------ settings and speed test

    private void openSettings(boolean toTest) {
        if (settingsPage != null) return;
        LinearLayout page = u.box(LinearLayout.VERTICAL), bar = u.box(LinearLayout.HORIZONTAL), c = u.box(LinearLayout.VERTICAL);
        page.setBackgroundColor(u.ground);
        page.setClickable(true);  // nothing behind it reacts
        bar.setPadding(u.dp(4), u.dp(6), u.dp(12), u.dp(6));
        bar.addView(u.icon(R.drawable.ic_back, "Back to the chat", u.ink, this::closeSettings));
        TextView title = u.text("Settings and speed test", 18, u.ink, Ui.BOLD);
        title.setMinHeight(u.dp(52));
        title.setGravity(Gravity.CENTER_VERTICAL);
        bar.addView(title, u.wide(0, 0));
        page.addView(bar);
        page.addView(u.rule());
        c.setPadding(u.dp(20), 0, u.dp(20), u.dp(32));

        c.addView(u.heading("Answers"), u.wide(24, 0));
        c.addView(u.stepper("Longest answer", "In tokens; 100 tokens are about 75 words", maxNew, new int[] {64, 128, 256, 512, 1024}, "",
                v -> keep("n", maxNew = v)));
        c.addView(u.toggle("Varied wording", "Off: the same question always gets the same answer", varied, v -> keep("varied", varied = v)));
        c.addView(u.toggle("Chat format", "Wrap the question the way the model was trained on", chatFormat, v -> keep("fmt", chatFormat = v)));

        c.addView(u.heading("Engine"), u.wide(28, 2));
        c.addView(u.text("Changes here load the model again with the next question.", 14, u.ink2, Ui.REGULAR));
        c.addView(u.stepper("Threads", "As many as the phone has fast cores", threads, new int[] {1, 2, 3, 4, 6, 8}, "", v -> keep("threads", threads = v)));
        c.addView(u.toggle("Follow the fast cores", "Move the work when Android takes a core away", adapt, v -> keep("adapt", adapt = v)));
        c.addView(u.toggle("Compact chat memory", "16-bit numbers, half the memory", kv16, v -> keep("kv16", kv16 = v)));
        if (!info.isEmpty()) {
            TextView t = u.text("Loaded: " + info.replace(" | ", "\n"), 13, u.ink2, Ui.REGULAR);
            t.setTextIsSelectable(true);
            c.addView(t, u.wide(8, 0));
        }

        c.addView(u.heading("Speed test"), u.wide(32, 2));
        c.addView(u.text("The model reads and writes without a break while the app records speed, clock and temperature in a file.", 14, u.ink2, Ui.REGULAR));
        c.addView(u.stepper("Length", null, minutes, new int[] {2, 5, 10, 20, 30, 60}, " min", v -> minutes = v));
        c.addView(u.stepper("Wait before the start", "Time to unplug the phone", delay, new int[] {0, 10, 30, 60}, " s", v -> delay = v));
        c.addView(u.stepper("Prompt", "Tokens to read in each round", ppTokens, new int[] {32, 64, 128, 256, 512, 1024}, "", v -> ppTokens = v));
        c.addView(u.stepper("Answer", "Tokens to write in each round", tgTokens, new int[] {32, 64, 128, 256, 512}, "", v -> tgTokens = v));
        c.addView(u.toggle("Keep going in the background", "Also with the screen off", background, v -> background = v));
        testBox = u.box(LinearLayout.VERTICAL);
        c.addView(testBox, u.wide(8, 0));

        c.addView(u.heading("How the app last closed"), u.wide(32, 4));
        List<String[]> exits = ExitLog.recent(dir, 5);
        if (exits.isEmpty()) c.addView(u.text("Android has no record yet.", 14, u.ink2, Ui.REGULAR));
        for (String[] e : exits) c.addView(u.row(e[0], e[1], null));

        c.addView(u.heading("About"), u.wide(32, 4));
        c.addView(u.row("TikauRT", "Made from scratch by Vedant Jadhav", null));
        TextView site = u.text("vedantjadhav-ai.vercel.app", 16, u.accent, Ui.MEDIUM);
        site.setGravity(Gravity.CENTER_VERTICAL);
        site.setMinHeight(u.dp(48));
        site.setBackground(u.touch(null, 8, u.accent));
        site.setOnClickListener(v -> {
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse("https://vedantjadhav-ai.vercel.app")));
            } catch (ActivityNotFoundException e) {
                Toast.makeText(this, "No browser on this phone", Toast.LENGTH_SHORT).show();
            }
        });
        c.addView(site, u.wide(0, 0));

        ScrollView sv = new ScrollView(this);
        sv.addView(c);
        page.addView(sv, Ui.size(Ui.MATCH, 0, 1));
        settingsPage = page;
        root.addView(page, new FrameLayout.LayoutParams(Ui.MATCH, Ui.MATCH));
        page.setTranslationX(u.dp(48));
        page.setAlpha(0);
        page.animate().translationX(0).alpha(1).setDuration(180);
        showTest();
        if (toTest) sv.post(() -> sv.scrollTo(0, testBox.getTop() - u.dp(48)));
        if (Build.VERSION.SDK_INT >= 33) {
            if (back == null) back = this::closeSettings;
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, back);
        }
    }

    private void keep(String name, int v) {
        settings().edit().putInt(name, v).apply();
    }

    private void keep(String name, boolean v) {
        settings().edit().putBoolean(name, v).apply();
    }

    private void closeSettings() {
        if (settingsPage == null) return;
        root.removeView(settingsPage);
        settingsPage = null;
        testBox = null;
        if (Build.VERSION.SDK_INT >= 33) getOnBackInvokedDispatcher().unregisterOnBackInvokedCallback(back);
        showState();
    }

    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {  // before Android 13
        if (settingsPage != null) closeSettings();
        else super.onBackPressed();
    }

    private void testStatus(String s) {
        testLine = s;
        if (settingsPage != null) showTest();
    }

    /** The test's button, progress and curve. */
    private void showTest() {
        testBox.removeAllViews();
        boolean on = mode == Mode.SUSTAINED;
        if (!testLine.isEmpty())
            testBox.addView(u.text(testLine, 15, u.ink, Ui.REGULAR), u.wide(4, 8));
        if (!testRows.isEmpty()) {
            testBox.addView(u.text("Writing speed, tokens per second", 13, u.ink2, Ui.REGULAR), u.wide(4, 4));
            Ui.SpeedChart ch = new Ui.SpeedChart(u, new ArrayList<>(testRows), testSeconds);
            ch.setContentDescription("Writing speed over the test. " + testLine);
            LinearLayout.LayoutParams p = u.wide(0, 12);
            p.height = u.dp(150);
            testBox.addView(ch, p);
        }
        android.widget.Button b = u.button(on ? "Stop the test" : mode == Mode.LOADING ? "Loading the model" : "Start the test", !on, () -> {
            if (mode == Mode.SUSTAINED) stopRequested = true;
            else if (mode == Mode.IDLE && haveModel()) withModel(this::startSustained);
        });
        b.setEnabled(on || mode == Mode.IDLE);
        b.setAlpha(b.isEnabled() ? 1 : 0.5f);
        testBox.addView(b, u.wide(4, 0));
    }
}
