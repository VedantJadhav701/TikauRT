package dev.mie.testapp;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.InputType;
import android.util.Log;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;

/**
 * mie test app: load a model, chat with it, and run the sustained-load test from the phone itself (no adb process,
 * so it keeps running when the cable is pulled). Models are read from the app's files directory:
 *   adb push model.mie.gguf /sdcard/Android/data/dev.mie.testapp/files/
 *
 * Scriptable from adb (all extras optional):
 *   adb shell am start -n dev.mie.testapp/.MainActivity --es model X.mie.gguf --ei threads 2 \
 *       --es action sustained --ei minutes 20 --ei delay 60 --ei pp 128 --ei tg 128 [--ez background false] [--ez adapt false] [--ez kv16 false]
 *   adb shell am start -n dev.mie.testapp/.MainActivity --es model X.mie.gguf --es action generate --es prompt "Hi" [--ez keep true]
 * Results: sustained_*.csv, exit_log.csv and app_log.txt in the files directory.
 */
public class MainActivity extends Activity {
    private static final String TAG = "mie";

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

    private TextView status, output, sustainLog, exits;
    private Spinner models;
    private EditText threads, prompt, maxNew, minutes, delay, ppTokens, tgTokens;
    private CheckBox chatFormat, background, adapt, kv16;
    private Button loadBtn, genBtn, sustainBtn;

    // ------------------------------------------------------------------------------------------------ lifecycle

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        dir = getExternalFilesDir(null);
        buildUi();
        refreshModels();
        List<String> exitLines = ExitLog.collect(this, dir);
        exits.setText(exitLines.isEmpty() ? "No earlier exits recorded since the last launch."
                : "Earlier runs ended:\n" + String.join("\n", exitLines));
        for (String l : exitLines) appLog("previous exit: " + l);
        ExitLog.setState(this, "idle");
        showInterrupted();
        // The background-test notification needs this on Android 13+ (the service runs either way).
        if (android.os.Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[] {android.Manifest.permission.POST_NOTIFICATIONS}, 1);
        // Recreated after a kill (saved != null) or reopened from Recents, Android hands us the intent of the first launch
        // again. Acting on it would start that old request over and replace the interrupted answer.
        if (saved == null && (getIntent().getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) handleIntent(getIntent());
    }

    /** Android's memory warnings (from Android 14 only UI_HIDDEN and BACKGROUND reach apps); logged with our state. */
    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        long[] sys = DeviceStats.systemMemory(this);
        String eng = "";
        if (handle != 0) {
            long[] m = Engine.memory(handle);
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
                boolean saved = Engine.park(handle);
                appLog("parked (" + (saved ? "session saved" : "no session") + "): " + before + " -> " + memoryLine());
            });
    }

    // The generation in progress, kept so that it can go on after a kill. Cleared when it ends in any other way.
    private SharedPreferences chat() {
        return getSharedPreferences("chat", MODE_PRIVATE);
    }

    private void markRunning(String model, String user, int n, boolean chatFmt) {
        chat().edit().putString("model", model).putString("prompt", user).putInt("n", n).putBoolean("fmt", chatFmt).commit();
    }

    private void markEnded() {
        chat().edit().clear().commit();
    }

    /** After a kill: put the interrupted request back in the form. */
    private void showInterrupted() {
        String model = chat().getString("model", null);
        if (model == null) return;
        selectModel(model);
        prompt.setText(chat().getString("prompt", ""));
        maxNew.setText(String.valueOf(chat().getInt("n", 256)));
        chatFormat.setChecked(chat().getBoolean("fmt", true));
        setStatus("The last answer was interrupted. Load the model and press Generate to go on with it.");
        appLog("found an interrupted generation with " + model);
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
        if (handle != 0) Engine.stop(handle);
        final long h = handle;
        worker.execute(() -> { if (h != 0) Engine.free(h); });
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
        if (x.containsKey("threads")) threads.setText(String.valueOf(x.getInt("threads")));
        if (x.containsKey("minutes")) minutes.setText(String.valueOf(x.getInt("minutes")));
        if (x.containsKey("delay")) delay.setText(String.valueOf(x.getInt("delay")));
        if (x.containsKey("pp")) ppTokens.setText(String.valueOf(x.getInt("pp")));
        if (x.containsKey("tg")) tgTokens.setText(String.valueOf(x.getInt("tg")));
        if (x.containsKey("n")) maxNew.setText(String.valueOf(x.getInt("n")));
        if (x.containsKey("prompt")) prompt.setText(x.getString("prompt"));
        if (x.containsKey("background")) background.setChecked(x.getBoolean("background"));
        if (x.containsKey("adapt")) adapt.setChecked(x.getBoolean("adapt"));
        if (x.containsKey("kv16")) kv16.setChecked(x.getBoolean("kv16"));
        String action = x.getString("action", "");
        appLog("intent: model=" + name + " action=" + action);
        refreshModels();  // the model may have been pushed after launch
        selectModel(name);
        Runnable act = () -> {
            if (action.equals("sustained")) startSustained();
            else if (action.equals("generate")) startGenerate();
        };
        // --ez keep true: the next question in the same process, without loading the model again.
        if (x.getBoolean("keep", false) && handle != 0 && name.equals(loadedName)) act.run();
        else load(act);
    }

    // ------------------------------------------------------------------------------------------------ actions

    private void load(Runnable then) {
        Object sel = models.getSelectedItem();
        if (sel == null) {
            setStatus("No model. Push a .gguf to " + dir.getAbsolutePath());
            return;
        }
        final String name = sel.toString();
        final int nth = intOf(threads, 2);
        final boolean follow = adapt.isChecked();
        final boolean half = kv16.isChecked();
        setMode(Mode.LOADING);
        setStatus("Loading " + name + " ...");
        worker.execute(() -> {
            try {
                if (handle != 0) {
                    Engine.free(handle);
                    handle = 0;
                }
                int[] big = DeviceStats.bigCores();
                // Pin to the fastest cores when the threads fit on them (2 A78 on the G54); otherwise leave the
                // placement to the scheduler.
                int[] cpus = nth <= big.length ? Arrays.copyOfRange(big, big.length - nth, big.length) : null;
                long t0 = SystemClock.elapsedRealtime();
                handle = Engine.load(new File(dir, name).getAbsolutePath(), nth, cpus, 2048, follow, half);
                loadedName = name;
                String info = Engine.info(handle);
                appLog("loaded " + name + " in " + (SystemClock.elapsedRealtime() - t0) + " ms: " + info);
                appLog("state: " + Engine.openState(handle, new File(getNoBackupFilesDir(), "session.kv").getAbsolutePath()));
                appLog("memory after load: " + memoryLine());
                ui.post(() -> setStatus(info));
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

    private void startGenerate() {
        if (mode != Mode.IDLE) return;
        if (handle == 0) {
            setStatus("Load a model first.");
            return;
        }
        final String user = prompt.getText().toString();
        final int n = intOf(maxNew, 256);
        final boolean chat = chatFormat.isChecked();
        stopRequested = false;
        setMode(Mode.GENERATING);
        keepScreenOn(true);
        output.setText("");
        worker.execute(() -> {
            try {
                ExitLog.setState(this, "generating with " + loadedName);
                String p = chat ? Engine.chatPrompt(handle, user) : user;
                StringBuilder text = new StringBuilder();
                boolean resume = loadedName.equals(chat().getString("model", null)) && user.equals(chat().getString("prompt", null))
                        && chat == chat().getBoolean("fmt", true);
                markRunning(loadedName, user, n, chat);
                double[] r = Engine.generate(handle, p, n, resume, DeviceStats.systemMemory(this)[1] << 10, utf8 -> {
                    String s = new String(utf8, StandardCharsets.UTF_8);
                    text.append(s);
                    ui.post(() -> output.append(s));
                    return !stopRequested;
                });
                String stats = String.format(Locale.US, "prompt %d tok, %.1f tok/s | wrote %d tok, %.1f tok/s",
                        (int) r[0], r[0] / r[1], (int) r[2], r[3] > 0 ? (r[2] - r[5]) / r[3] : 0.0)
                        + (r[4] > 0 ? String.format(Locale.US, " | went on after an interruption: %d prompt + %d written tokens back in %.0f ms",
                                (int) r[4], (int) r[5], r[6]) : "")
                        + String.format(Locale.US, " | %d saves, %.1f ms each", (int) r[7], r[7] > 0 ? r[8] / r[7] : 0.0);
                markEnded();
                appLog("output: " + text.toString().replace("\n", "\\n"));
                appLog("generate: " + stats);
                String mem = Engine.memoryEvents(handle);
                if (!mem.isEmpty()) appLog(mem.replace("\n", "; "));
                appLog("memory after generate: " + memoryLine());
                ui.post(() -> setStatus(Engine.info(handle) + "\n" + stats));
            } catch (RuntimeException e) {
                markEnded();
                fail("generate", e);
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
        if (handle == 0) {
            setStatus("Load a model first.");
            return;
        }
        final int mins = intOf(minutes, 20), wait = intOf(delay, 0), pp = intOf(ppTokens, 128), tg = intOf(tgTokens, 128);
        stopRequested = false;
        setMode(Mode.SUSTAINED);
        keepScreenOn(true);
        if (background.isChecked()) RunService.start(this, "Sustained test: " + loadedName);
        sustainLog.setText("");
        final int[] big = DeviceStats.bigCores();
        final int clockCpu = big.length > 0 ? big[big.length - 1] : DeviceStats.cpuCount() - 1;
        worker.execute(() -> {
            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            File csv = new File(dir, "sustained_" + stamp + "_" + loadedName.replace(".gguf", "") + ".csv");
            for (int s = wait; s > 0 && !stopRequested; s--) {
                final int left = s;
                ui.post(() -> setStatus("Sustained test starts in " + left + " s (unplug now if testing on battery)"));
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
            List<double[]> rows = new ArrayList<>();
            try (FileWriter w = new FileWriter(csv)) {
                w.write("t_sec,tg_tps,pp_tps,thermal_status,thermal_headroom,battery_c,cpu" + clockCpu
                        + "_khz_avg,cpu" + clockCpu + "_khz_min,plugged,battery_pct,cpu_plans,cpu_plan,engine_top_khz,engine_max_khz,"
                        + "rss_anon_mb,rss_file_mb,swap_mb,majflt_per_s,engine_buffers_mb,sys_avail_mb,sys_low_memory\n");
                appLog("sustained start: " + loadedName + ", " + mins + " min, pp " + pp + " tg " + tg + " -> " + csv.getName());
                long t0 = SystemClock.elapsedRealtime();
                String lastPlan = null;
                ui.post(() -> setStatus("Sustained test running: " + csv.getName()));
                while (!stopRequested) {
                    long el = (SystemClock.elapsedRealtime() - t0) / 1000;
                    if (el >= mins * 60L) break;
                    ExitLog.setState(this, "sustained " + loadedName + " t=" + el + "s");
                    khzSum.set(0);
                    khzN.set(0);
                    khzMin.set(Long.MAX_VALUE);
                    double[] r = Engine.bench(handle, pp, tg);
                    DeviceStats.Battery b = DeviceStats.battery(this);
                    int st = DeviceStats.thermalStatus(this);
                    float head = DeviceStats.thermalHeadroom(this);
                    long n = khzN.get();
                    long avg = n > 0 ? khzSum.get() / n : -1, min = n > 0 ? khzMin.get() : -1;
                    String plan = Engine.cpuPlan(handle);
                    int plans = Engine.cpuReplans(handle);
                    if (!plan.equals(lastPlan)) {  // a re-plan, or the decode tuner dropped or restored a core
                        appLog("cpu plan at " + el + " s: " + plan);
                        lastPlan = plan;
                    }
                    long[] clk = Engine.clock(handle);
                    long[] mem = Engine.memory(handle);
                    long[] sys = DeviceStats.systemMemory(this);
                    String line = String.format(Locale.US, "%d,%.2f,%.2f,%d,%.3f,%.1f,%d,%d,%s,%d,%d,\"%s\",%d,%d", el, r[1], r[0], st, head,
                            b.tempC, avg, min, b.plugged, b.pct, plans, plan.replace(" | plans " + plans, ""), clk[0], clk[1])
                            + String.format(Locale.US, ",%d,%d,%d,%.1f,%.1f,%d,%d", mem[0] >> 10, mem[1] >> 10, mem[2] >> 10,
                                    mem[4] / 1000.0, mem[5] / 1048576.0, sys[0], sys[2]);
                    w.write(line + "\n");
                    w.flush();
                    rows.add(new double[] {r[1], r[0]});
                    String shown = String.format(Locale.US, "%4ds  write %5.2f  prompt %6.2f tok/s  %4d MHz  bat %.1f C  status %d%s",
                            el, r[1], r[0], avg / 1000, b.tempC, st, "no".equals(b.plugged) ? "  (battery)" : "");
                    ui.post(() -> sustainLog.append(shown + "\n"));
                }
                String sum = summary(rows);
                appLog("sustained end: " + sum);
                ui.post(() -> setStatus("Sustained test done: " + csv.getName() + "\n" + sum));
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
            setStatus(what + " failed: " + e.getMessage());
            keepScreenOn(false);
            RunService.stop(this);
            setMode(Mode.IDLE);
        });
    }

    // ------------------------------------------------------------------------------------------------ helpers

    /** Our process's memory (kernel accounting) and Android's view of the system's, in one line for app_log. */
    private String memoryLine() {
        long[] sys = DeviceStats.systemMemory(this);
        String s = String.format(Locale.US, "system avail %d MB (threshold %d, low %b)", sys[0], sys[1], sys[2] == 1);
        if (handle == 0) return s;
        long[] m = Engine.memory(handle);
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

    private void setStatus(String s) {
        status.setText(s);
    }

    /** Buttons follow the mode: while something runs, only its own Stop button is live. Main thread only. */
    private void setMode(Mode m) {
        mode = m;
        loadBtn.setEnabled(m == Mode.IDLE);
        genBtn.setText(m == Mode.GENERATING ? "Stop" : "Generate");
        genBtn.setEnabled(m == Mode.IDLE || m == Mode.GENERATING);
        sustainBtn.setText(m == Mode.SUSTAINED ? "Stop test" : "Start sustained test");
        sustainBtn.setEnabled(m == Mode.IDLE || m == Mode.SUSTAINED);
    }

    private void refreshModels() {
        List<String> names = new ArrayList<>();
        File[] files = dir.listFiles();
        if (files != null)
            for (File f : files)
                if (f.getName().endsWith(".gguf")) names.add(f.getName());
        names.sort(null);
        models.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, names));
        if (names.isEmpty()) setStatus("No model. Push a .gguf to " + dir.getAbsolutePath());
    }

    private void selectModel(String name) {
        for (int i = 0; i < models.getCount(); i++)
            if (models.getItemAtPosition(i).toString().equals(name)) models.setSelection(i);
    }

    private static int intOf(EditText e, int def) {
        try {
            return Integer.parseInt(e.getText().toString().trim());
        } catch (NumberFormatException ex) {
            return def;
        }
    }

    // ------------------------------------------------------------------------------------------------ layout

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private TextView label(String s, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s);
        if (bold) {
            t.setTypeface(Typeface.DEFAULT_BOLD);
            t.setPadding(0, dp(16), 0, dp(4));
        }
        return t;
    }

    private EditText number(String hint, int value) {
        EditText e = new EditText(this);
        e.setInputType(InputType.TYPE_CLASS_NUMBER);
        e.setHint(hint);
        e.setText(String.valueOf(value));
        e.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        return e;
    }

    private LinearLayout row(View... views) {
        LinearLayout r = new LinearLayout(this);
        r.setOrientation(LinearLayout.HORIZONTAL);
        for (View v : views) r.addView(v);
        return r;
    }

    private void buildUi() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(16), dp(16), dp(16), dp(16));

        status = label("", false);
        status.setTextIsSelectable(true);
        col.addView(status);

        col.addView(label("Model", true));
        models = new Spinner(this);
        col.addView(models);
        threads = number("threads", 2);
        loadBtn = new Button(this);
        loadBtn.setText("Load");
        loadBtn.setOnClickListener(v -> load(null));
        Button rescan = new Button(this);
        rescan.setText("Rescan");
        rescan.setOnClickListener(v -> refreshModels());
        col.addView(row(label("Threads ", false), threads, loadBtn, rescan));
        adapt = new CheckBox(this);
        adapt.setText("Follow the fast cores (re-plan threads when Android moves the app)");
        adapt.setChecked(true);
        col.addView(adapt);
        kv16 = new CheckBox(this);
        kv16.setText("KV cache in FP16 (half the memory)");
        kv16.setChecked(true);
        col.addView(kv16);

        col.addView(label("Chat (greedy)", true));
        prompt = new EditText(this);
        prompt.setHint("Message");
        prompt.setText("What is the capital of France?");
        prompt.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        col.addView(prompt);
        chatFormat = new CheckBox(this);
        chatFormat.setText("Chat format");
        chatFormat.setChecked(true);
        maxNew = number("max tokens", 256);
        genBtn = new Button(this);
        genBtn.setText("Generate");
        genBtn.setOnClickListener(v -> {
            if (mode == Mode.GENERATING) {
                stopRequested = true;
                if (handle != 0) Engine.stop(handle);
            } else {
                startGenerate();
            }
        });
        col.addView(row(chatFormat, label(" max ", false), maxNew, genBtn));
        output = label("", false);
        output.setTextIsSelectable(true);
        output.setTextSize(16);
        col.addView(output);

        col.addView(label("Sustained test", true));
        minutes = number("minutes", 20);
        delay = number("delay s", 0);
        ppTokens = number("prompt tok", 128);
        tgTokens = number("write tok", 128);
        col.addView(row(label("min ", false), minutes, label(" delay s ", false), delay));
        col.addView(row(label("prompt ", false), ppTokens, label(" write ", false), tgTokens));
        sustainBtn = new Button(this);
        sustainBtn.setText("Start sustained test");
        sustainBtn.setOnClickListener(v -> {
            if (mode == Mode.SUSTAINED) stopRequested = true;
            else startSustained();
        });
        background = new CheckBox(this);
        background.setText("Keep running with the screen off / app in background");
        background.setChecked(true);
        col.addView(background);
        col.addView(sustainBtn);
        sustainLog = label("", false);
        sustainLog.setTypeface(Typeface.MONOSPACE);
        sustainLog.setTextSize(11);
        col.addView(sustainLog);

        col.addView(label("Process exits (Android's record)", true));
        exits = label("", false);
        exits.setTextSize(12);
        col.addView(exits);
        col.addView(label("Files: " + dir.getAbsolutePath(), false));

        ScrollView sv = new ScrollView(this);
        sv.addView(col);
        setContentView(sv);
    }
}
