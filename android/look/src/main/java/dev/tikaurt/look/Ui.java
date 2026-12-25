// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.look;

import android.app.Activity;
import android.app.Dialog;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.os.Build;
import android.text.Layout;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.Switch;
import android.widget.TextView;

import java.util.List;
import java.util.Locale;
import java.util.function.Consumer;
import java.util.function.IntConsumer;

/**
 * The app's few building blocks, in platform widgets. Colours are read once: after a switch between light and dark, make
 * a new Ui and build the screen again. Nothing here animates by itself: a running animation takes time from the model.
 */
public final class Ui {
    public static final int MATCH = ViewGroup.LayoutParams.MATCH_PARENT, WRAP = ViewGroup.LayoutParams.WRAP_CONTENT;
    public static final int REGULAR = 400, MEDIUM = 500, BOLD = 600;

    public final Activity a;
    private final Typeface face;
    public final int ground, surface, ink, ink2, line, accent, onAccent, wash, knot, warn;

    public Ui(Activity a) {
        this(a, Typeface.DEFAULT);
    }

    public Ui(Activity a, Typeface face) {
        this.a = a;
        this.face = face;
        ground = a.getColor(R.color.ground);
        surface = a.getColor(R.color.surface);
        ink = a.getColor(R.color.ink);
        ink2 = a.getColor(R.color.ink2);
        line = a.getColor(R.color.line);
        accent = a.getColor(R.color.accent);
        onAccent = a.getColor(R.color.on_accent);
        wash = a.getColor(R.color.wash);
        knot = a.getColor(R.color.knot);
        warn = a.getColor(R.color.warn);
    }

    public int dp(float v) {
        return Math.round(v * a.getResources().getDisplayMetrics().density);
    }

    public static LinearLayout.LayoutParams size(int w, int h, float weight) {
        return new LinearLayout.LayoutParams(w, h, weight);
    }

    public LinearLayout.LayoutParams wide(float top, float bottom) {
        LinearLayout.LayoutParams p = size(MATCH, WRAP, 0);
        p.setMargins(0, dp(top), 0, dp(bottom));
        return p;
    }

    public LinearLayout box(int orientation) {
        LinearLayout l = new LinearLayout(a);
        l.setOrientation(orientation);
        if (orientation == LinearLayout.HORIZONTAL) l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }

    // ------------------------------------------------------------------------------------------------ text

    public <T extends TextView> T style(T t, float sp, int color, int weight) {
        t.setTextSize(sp);
        t.setTextColor(color);
        t.setTypeface(Typeface.create(face, weight, false));
        return t;
    }

    public TextView text(String s, float sp, int color, int weight) {
        TextView t = style(new TextView(a), sp, color, weight);
        t.setText(s);
        t.setLineSpacing(0, sp < 20 ? 1.15f : 1.05f);
        return t;
    }

    public TextView heading(String s) {
        TextView t = text(s, 16, accent, BOLD);
        t.setAccessibilityHeading(true);
        return t;
    }

    // ------------------------------------------------------------------------------------------------ surfaces, controls

    public GradientDrawable round(int fill, float radius) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radius));
        return d;
    }

    /** d (may be null) with a touch ripple of the given corner radius. */
    public Drawable touch(Drawable d, float radius, int tint) {
        return new RippleDrawable(ColorStateList.valueOf(tint & 0x00FFFFFF | 0x2E000000), d, round(0xFFFFFFFF, radius));
    }

    public Button button(String s, boolean primary, Runnable act) {
        Button b = style(new Button(a), 15, primary ? onAccent : accent, BOLD);
        b.setText(s);
        b.setAllCaps(false);
        b.setStateListAnimator(null);
        b.setMinHeight(dp(48));
        b.setMinimumHeight(dp(48));
        b.setPadding(dp(20), 0, dp(20), 0);
        b.setBackground(touch(round(primary ? accent : wash, 24), 24, primary ? onAccent : accent));
        b.setOnClickListener(v -> act.run());
        return b;
    }

    public ImageButton icon(int res, String what, int color, Runnable act) {
        ImageButton b = new ImageButton(a);
        b.setImageResource(res);
        b.setImageTintList(ColorStateList.valueOf(color));
        b.setContentDescription(what);
        b.setTooltipText(what);
        b.setBackground(touch(null, 24, color));
        b.setLayoutParams(size(dp(48), dp(48), 0));
        b.setOnClickListener(v -> act.run());
        return b;
    }

    public View rule() {
        View v = new View(a);
        v.setBackgroundColor(line);
        v.setLayoutParams(size(MATCH, Math.max(1, dp(0.75f)), 0));
        return v;
    }

    /** Label with an explanation on the left, a control on the right. */
    public LinearLayout row(String label, String hint, View control) {
        LinearLayout r = box(LinearLayout.HORIZONTAL), words = box(LinearLayout.VERTICAL);
        r.setMinimumHeight(dp(64));
        r.setPadding(0, dp(10), 0, dp(10));
        words.addView(text(label, 16, ink, REGULAR));
        if (hint != null) words.addView(text(hint, 14, ink2, REGULAR), wide(2, 0));
        words.setPadding(0, 0, dp(16), 0);
        r.addView(words, size(0, WRAP, 1));
        if (control != null) r.addView(control);
        return r;
    }

    public LinearLayout toggle(String label, String hint, boolean on, Consumer<Boolean> set) {
        Switch s = new Switch(a);
        s.setChecked(on);
        int[][] states = {{android.R.attr.state_checked}, {}};
        s.setThumbTintList(new ColorStateList(states, new int[] {accent, ink2}));
        s.setTrackTintList(new ColorStateList(states, new int[] {accent & 0x00FFFFFF | 0x66000000, line}));
        s.setOnCheckedChangeListener((v, c) -> set.accept(c));
        LinearLayout r = row(label, hint, s);
        s.setContentDescription(label);
        r.setOnClickListener(v -> s.toggle());
        return r;
    }

    /** A number changed in steps; values set from outside may lie between the steps. */
    public LinearLayout stepper(String label, String hint, int value, int[] steps, String unit, IntConsumer set) {
        LinearLayout c = box(LinearLayout.HORIZONTAL);
        TextView shown = text("", 16, ink, MEDIUM);
        shown.setGravity(Gravity.CENTER);
        shown.setMinWidth(dp(68));
        int[] now = {value};
        ImageButton[] b = new ImageButton[2];
        Runnable draw = () -> {
            shown.setText(String.format(Locale.US, "%d%s", now[0], unit));
            b[0].setEnabled(now[0] > steps[0]);
            b[1].setEnabled(now[0] < steps[steps.length - 1]);
            for (ImageButton x : b) x.setImageAlpha(x.isEnabled() ? 255 : 80);
        };
        b[0] = icon(R.drawable.ic_minus, "Less: " + label, accent, () -> {
            for (int i = steps.length - 1; i >= 0; i--) if (steps[i] < now[0]) { now[0] = steps[i]; break; }
            draw.run();
            set.accept(now[0]);
        });
        b[1] = icon(R.drawable.ic_plus, "More: " + label, accent, () -> {
            for (int s : steps) if (s > now[0]) { now[0] = s; break; }
            draw.run();
            set.accept(now[0]);
        });
        draw.run();
        c.addView(b[0]);
        c.addView(shown);
        c.addView(b[1]);
        return row(label, hint, c);
    }

    // ------------------------------------------------------------------------------------------------ windows

    /** Keep v's content clear of the system bars and the keyboard (before Android 11 the system does it). */
    public static void insets(View v) {
        v.setOnApplyWindowInsetsListener((w, in) -> {
            if (Build.VERSION.SDK_INT < 30) return in;
            android.graphics.Insets i = in.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout()
                    | WindowInsets.Type.ime());
            w.setPadding(i.left, i.top, i.right, i.bottom);
            return WindowInsets.CONSUMED;
        });
    }

    /** A sheet at the bottom of the screen. */
    public Dialog sheet(View content) {
        Dialog d = new Dialog(a, R.style.Sheet);
        GradientDrawable g = round(surface, 0);
        float r = dp(24);
        g.setCornerRadii(new float[] {r, r, r, r, 0, 0, 0, 0});
        content.setBackground(g);
        content.setPadding(dp(24), dp(24), dp(24), dp(16));
        d.setContentView(content);
        Window w = d.getWindow();
        w.setLayout(MATCH, WRAP);
        w.setGravity(Gravity.BOTTOM);
        if (Build.VERSION.SDK_INT >= 30) {
            w.setDecorFitsSystemWindows(false);
            WindowManager.LayoutParams p = w.getAttributes();
            p.setFitInsetsTypes(0);
            w.setAttributes(p);
            content.setOnApplyWindowInsetsListener((v, in) -> {
                v.setPadding(dp(24), dp(24), dp(24), dp(20) + in.getInsets(WindowInsets.Type.navigationBars()).bottom);
                return in;
            });
        }
        return d;
    }

    // ------------------------------------------------------------------------------------------------ the thread

    /**
     * An answer with its thread: a line down the left side. Where the answer was cut off and went on later, the line has a gap
     * with a knot in it.
     */
    public static final class Answer extends TextView {
        private final Ui u;
        private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        private int knotAt = -1;
        private boolean live = true;

        public Answer(Ui u) {
            super(u.a);
            this.u = u;
            u.style(this, 16, u.ink, REGULAR);
            setLineSpacing(0, 1.28f);
            setPadding(u.dp(20), 0, 0, 0);
            p.setStrokeCap(Paint.Cap.ROUND);
            p.setStrokeWidth(u.dp(2.5f));
        }

        /** at: character of the shown text where it went on, or -1. */
        public void knot(int at) {
            knotAt = at;
            invalidate();
        }

        /** Whether the text on the line is there yet (a pale line until then). */
        public void live(boolean on) {
            live = on;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas c) {
            float x = u.dp(6), top = u.dp(4), end = getHeight() - u.dp(4);
            p.setColor(live ? u.accent : u.line);
            Layout l = getLayout();
            if (knotAt >= 0 && l != null && getText().length() > 0) {
                int row = l.getLineForOffset(Math.min(knotAt, getText().length()));
                float y = getTotalPaddingTop() + (l.getLineTop(row) + l.getLineBottom(row)) / 2f, gap = u.dp(9);
                if (y - gap > top) c.drawLine(x, top, x, y - gap, p);
                if (y + gap < end) c.drawLine(x, y + gap, x, end, p);
                p.setColor(u.knot);
                c.drawCircle(x, y, u.dp(4), p);
            } else {
                c.drawLine(x, top, x, end, p);
            }
            super.onDraw(c);
        }
    }

    /** Writing speed over the time of a test, from zero, so that a loss looks as large as it is. */
    public static final class SpeedChart extends View {
        private final Ui u;
        private final List<double[]> rows;  // {tok/s written, tok/s prompt, seconds}
        private final int seconds;
        private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);

        public SpeedChart(Ui u, List<double[]> rows, int seconds) {
            super(u.a);
            this.u = u;
            this.rows = rows;
            this.seconds = Math.max(60, seconds);
            p.setTextSize(13 * u.a.getResources().getDisplayMetrics().density * u.a.getResources().getConfiguration().fontScale);
        }

        @Override
        protected void onDraw(Canvas c) {
            double top = 5;
            for (double[] r : rows) top = Math.max(top, r[0]);
            top = Math.ceil(top / 5) * 5;
            float left = p.measureText("000 "), x1 = getWidth() - u.dp(6), y0 = p.getTextSize(), y1 = getHeight() - 2 * p.getTextSize();
            p.setStyle(Paint.Style.FILL);
            p.setStrokeWidth(u.dp(0.75f));
            for (int i = 0; i <= 1; i++) {
                float y = i == 0 ? y1 : y0;
                p.setColor(u.line);
                c.drawLine(left, y, x1, y, p);
                p.setColor(u.ink2);
                c.drawText(String.valueOf(i == 0 ? 0 : (int) top), 0, y + p.getTextSize() * 0.35f, p);
            }
            c.drawText("0", left, getHeight() - p.getTextSize() * 0.4f, p);
            String end = seconds / 60 + " min";
            c.drawText(end, x1 - p.measureText(end), getHeight() - p.getTextSize() * 0.4f, p);
            Path path = new Path();
            float x = 0, y = 0;
            for (int i = 0; i < rows.size(); i++) {
                double[] r = rows.get(i);
                x = left + (float) Math.min(1, r[2] / seconds) * (x1 - left);
                y = y1 - (float) (r[0] / top) * (y1 - y0);
                if (i == 0) path.moveTo(x, y);
                else path.lineTo(x, y);
            }
            if (rows.isEmpty()) return;
            p.setColor(u.accent);
            p.setStyle(Paint.Style.STROKE);
            p.setStrokeWidth(u.dp(2));
            c.drawPath(path, p);
            p.setStyle(Paint.Style.FILL);
            c.drawCircle(x, y, u.dp(4), p);
        }
    }
}
