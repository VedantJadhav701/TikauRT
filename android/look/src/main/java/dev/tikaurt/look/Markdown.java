// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.look;

import android.graphics.Typeface;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BulletSpan;
import android.text.style.LeadingMarginSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The Markdown small models write: headings, lists, tables, bold, italic, code. Anything else stays as it is. Works on
 * unfinished text too, so an answer can be shown while it is written.
 */
public final class Markdown {
    private static final Pattern HEADING = Pattern.compile("^#{1,6}\\s+(.*)$");
    private static final Pattern BULLET = Pattern.compile("^(\\s*)[-*+]\\s+(.*)$");
    private static final Pattern NUMBER = Pattern.compile("^(\\s*)(\\d{1,3}[.)])\\s+(.*)$");

    private static final Pattern RULE = Pattern.compile("^\\s*\\|[-:| ]*-[-:| ]*$");

    private Markdown() {}

    public static CharSequence show(String src, Ui u) {
        SpannableStringBuilder out = new SpannableStringBuilder();
        boolean code = false, first = true, gap = true;
        String[] lines = src.split("\n", -1), head = null;
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i];
            if (line.trim().startsWith("```")) {
                code = !code;
                continue;
            }
            if (!code && line.trim().isEmpty()) {  // one empty line between paragraphs, none at the ends
                gap = true;
                head = null;
                continue;
            }
            boolean cells = !code && line.trim().startsWith("|");
            if (cells && i + 1 < lines.length && RULE.matcher(lines[i + 1]).matches()) {
                head = cells(line);
                i++;
                continue;
            }
            if (gap && !first) out.append('\n');
            gap = false;
            if (!first) out.append('\n');
            first = false;
            int start = out.length();
            Matcher m;
            if (cells && head != null) {
                row(out, head, cells(line), u);
                gap = true;
            } else if (code) {
                out.append(line);
                mono(out, start);
            } else if ((m = HEADING.matcher(line)).matches()) {
                inline(out, m.group(1).replace("**", ""));
                span(out, new StyleSpan(Typeface.BOLD), start);
            } else if ((m = BULLET.matcher(line)).matches()) {
                inline(out, m.group(2));
                int in = indent(m.group(1), u);
                if (in > 0) span(out, new LeadingMarginSpan.Standard(in), start);
                span(out, new BulletSpan(u.dp(12), u.ink2, u.dp(2.5f)), start);
            } else if ((m = NUMBER.matcher(line)).matches()) {
                out.append(m.group(2)).append(' ');
                inline(out, m.group(3));
                int in = indent(m.group(1), u);
                span(out, new LeadingMarginSpan.Standard(in, in + u.dp(20)), start);
            } else {
                inline(out, line);
            }
        }
        return out;
    }

    private static String[] cells(String line) {
        String[] c = line.trim().replaceAll("^\\||\\|$", "").split("\\|", -1);
        for (int i = 0; i < c.length; i++) c[i] = c[i].trim();
        return c;
    }

    /** A table row as a small list, since columns do not fit a phone: the first cell, then "column: cell" for the others. */
    private static void row(SpannableStringBuilder out, String[] head, String[] cell, Ui u) {
        int start = out.length();
        inline(out, cell[0].replace("**", ""));
        span(out, new StyleSpan(Typeface.BOLD), start);
        for (int i = 1; i < cell.length; i++) {
            if (cell[i].isEmpty()) continue;
            out.append('\n');
            start = out.length();
            inline(out, (i < head.length && !head[i].isEmpty() ? head[i].replace("**", "") + ": " : "") + cell[i]);
            span(out, new BulletSpan(u.dp(12), u.ink2, u.dp(2.5f)), start);
        }
    }

    private static int indent(String spaces, Ui u) {
        return u.dp(Math.min(3, spaces.length() / 2) * 16);
    }

    private static void inline(SpannableStringBuilder out, String s) {
        int bold = -1;
        for (int i = 0; i < s.length(); ) {
            char c = s.charAt(i);
            if (s.startsWith("**", i)) {  // left open at the end of a line: bold up to there
                if (bold < 0) bold = out.length();
                else {
                    span(out, new StyleSpan(Typeface.BOLD), bold);
                    bold = -1;
                }
                i += 2;
                continue;
            }
            int end = c == '`' || c == '*' ? s.indexOf(c, i + 1) : -1;
            boolean italic = c == '*' && end > i + 1 && s.charAt(i + 1) != ' ' && s.charAt(end - 1) != ' ' && !s.startsWith("**", end);
            if (end > i + 1 && (c == '`' || italic)) {
                int start = out.length();
                out.append(s, i + 1, end);
                if (italic) span(out, new StyleSpan(Typeface.ITALIC), start);
                else mono(out, start);
                i = end + 1;
            } else {
                out.append(c);
                i++;
            }
        }
        if (bold >= 0) span(out, new StyleSpan(Typeface.BOLD), bold);
    }

    private static void mono(SpannableStringBuilder out, int start) {
        span(out, new TypefaceSpan("monospace"), start);
        span(out, new RelativeSizeSpan(0.9f), start);
    }

    private static void span(SpannableStringBuilder out, Object what, int start) {
        if (out.length() > start) out.setSpan(what, start, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
    }
}
