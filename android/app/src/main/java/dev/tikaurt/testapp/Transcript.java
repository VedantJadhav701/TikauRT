// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt.testapp;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;

/**
 * The questions and answers on screen, kept in the app's private storage so they are still there after the app was closed.
 * The model gets them with every new question (see NativeEngine.generate), so what is on screen is what it can refer to.
 */
final class Transcript {
    enum State { RUNNING, DONE, STOPPED, INTERRUPTED, FAILED }

    static final class Entry {
        String question = "", answer = "", note = "";
        State state = State.RUNNING;
        int knot = -1;  // character of the answer where it went on after an interruption
        int seen = -1;  // how many earlier entries the model had in view; -1: not part of the chat (test from adb)

        /** Has an answer the next questions can refer to. */
        boolean counts() {
            return !answer.isEmpty() && (state == State.DONE || state == State.STOPPED);
        }
    }

    private static final int KEEP = 40;

    final List<Entry> entries = new ArrayList<>();
    private final File file;

    Transcript(File file) {
        this.file = file;
        if (!file.exists()) return;
        try {
            JSONArray a = new JSONArray(new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8));
            for (int i = 0; i < a.length(); i++) {
                JSONObject o = a.getJSONObject(i);
                Entry e = new Entry();
                e.question = o.getString("q");
                e.answer = o.getString("a");
                e.note = o.getString("note");
                e.knot = o.getInt("knot");
                e.seen = o.optInt("seen", -1);
                e.state = State.valueOf(o.getString("state"));
                entries.add(e);
            }
        } catch (IOException | JSONException | IllegalArgumentException ignored) {  // unreadable: start empty
            entries.clear();
        }
    }

    Entry last() {
        return entries.isEmpty() ? null : entries.get(entries.size() - 1);
    }

    /** Adds a question; the oldest one goes when there are too many. Main thread, and not while an answer is written. */
    void add(Entry e) {
        entries.add(e);
        if (entries.size() > KEEP) entries.remove(0);
    }

    synchronized void save() {
        try {
            JSONArray a = new JSONArray();
            for (Entry e : entries)
                a.put(new JSONObject().put("q", e.question).put("a", e.answer).put("note", e.note).put("knot", e.knot)
                        .put("seen", e.seen)
                        .put("state", e.state.name()));
            File tmp = new File(file.getPath() + ".new");
            Files.write(tmp.toPath(), a.toString().getBytes(StandardCharsets.UTF_8));
            Files.move(tmp.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException | JSONException ignored) {
        }
    }
}
