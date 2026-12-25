// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
package dev.tikaurt;

/**
 * The engine through JNI, for tests and special cases; apps use {@link Tikau}. A handle is used from one thread at a time;
 * {@link #stop} may come from any thread.
 */
public final class NativeEngine {
    static {
        System.loadLibrary("tikau_jni");
    }

    /** Receives generated text as UTF-8 (whole characters only); returns false to stop generating. */
    public interface TextSink {
        boolean onText(byte[] utf8);
    }

    /** Told how far a conversion is; returns false to stop it. */
    public interface Progress {
        boolean onProgress(long done, long total);
    }

    private NativeEngine() {}

    /** What is wrong with a JSON schema for {@link #generate}; "" if it can be used. */
    public static native String schemaError(String schema);

    /**
     * Converts a GGUF file into the layout the engine reads fastest, and checks the result. Returns false, and writes nothing,
     * if it already has that layout. Throws RuntimeException if it fails or is stopped; the new file may then be incomplete.
     */
    public static native boolean pack(String from, String to, Progress progress);

    /**
     * Memory-maps the model and builds a session. cpus may be null (no pinning). adapt: let the engine's CPU
     * governor keep the threads on the fastest cores Android allows (cpus is then ignored). kvF16: keep the KV cache
     * in FP16 (half the memory). Throws RuntimeException.
     */
    public static native long load(String path, int threads, int[] cpus, int nCtx, boolean adapt, boolean kvF16);

    /** The CPU governor's plan, e.g. "2 thread(s) on cpu7,6 (allowed 0-7) | plans 1"; "" without adapt. */
    public static native String cpuPlan(long h);

    /** Real clock of the cluster the engine runs on (last ~2 s): {top kHz, hardware max kHz, mean kHz}; 0 if unknown. */
    public static native long[] clock(long h);

    /**
     * The process's memory: {RssAnon kB, RssFile kB, VmSwap kB, major faults, major faults/s x1000, engine buffer
     * bytes}. RssFile is mostly the model's weights (a file mapping the kernel can drop and re-read); major faults
     * are such re-reads.
     */
    public static native long[] memory(long h);

    /** How many times the CPU governor has planned (the first plan counts). */
    public static native int cpuReplans(long h);

    public static native void free(long h);

    public static native void stop(long h);

    public static native String info(long h);

    /** Forget the conversation: nothing of it stays in memory or in the state file. */
    public static native void forget(long h);

    /**
     * Keep the session in this file, so an interrupted generation can go on after the app was killed. The file holds
     * the conversation: use the app's private, not-backed-up storage. Returns what was found, for the log.
     */
    public static native String openState(long h, String path);

    /**
     * For the time in the background: save the session and free nearly all memory, the model's pages included. Everything
     * comes back at the next generate. Returns whether a session was saved.
     */
    public static native boolean park(long h);

    /**
     * Generation, saved to the state file as it goes. temperature 0: always the most likely token; above, a random choice
     * among the likely ones that depends only on the seed (resume with the same values). repeatPenalty: 1 for none. schema:
     * null, or a JSON schema that the answer will fit. chat: question, answer, question, ..., question. The model
     * reads only what it does not hold yet; the oldest turns are left out when the chat is longer than its context.
     * format: use the model's chat format (ChatML, Llama 3 or Gemma, from its vocabulary); without it only the last
     * question counts. resume: go on with an interrupted run of the same chat (its text comes first). fresh: read everything
     * again. Returns {prompt tokens evaluated, prefill s, tokens written, decode s, prompt tokens restored, written tokens
     * restored, restore ms, saves, save ms, prompt tokens kept from the chat before, turns left out}. thresholdKb:
     * ActivityManager's low-memory threshold; the engine watches the phone's memory while it generates (see
     * memory_governor.h).
     */
    public static native double[] generate(long h, String[] chat, boolean format, int nNew, boolean resume, boolean fresh,
                                    float temperature, float repeatPenalty, long seed, String schema, long thresholdKb, TextSink sink);

    /** What the memory governor did during the last generate, one line per change; "" if nothing. */
    public static native String memoryEvents(long h);

    /**
     * What the state file has of an answer that was cut off, as UTF-8: empty if it holds no run of this chat, or only a
     * part of its prompt. The chat and nNew as for generate.
     */
    public static native byte[] unfinishedText(long h, String[] chat, int nNew);

    /** tikau_bench's measurement: {prompt tok/s, generation tok/s} for random tokens. */
    public static native double[] bench(long h, int nPrompt, int nGen);
}
