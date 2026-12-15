package dev.mie.testapp;

/** The mie engine through JNI. A handle is used from one thread at a time; {@link #stop} may come from any thread. */
final class Engine {
    static {
        System.loadLibrary("mie_jni");
    }

    /** Receives generated text as UTF-8 (whole characters only); returns false to stop generating. */
    interface TextSink {
        boolean onText(byte[] utf8);
    }

    private Engine() {}

    /** Memory-maps the model and builds a session. cpus may be null (no pinning). Throws RuntimeException. */
    static native long load(String path, int threads, int[] cpus, int nCtx);

    static native void free(long h);

    static native void stop(long h);

    static native String info(long h);

    /** The user's message in the model's chat format (ChatML, Llama 3 or Gemma, from its vocabulary). */
    static native String chatPrompt(long h, String user);

    /** Greedy generation from a fresh context: {prompt tokens, prefill s, generated tokens, decode s}. */
    static native double[] generate(long h, String prompt, int nNew, TextSink sink);

    /** mie_bench's measurement: {prompt tok/s, generation tok/s} for random tokens. */
    static native double[] bench(long h, int nPrompt, int nGen);
}
