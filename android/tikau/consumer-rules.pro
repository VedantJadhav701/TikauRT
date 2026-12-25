# Looked up by name from native code.
-keep class dev.tikaurt.NativeEngine { *; }
-keep interface dev.tikaurt.NativeEngine$TextSink { *; }
-keepclassmembers class * implements dev.tikaurt.NativeEngine$TextSink { boolean onText(byte[]); }
-keep interface dev.tikaurt.NativeEngine$Progress { *; }
-keepclassmembers class * implements dev.tikaurt.NativeEngine$Progress { boolean onProgress(long, long); }
