# Looked up by name from native code.
-keep class dev.mie.NativeEngine { *; }
-keep interface dev.mie.NativeEngine$TextSink { *; }
-keepclassmembers class * implements dev.mie.NativeEngine$TextSink { boolean onText(byte[]); }
