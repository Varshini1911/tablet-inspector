# ExecuTorch and ONNX Runtime ship their own JNI; keep their classes.
-keep class org.pytorch.executorch.** { *; }
-keep class ai.onnxruntime.** { *; }
