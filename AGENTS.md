# Project context for coding agents

Submission deadline: 22 Nov 2026. Deliverables: source code, application,
demo video, technical report.

## Goal
Offline Android app that inspects pharmaceutical tablets and capsules,
detects surface defects, scores severity, advises the operator with a Llama
model, and logs results. No cloud calls at run time.

## Hard rules
1. Advisory model is a Llama-family model (Llama 3.2 1B Instruct) deployed
   with ExecuTorch. Do not replace it with llama.cpp or another LLM in the app.
2. Vision (ONNX Runtime) and advisory (ExecuTorch) are separate pipelines.
   Keep them separate in code and docs.
3. Llama never makes the final decision. The SOP rule table in
   `advisory/sop_rules.json` overrides Llama output. Validate every Llama
   output against `advisory/llama_output_schema.json`.
4. Detector: EfficientAD-S via anomalib, trained on defect-free images only.
5. Datasets are public (MVTec AD pill and capsule, PharmaVision, pillQC).
   MVTec data is non-commercial. Never commit datasets or model files.
6. Threshold values in `sop_rules.json` are placeholders until calibrated.
7. Datasets and models are outside this folder. Read their paths from the
   environment (`TABLET_DATA`), never hard-code absolute paths.

## Layout
training/ export/ advisory/ android/ benchmarks/ docs/ scripts/

## Working style
Plan first, keep changes small, and explain what changed. Do not delete files
without asking.
