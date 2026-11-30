# On-device benchmarks

These numbers must be measured on the actual Galaxy S26 Ultra; the sandbox used
for development has no device. Record them here, then paste the summary into
`docs/REPORT.md`.

## What to measure

| Metric | How |
| --- | --- |
| Detector latency | `detectionMs` shown in the result card, 50 captures |
| Advisory latency | `advisoryMs` (Llama ready vs template mode) |
| End-to-end latency | `totalMs`, same 50 captures |
| Temperature | `adb shell dumpsys thermalservice` before/after 10 minutes |
| Peak memory | `adb shell dumpsys meminfo com.pharmavision.inspector` |
| Battery | `adb shell dumpsys batterystats --charged com.pharmavision.inspector` |
| Model load time | timestamp logs around `LlamaAdvisor.prepare()` |

## Protocol

1. Charge to 100 %, disable battery saver, fix screen brightness at 50 %.
2. Put the phone in the cradle, lock exposure and white balance in the camera
   app once, then launch the inspector.
3. Warm up: 5 captures (discard).
4. Template mode: 50 captures with the model folder absent.
5. Llama mode: push the model, wait for **Llama ready**, 50 captures.
6. Export the CSV; it contains per-unit `latency_ms` for the audit trail.
7. After 10 minutes of continuous use, record temperature and `meminfo`.

## Results template

| Run | P50 | P95 | Mean | Notes |
| --- | --- | --- | --- | --- |
| Detection | | | | ONNX Runtime, 256×256 |
| Advice (template) | | | | no model |
| Advice (Llama) | | | | ExecuTorch INT4 |
| End-to-end | | | | camera → verdict |

Peak RSS: ______ MB  
Battery delta over 10 min: ______ %  
Battery temperature: ______ °C  

## Pull the audit CSV

```bash
adb pull /sdcard/Android/data/com.pharmavision.inspector/files/exports/ \
  benchmarks/exports/
```
