"""Evaluate an exported EfficientAD ONNX on masked PharmaVision crops.

Thresholds are chosen on ``val/`` only; ``test/`` is reported with those fixed
thresholds, so the test numbers are an honest estimate.

Also writes a single-file ONNX (weights inlined, no external .data), which is
what the Android asset loader needs, plus a thresholds json in the app format.

Usage::

    python training/eval_pharmavision.py --onnx <exported.onnx>
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from common import EXPORTS_DIR, REPORTS_DIR, TABLET_DATA, save_json

DATA = TABLET_DATA / "prepared_pv" / "pharmavision"


def score_dir(session, folder: Path):
    names = [o.name for o in session.get_outputs()]
    input_name = session.get_inputs()[0].name
    scores, maps = [], []
    for path in sorted(glob.glob(str(folder / "*.png"))):
        x = np.asarray(Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) / 255
        out = dict(zip(names, session.run(None, {input_name: x.transpose(2, 0, 1)[None]})))
        scores.append(float(np.ravel(out["pred_score"])[0]))
        maps.append(np.ravel(out["anomaly_map"]))
    return np.array(scores), maps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=EXPORTS_DIR / "pharmavision" / "efficientad_pill_inline.onnx")
    args = parser.parse_args()

    import onnx
    import onnxruntime as ort

    model = onnx.load(str(args.onnx), load_external_data=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(args.out), save_as_external_data=False)
    print(f"[eval] single-file onnx -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    val_good, val_good_maps = score_dir(session, DATA / "val" / "good")
    val_bad, _ = score_dir(session, DATA / "val" / "defective")
    test_good, _ = score_dir(session, DATA / "test" / "good")
    test_bad, _ = score_dir(session, DATA / "test" / "defective")

    # Image threshold: best balanced accuracy on val.
    candidates = np.unique(np.concatenate([val_good, val_bad]))
    def balanced(t, good, bad):
        return 0.5 * ((good < t).mean() + (bad >= t).mean())
    image_thr = float(max(candidates, key=lambda t: balanced(t, val_good, val_bad)))
    # Map threshold: p99.9 of good-pill map values on val (as the app's Calibrator).
    map_thr = float(np.quantile(np.concatenate(val_good_maps), 0.999))

    def report(name, good, bad):
        y = np.r_[np.zeros(len(good)), np.ones(len(bad))]
        s = np.r_[good, bad]
        r = {
            "auroc": round(float(roc_auc_score(y, s)), 4),
            "good_accepted": f"{int((good < image_thr).sum())}/{len(good)}",
            "defective_flagged": f"{int((bad >= image_thr).sum())}/{len(bad)}",
            "balanced_accuracy": round(balanced(image_thr, good, bad), 4),
            "good_score_p50_p95": [round(float(np.median(good)), 3), round(float(np.quantile(good, 0.95)), 3)],
            "defective_score_p50": round(float(np.median(bad)), 3),
        }
        print(f"[eval] {name}: {r}")
        return r

    result = {
        "onnx": str(args.out),
        "image_threshold": image_thr,
        "map_threshold": map_thr,
        "val": report("val ", val_good, val_bad),
        "test": report("test", test_good, test_bad),
    }
    save_json(result, REPORTS_DIR / "pharmavision_eval.json")
    save_json(
        {
            "category": "pill",
            "source": "PharmaVision masked crops; thresholds chosen on val split",
            "image_threshold": round(image_thr, 6),
            "map_threshold": round(map_thr, 6),
            "test_auroc": result["test"]["auroc"],
        },
        args.out.parent / "thresholds_pill.json",
    )


if __name__ == "__main__":
    main()
