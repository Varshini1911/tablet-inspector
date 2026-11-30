import glob
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, '.')
from adapt_normalization import masked_pill  # noqa: E402

session = ort.InferenceSession("../data/exports_adapted/efficientad_pill_inline.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
names = [o.name for o in session.get_outputs()]


def score(path):
    image = masked_pill(Image.open(path))
    array = np.asarray(image, dtype=np.float32) / 255.0
    out = dict(zip(names, session.run(None, {input_name: np.transpose(array, (2, 0, 1))[None]})))
    return float(np.asarray(out["pred_score"]).ravel()[0])


good = sorted(glob.glob("../data/prepared/pill/test/good/*.png"))
values = np.asarray([score(f) for f in good])
print("good n", len(values), "p50", round(float(np.median(values)), 4),
      "p90", round(float(np.percentile(values, 90)), 4),
      "p99", round(float(np.percentile(values, 99)), 4),
      "max", round(float(values.max()), 4))
masked_pill(Image.open(good[0])).save("/tmp/masked_pill_new.png")
