"""Print held-out metrics for the Scam Shield model (run from anywhere: python Spam_Detection/evaluate.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weekend_apps import scam_shield as ss  # noqa: E402

if __name__ == "__main__":
    t = ss.train()
    print(f"train={t.n_train} held-out={t.n_test} spam share in held-out={t.y_test.mean():.3f}")
    m = ss.metrics_at(t.y_test, t.p_test, 0.5)
    ap = ss.pr_curve(t.y_test, t.p_test)["average_precision"]
    print(f"threshold 0.5: precision={m['precision']:.3f} recall={m['recall']:.3f} "
          f"F1={m['f1']:.3f} accuracy={m['accuracy']:.3f} avg-precision={ap:.3f}")
    (tn, fp), (fn, tp) = m["confusion"]
    print(f"confusion: TN={tn} FP={fp} FN={fn} TP={tp}")
