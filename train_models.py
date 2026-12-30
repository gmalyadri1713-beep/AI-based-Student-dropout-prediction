"""Train every model from the command line.

    python train_models.py                                        institutional dataset
    python train_models.py --data datasets/uci_student_dropout.csv   UCI dataset
"""
import argparse
import os

from ml.trainer import ALL_KEYS, train_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("datasets", "institutional_students.csv"))
    parser.add_argument("--models", nargs="*", choices=ALL_KEYS)
    parser.add_argument("--enrolled", choices=["exclude", "retain"], default="exclude")
    parser.add_argument("--stage", choices=["full", "first_semester"], default="full")
    args = parser.parse_args()
    result = train_models(args.data, args.models, args.enrolled, args.stage,
                          progress=lambda pct, message: print(f"[{pct:3.0f}%] {message}", flush=True))
    print(f"\n{'Model':34}{'CV AUC':>8}{'AUC':>8}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}{'Brier':>8}")
    for entry in result["models"].values():
        m = entry["metrics"]
        print(f"{entry['label']:34}" + "".join(f"{m[k]:8.3f}" for k in
              ("cv_auc", "roc_auc", "accuracy", "precision", "recall", "f1", "brier")))
    print("\nActive model:", result["models"][result["active"]]["label"])
    from database import init_db, sync_model_performance
    init_db()
    sync_model_performance(result)
