import json
import re
from pathlib import Path

import pandas as pd


def collect_results_json(
    base_dir="/home/focs/Documents/Experiments/VQVAE_Orientation/Experiment1/results",
) -> pd.DataFrame:
    base_path = Path(base_dir)
    rows = []

    # Loop over folds (fold_0, fold_1, ...)
    for fold_dir in sorted(base_path.glob("fold_*")):
        m_fold = re.search(r"fold_(\d+)", fold_dir.name)
        if not m_fold:
            continue
        fold = int(m_fold.group(1))

        rot_dir = fold_dir / "rotation_augmentation"
        if not rot_dir.exists():
            continue

        # Loop over seeds (seed_0, seed_1, ...)
        for seed_dir in sorted(rot_dir.glob("seed_*")):
            m_seed = re.search(r"seed_(\d+)", seed_dir.name)
            if not m_seed:
                continue
            seed = int(m_seed.group(1))

            # Only this experiment
            exp_dir = seed_dir / "prob_1.0_maxangle_180.0_view_1"
            if not exp_dir.exists():
                continue

            # Evaluation folders: EvaluationAngle_XXX_Tao_YYY
            for eval_dir in sorted(exp_dir.glob("EvaluationAngle_*_Tao_*")):
                m_eval = re.match(r"EvaluationAngle_([0-9.]+)_Tao_([0-9.]+)", eval_dir.name)
                if not m_eval:
                    continue

                eval_angle_f = float(m_eval.group(1))
                tao_f = float(m_eval.group(2))

                # cast to int when they are whole numbers
                eval_angle = int(eval_angle_f) if eval_angle_f.is_integer() else eval_angle_f
                tao = int(tao_f) if tao_f.is_integer() else tao_f

                # Result JSON files
                for json_file in sorted(eval_dir.glob("test_metrics_*.json")):
                    with open(json_file, "r") as f:
                        metrics = json.load(f)

                    # experiment name from filename: "non_smooth_rotation", "none", "random_walk"
                    experiment = json_file.stem.replace("test_metrics_", "")

                    row = {
                        "fold": fold,
                        "seed": seed,
                        "eval_angle": eval_angle,
                        "tao": tao,
                        "experiment": experiment,
                    }
                    row.update(metrics)  # add test_loss, test_accuracy, etc.

                    rows.append(row)

    if not rows:
        print("No result files found. Check base_dir and folder names.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    df = collect_results_json()
    print(df.head())
    print("\nShape:", df.shape)
