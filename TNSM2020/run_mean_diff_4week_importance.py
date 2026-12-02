"""Record RF feature importances for the paired four-week mean-difference experiment."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import pickle

import run_mean_diff_4week_comparison as comparison


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Train both conditions and save importances")
    parser.add_argument("--nrun", type=int, default=20, help="Paired runs with seeds 0..nrun-1")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel workers for RF training")
    parser.add_argument("--data", type=Path, default=base / "data" / "weekr5.2.csv.gz")
    parser.add_argument("--params", type=Path, default=base / "params.pkl")
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.nrun < 1 or args.jobs < 1:
        parser.error("--nrun and --jobs must be positive")
    if not args.run:
        parser.print_help()
        return

    import pandas as pd
    import clf_helpers
    from run_email_ablation import METRICS

    # 検証3の計算・データ分割・学習・評価を再利用し、重要度の記録を加える。
    with args.params.open("rb") as handle:
        rf_params = pickle.load(handle)["RF"]["week"]
    data = pd.read_csv(args.data)
    input_rows = len(data)
    data = comparison.add_mean_differences(data)
    print("Eligible rows: {} / {}".format(len(data), input_rows), flush=True)
    clf_helpers.num_cores = 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or base / "res" / f"feature_importance_4weeks_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    print("Output:", output.resolve(), flush=True)
    settings = dict(
        data=str(args.data.resolve()), params_path=str(args.params.resolve()), rf_params=rf_params,
        history_weeks=comparison.HISTORY_WEEKS, source_columns=comparison.SOURCE_COLUMNS,
        difference_columns=comparison.DIFFERENCE_COLUMNS, input_rows=input_rows, eligible_rows=len(data),
        split="by_user_time", train_fraction=comparison.TRAIN_FRACTION, train_users=comparison.TRAIN_USERS,
        normalization="StandardScaler", jobs=args.jobs, seeds=list(range(args.nrun)),
        feature_importance_method="mean_decrease_impurity (feature_importances_)",
        rank_method="descending; tied values share the smallest rank",
        packages={name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    overall_rows, scenario_rows, importance_rows = [], [], []
    for seed in range(args.nrun):
        # 2条件を学習した組ごとに保存し、途中までの完了分も確認できるようにする。
        pair_importances = []
        overall, scenarios = comparison.evaluate_run(
            data, rf_params, seed, args.jobs, importance_rows=pair_importances,
        )
        overall_rows.extend(overall)
        scenario_rows.extend(scenarios)
        importance_rows.extend(pair_importances)
        frame = pd.DataFrame(importance_rows).sort_values(
            ["run", "condition", "rank", "feature"], kind="mergesort")
        comparison.write_csv(frame, output / "feature_importances_per_run.csv")
        comparison.write_csv(pd.DataFrame(overall_rows), output / "metrics_per_run.csv")
        comparison.write_csv(pd.DataFrame(scenario_rows), output / "scenarios_per_run.csv")

    # 前回と同じ評価指標も保存し、再学習結果を照合できるようにする。
    overall_summary = comparison.summarize(pd.DataFrame(overall_rows), ["unit"], METRICS)
    scenario_summary = comparison.summarize(pd.DataFrame(scenario_rows), ["unit", "scenario"], ["recall"])
    comparison.write_csv(pd.DataFrame(overall_summary), output / "metrics_summary.csv")
    comparison.write_csv(pd.DataFrame(scenario_summary), output / "scenarios_summary.csv")
    (output / "COMPLETED.txt").write_text(
        "Completed {} paired runs.\n".format(args.nrun), encoding="utf-8")
    print("Completed:", output.resolve(), flush=True)


if __name__ == "__main__":
    main()
