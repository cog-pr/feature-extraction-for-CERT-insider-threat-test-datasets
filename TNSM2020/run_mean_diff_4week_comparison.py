"""Compare weekly CERT r5.2 RF models with and without four-week mean differences."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import pickle
from statistics import mean, stdev


HISTORY_WEEKS = 4
SOURCE_COLUMNS = ("n_email", "n_usb", "n_file", "n_http", "n_logon")
DIFFERENCE_COLUMNS = [name + "_mean_diff" for name in SOURCE_COLUMNS]
TRAIN_USERS = 400
TRAIN_FRACTION = 0.5
UNITS = (("week", "bin"), ("user", "test_users"))


def add_mean_differences(data):
    """Add columns to the in-memory data and keep eligible rows in CSV order."""
    keys = ["user", "week"]
    required = keys + ["insider", *SOURCE_COLUMNS]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    if set(DIFFERENCE_COLUMNS).intersection(data.columns):
        raise ValueError("The input CSV already contains mean-difference columns")

    # ユーザごとに週順で並べ、shiftで同じユーザの1〜4週前を参照する。
    # 元の行番号は残し、追加列を元のCSVの行に対応させる。
    history = data[keys + list(SOURCE_COLUMNS)].sort_values(keys)
    if history[keys].isna().any().any() or history.duplicated(keys).any():
        raise ValueError("The CSV must have one row per user and week")
    by_user = history.groupby("user", sort=False)
    prior_counts = [by_user[list(SOURCE_COLUMNS)].shift(lag)
                    for lag in range(1, HISTORY_WEEKS + 1)]
    differences = history[list(SOURCE_COLUMNS)] - sum(prior_counts) / HISTORY_WEEKS
    differences.columns = DIFFERENCE_COLUMNS

    # 直前4行のうち最も古い行が4週前なら、週番号に抜けがない。
    # 欠損を0件として扱わず、両条件とも履歴が揃う行だけを使う。
    consecutive = history["week"] - by_user["week"].shift(HISTORY_WEEKS) == HISTORY_WEEKS
    eligible = consecutive & differences.notna().all(axis=1)
    data[DIFFERENCE_COLUMNS] = differences
    return data.loc[eligible.reindex(data.index)]


def evaluate_run(data, rf_params, seed, jobs, importance_rows=None):
    # 検証4のスクリプトから空のリストを渡すと、そこに特徴量の重要度を追加する。
    # 省略時はNoneになり、これまでの比較実験と同じ評価結果を返す。
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    import clf_helpers
    from run_email_ablation import binary_counts, metrics_from_counts

    # 分割と標準化は1組につき1回。標準化は著者コードが学習データで行う。
    split = clf_helpers.split_data(
        data, random_state=seed, dname="r5.2", normalization="StandardScaler",
        by_user_time=True, by_user_time_trainper=TRAIN_FRACTION,
        limit_ntrain_user=TRAIN_USERS,
    )
    if len(set(split["train_users"])) != TRAIN_USERS:
        raise ValueError("Could not select 400 distinct training users")
    train_info, test_info = split["train_info"], split["test_info"]
    known_insiders = set(train_info.loc[train_info["insider"] != 0, "user"])
    if not known_insiders.isdisjoint(test_info["user"]):
        raise ValueError("Training insiders are present in the evaluation data")

    # 0は正常、1〜4は不正シナリオ。分割ごとのラベル件数をCSVに残す。
    label_counts = {}
    for subset, labels in (("train", split["y_train"]), ("test", split["y_test"])):
        for label in range(5):
            label_counts[f"{subset}_label_{label}_rows"] = int((labels == label).sum())

    feature_names = split["x_cols"]
    baseline_mask = ~np.isin(feature_names, DIFFERENCE_COLUMNS)
    if (~baseline_mask).sum() != len(DIFFERENCE_COLUMNS):
        raise ValueError("Expected all five mean-difference columns after preprocessing")

    overall_rows, scenario_rows = [], []
    for condition, mask in (("no_mean_diff", baseline_mask), ("with_mean_diff", slice(None))):
        # 同じ分割から入力列だけを選び、条件ごとに新しいRFを学習する。
        x_train = split["x_train"][:, mask]
        x_test = split["x_test"][:, mask]
        classifier = RandomForestClassifier(**rf_params)
        classifier.set_params(random_state=seed, n_jobs=jobs)
        _, _, test = clf_helpers.do_classification(
            classifier, x_train, split["y_train_bin"], x_test, split["y_test_bin"],
            y_org={"train": split["y_train"], "test": split["y_test"]},
            by_user=True, split_output=split,
        )
        # 直前のdo_classification()でclassifierの学習は完了している。
        # そのRFから重要度を取り出し、渡されたリストに1特徴量ずつ記録する。
        if importance_rows is not None:
            # 入力データと同じmaskで列名を選ぶことで、重要度の順番と揃える。
            # 平均差なしは追加5列を除き、平均差ありは全列を対象にする。
            names = np.asarray(feature_names)[mask]
            # feature_importances_は、学習時の分岐で各特徴量が正常・不正を
            # 分けることにどれだけ貢献したかを表す値。配列の順番は入力列と同じ。
            importances = classifier.feature_importances_
            # 大きい値を1位にする。同値には同じ順位を付ける。
            # method="min"では、同率2位が2つあれば順位は1、2、2、4となる。
            ranks = pd.Series(importances).rank(method="min", ascending=False).astype(int)
            # zipで同じ位置の列名・重要度・順位を組にし、リストに1行ずつ追加する。
            for name, importance, rank in zip(names, importances, ranks):
                importance_rows.append(dict(
                    # runは乱数の種、conditionは平均差なし／ありの条件名。
                    run=seed, condition=condition, feature=name,
                    importance=float(importance), rank=int(rank),
                    # 平均差5列を後から絞り込めるように、該当列にTrueを付ける。
                    is_mean_diff=name in DIFFERENCE_COLUMNS,
                ))
            # CSVへの書き出しは、検証4のrun_mean_diff_4week_importance.pyが行う。
        user_results = test["by_user"]["test_users"]
        predictions = {
            "week": (test["org_labels"], test["pred_bin"]),
            "user": (user_results["true_label"], user_results["pred_label"]),
        }
        for unit, matrix_key in UNITS:
            tn, fp, fn, tp = binary_counts(test["cms"][matrix_key])
            overall_rows.append(dict(
                run=seed, condition=condition, unit=unit,
                n_features=x_train.shape[1], train_rows=len(train_info),
                train_users=TRAIN_USERS, train_insiders=len(known_insiders),
                test_rows=len(test_info), test_users=len(set(split["test_users"])),
                tn=tn, fp=fp, fn=fn, tp=tp,
                **label_counts,
                **metrics_from_counts((tn, fp, fn, tp)),
            ))
            # シナリオ別の検出率は、不正ラベルごとに正しく検出した数から求める。
            labels, predicted = map(np.asarray, predictions[unit])
            for scenario in range(1, 5):
                matching = labels == scenario
                total = int(matching.sum())
                detected = int((predicted[matching] == 1).sum())
                scenario_rows.append(dict(
                    run=seed, condition=condition, unit=unit, scenario=scenario,
                    detected=detected, total=total, recall=detected / total if total else None,
                ))
        print("Seed {}: {} ({} features)".format(seed, condition, x_train.shape[1]), flush=True)
    return overall_rows, scenario_rows


def summarize(frame, group_columns, metrics):
    # 同じ乱数の結果を横に並べ、割合は％、条件間の差はパーセントポイントで保存する。
    for metric in metrics:
        paired = frame.pivot(index=group_columns + ["run"], columns="condition", values=metric)
        for group, values in paired.groupby(level=group_columns):
            group = group if isinstance(group, tuple) else (group,)
            values = values.dropna() * 100
            before = values["no_mean_diff"].tolist()
            after = values["with_mean_diff"].tolist()
            changes = [b - a for a, b in zip(before, after)]
            row = dict(zip(group_columns, group))
            row.update(metric=metric, n_pairs=len(changes))
            for label, series in (("no_mean_diff", before), ("with_mean_diff", after),
                                  ("difference_pp", changes)):
                row[label + "_mean"] = mean(series) if series else None
                row[label + "_sd"] = stdev(series) if len(series) > 1 else None
            yield row


def write_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run both RF conditions")
    parser.add_argument("--nrun", type=int, default=20, help="Number of paired runs")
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

    # ユーザ単位の集計は直列で行い、RFの学習に --jobs を使う。
    clf_helpers.num_cores = 1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or base / "res" / f"mean_diff_{HISTORY_WEEKS}weeks_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    print("Output:", output.resolve(), flush=True)
    with args.params.open("rb") as handle:
        params = pickle.load(handle)["RF"]["week"]
    data = pd.read_csv(args.data)
    total_rows = len(data)
    data = add_mean_differences(data)
    print("Eligible rows: {} / {}".format(len(data), total_rows), flush=True)
    settings = dict(
        data=str(args.data.resolve()), params_path=str(args.params.resolve()), rf_params=params,
        history_weeks=HISTORY_WEEKS, source_columns=SOURCE_COLUMNS,
        difference_columns=DIFFERENCE_COLUMNS, input_rows=total_rows, eligible_rows=len(data),
        split="by_user_time", train_fraction=TRAIN_FRACTION, train_users=TRAIN_USERS,
        normalization="StandardScaler", jobs=args.jobs, seeds=list(range(args.nrun)),
        packages={name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    overall_rows, scenario_rows = [], []
    for seed in range(args.nrun):
        overall, scenarios = evaluate_run(data, params, seed, args.jobs)
        overall_rows.extend(overall)
        scenario_rows.extend(scenarios)
        # 2条件の評価が揃った回まで保存する。CSVの割合は0〜1。
        write_csv(pd.DataFrame(overall_rows), output / "metrics_per_run.csv")
        write_csv(pd.DataFrame(scenario_rows), output / "scenarios_per_run.csv")

    overall_summary = summarize(pd.DataFrame(overall_rows), ["unit"], METRICS)
    scenario_summary = summarize(pd.DataFrame(scenario_rows), ["unit", "scenario"], ["recall"])
    write_csv(pd.DataFrame(overall_summary), output / "metrics_summary.csv")
    write_csv(pd.DataFrame(scenario_summary), output / "scenarios_summary.csv")
    (output / "COMPLETED.txt").write_text("Completed {} paired runs.\n".format(args.nrun), encoding="utf-8")
    print("Completed:", output.resolve(), flush=True)


if __name__ == "__main__":
    main()
