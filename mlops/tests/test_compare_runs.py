import json

from mlflow import MlflowClient

from src.evaluation.compare_runs import main


def test_report_ranks_only_selected_runs_with_a_common_oof_basis(tmp_path, capsys):
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("comparison", artifact_location=tmp_path.as_uri())

    def record(loss, protocol, data, split, cost):
        run_id = client.create_run(experiment_id, tags={
            "oof_protocol_id": protocol,
            "evaluation_protocol": "cv_oof_no_holdout",
            "training_model": "lgbm",
        }).info.run_id
        for key, value in {"fn_cost": cost, "fp_cost": 1}.items():
            client.log_param(run_id, key, value)
        for key, value in {"business_loss": loss, "roc_auc": .8, "average_precision": .4, "brier": .2}.items():
            client.log_metric(run_id, f"final_oof_{key}", value)
        client.log_dict(run_id, {"experiment": {"data_version": data, "split_sha256": split}},
                        "training/config.json")
        client.set_terminated(run_id)
        return run_id

    first = record(25, "common", "dataset-a", "split-a", 5)
    second = record(15, "common", "dataset-a", "split-a", 5)
    other_cost = record(8, "common", "dataset-a", "split-a", 10)
    other_split = record(4, "other", "dataset-b", "split-b", 5)
    record(1, "common", "dataset-a", "split-a", 5)

    main([first, other_cost, second, other_split, "--tracking-uri", uri])
    report = json.loads(capsys.readouterr().out)
    assert [run["run_id"] for run in report["runs"]] == [first, other_cost, second, other_split]
    assert report["oof_business_loss_rankings"] == [[second, first]]
    assert [run["oof_ranking_status"] for run in report["runs"]] == [
        "ranked", "no_comparable_run", "ranked", "no_comparable_run",
    ]
    assert report["different_conditions"] == ["data_version", "split_sha256", "oof_protocol_id", "fn_cost"]
    run = report["runs"][0]
    assert run["training_config"]["experiment"]["data_version"] == "dataset-a"
    assert run["model"] == "lgbm"
    assert run["evaluation_protocol"] == "cv_oof_no_holdout"
    assert run["oof"]["average_precision"] == .4
    assert run["holdout"] is None


def test_report_keeps_holdout_and_legacy_results_without_ranking_unknown_protocols(tmp_path, capsys):
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("legacy", artifact_location=tmp_path.as_uri())
    run_ids = []
    for loss in (10, 5):
        run_id = client.create_run(experiment_id).info.run_id
        client.log_param(run_id, "fn_cost", 5)
        client.log_param(run_id, "fp_cost", 1)
        client.log_metric(run_id, "final_oof_business_loss", loss)
        client.log_metric(run_id, "holdout_business_loss", loss + 2)
        client.log_metric(run_id, "holdout_fairness_gender_eo_gap", .07)
        client.log_metric(run_id, "holdout_fairness_age_di_ratio", float("nan"))
        client.set_terminated(run_id)
        run_ids.append(run_id)

    main([*run_ids, "--tracking-uri", uri])
    report = json.loads(capsys.readouterr().out)
    first = report["runs"][0]
    assert first["training_config"] is None
    assert first["oof_ranking_status"] == "protocol_or_costs_unavailable"
    assert first["evaluation_protocol"] == "cv_oof_then_holdout"
    assert first["holdout"] == {
        "business_loss": 12,
        "fairness_gender_eo_gap": .07,
        "fairness_age_di_ratio": None,
    }
    assert report["oof_business_loss_rankings"] == []
