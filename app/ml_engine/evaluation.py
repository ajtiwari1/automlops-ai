
import math


def evaluate_challengers(training_report):
    """
    Compare successful model runs and select a champion candidate.

    Classification: higher CV score is better.
    Regression: lower CV RMSE is better.

    The CV standard deviation is used as a stability indicator,
    not as a replacement for the primary selection metric.
    """

    if training_report.get("status") != "completed":
        raise ValueError("Training report is not completed.")

    problem_type = training_report.get("problem_type")
    selection_metric = training_report.get("selection_metric")

    model_results = training_report.get("model_results", [])

    successful_models = [
        result for result in model_results
        if result.get("status") == "success"
        and isinstance(result.get("cv_score_mean"), (int, float))
        and isinstance(result.get("cv_score_std"), (int, float))
        and math.isfinite(result["cv_score_mean"])
        and math.isfinite(result["cv_score_std"])
    ]

    if not successful_models:
        raise ValueError("No successful models available for comparison.")

    # Classification metrics are maximized.
    # Regression currently uses negative RMSE, so higher is also better.
    ranked_models = sorted(
        successful_models,
        key=lambda result: result["cv_score_mean"],
        reverse=True,
    )

    champion = ranked_models[0]

    comparison = []

    for rank, result in enumerate(ranked_models, start=1):
        mean_score = float(result["cv_score_mean"])
        std_score = float(result["cv_score_std"])

        comparison.append({
            "rank": rank,
            "algorithm": result["algorithm"],
            "cv_score_mean": mean_score,
            "cv_score_std": std_score,
            "cv_metric": result.get("cv_metric"),
            "test_metrics": result.get("test_metrics", {}),
            "stability": (
                "high_variability"
                if std_score > 0.15
                else "relatively_stable"
            ),
            "is_champion": rank == 1,
        })

    return {
        "status": "evaluated",
        "problem_type": problem_type,
        "selection_metric": selection_metric,
        "selection_strategy": "highest_cross_validation_mean",
        "champion_candidate": champion["algorithm"],
        "challenger_models": [
            result["algorithm"]
            for result in ranked_models[1:]
        ],
        "model_comparison": comparison,
        "production_approved": False,
        "approval_required": True,
        "recommendation": (
            "Champion candidate selected based on cross-validation. "
            "Production release requires human approval."
        ),
    }
