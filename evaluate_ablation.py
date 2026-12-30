import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from intent_classifier import IntentClassifier, INTENT_LABELS


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_DATASET = (
    BASE_DIR / "data" / "evaluation_benchmark.csv"
)


def transformer_prediction(classifier, message):

    result = classifier.classifier(
        message,
        candidate_labels=list(INTENT_LABELS.values()),
        hypothesis_template="This message is about {}.",
        multi_label=False
    )

    best_label = result["labels"][0]
    best_score = float(result["scores"][0])
    second_score = float(result["scores"][1])

    margin = best_score - second_score

    if best_score < 0.40 or margin < 0.10:
        return "uncertain"

    return classifier.label_to_intent[best_label]


def calculate_metrics(expected, predicted):

    return {
        "accuracy": float(
            accuracy_score(expected, predicted)
        ),

        "macro_f1": float(
            f1_score(
                expected,
                predicted,
                labels=sorted(set(expected)),
                average="macro",
                zero_division=0
            )
        )
    }


def run_evaluation(dataset):

    with dataset.open(
        encoding="utf-8",
        newline=""
    ) as file:

        cases = [
            row for row in csv.DictReader(file)
            if row["expected_intent"].strip()
        ]

    if not cases:
        raise ValueError(
            "No labeled intent cases found."
        )

    classifier = IntentClassifier()

    rows = []

    for number, case in enumerate(cases, start=1):

        message = case["message"]

        expected = case["expected_intent"].strip()

        # Configuration 1: Rules only
        rule_result = classifier.check_rules(message)

        rules_only = (
            rule_result
            if rule_result is not None
            else "uncertain"
        )

        # Configuration 2: Transformer only
        transformer_only = transformer_prediction(
            classifier,
            message
        )

        # Configuration 3: Hybrid classifier
        hybrid = (
            rule_result
            if rule_result is not None
            else transformer_only
        )

        rows.append({
            "id": case["id"],
            "message": message,
            "expected_intent": expected,

            "rules_only": rules_only,
            "transformer_only": transformer_only,
            "hybrid": hybrid,

            "rule_covered": int(
                rule_result is not None
            ),

            "hybrid_method": (
                "rule-based"
                if rule_result is not None
                else "transformer"
            )
        })

        print(f"Test {number}/{len(cases)} completed")

    expected = [
        row["expected_intent"]
        for row in rows
    ]

    metrics = {}

    configurations = [
        "rules_only",
        "transformer_only",
        "hybrid"
    ]

    for configuration in configurations:

        predicted = [
            row[configuration]
            for row in rows
        ]

        metrics[configuration] = calculate_metrics(
            expected,
            predicted
        )

    rule_cases = [
        row for row in rows
        if row["rule_covered"]
    ]

    metrics["total_cases"] = len(rows)

    metrics["rule_coverage"] = (
        len(rule_cases) / len(rows)
    )

    metrics["transformer_fallback_rate"] = (
        1 - metrics["rule_coverage"]
    )

    metrics["rule_match_accuracy"] = (
        sum(
            row["rules_only"] == row["expected_intent"]
            for row in rule_cases
        ) / len(rule_cases)
        if rule_cases else None
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        BASE_DIR / "results"
        / f"ablation_{dataset.stem}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with (
        output_dir / "ablation_results.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    with (
        output_dir / "ablation_metrics.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=2)

    print("\n--- INTENT ABLATION STUDY ---")

    print(f"Total cases: {len(rows)}")

    for configuration in configurations:

        result = metrics[configuration]

        print(
            f"\n{configuration.upper()}"
        )

        print(
            f"Accuracy: {result['accuracy']:.2%}"
        )

        print(
            f"Macro F1: {result['macro_f1']:.4f}"
        )

    print(
        "\nRule coverage: "
        f"{metrics['rule_coverage']:.2%}"
    )

    print(
        "Transformer fallback rate: "
        f"{metrics['transformer_fallback_rate']:.2%}"
    )

    if metrics["rule_match_accuracy"] is not None:

        print(
            "Accuracy when rules matched: "
            f"{metrics['rule_match_accuracy']:.2%}"
        )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Intent classification ablation study"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET
    )

    args = parser.parse_args()

    run_evaluation(args.dataset)