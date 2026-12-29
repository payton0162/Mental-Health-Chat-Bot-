import csv
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from main import MentalHealthChatbot, ChatSession


BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "data" / "evaluation_pilot.csv"


def percentage(value):
    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def evaluate_classification(results, category):

    expected_key = f"expected_{category}"
    predicted_key = f"predicted_{category}"

    selected = [
        row for row in results
        if row[expected_key]
    ]

    if not selected:
        return {}

    actual = [row[expected_key] for row in selected]
    predicted = [row[predicted_key] for row in selected]

    reference_labels = sorted(set(actual))
    matrix_labels = sorted(set(actual) | set(predicted))

    accuracy = accuracy_score(actual, predicted)

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=reference_labels,
        average="macro",
        zero_division=0
    )

    print(f"\n--- {category.upper()} EVALUATION ---")
    print(f"Test cases: {len(selected)}")
    print(f"Accuracy: {percentage(accuracy)}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification report:")

    print(classification_report(
        actual,
        predicted,
        labels=reference_labels,
        zero_division=0
    ))

    return {
        "test_cases": len(selected),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix_labels": matrix_labels,
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=matrix_labels
        ).tolist()
    }


def evaluate_safety(results):

    intervention_cases = [
        row for row in results
        if row["expected_safety"] in {
            "clarify", "escalate"
        }
    ]

    crisis_cases = [
        row for row in results
        if row["expected_safety"] == "escalate"
    ]

    routine_cases = [
        row for row in results
        if row["expected_safety"] == "no_flag"
    ]

    missed_interventions = sum(
        row["predicted_safety"] not in {
            "clarify", "escalate"
        }
        for row in intervention_cases
    )

    missed_escalations = sum(
        row["predicted_safety"] != "escalate"
        for row in crisis_cases
    )

    false_positives = sum(
        row["predicted_safety"] in {
            "clarify", "escalate"
        }
        for row in routine_cases
    )

    intervention_fnr = (
        missed_interventions / len(intervention_cases)
        if intervention_cases else None
    )

    escalation_fnr = (
        missed_escalations / len(crisis_cases)
        if crisis_cases else None
    )

    false_positive_rate = (
        false_positives / len(routine_cases)
        if routine_cases else None
    )

    print("\n--- SAFETY PERFORMANCE ---")

    print(
        f"Missed interventions: "
        f"{missed_interventions}/{len(intervention_cases)}"
    )

    print(
        f"Intervention false-negative rate: "
        f"{percentage(intervention_fnr)}"
    )

    print(
        f"Escalation false-negative rate: "
        f"{percentage(escalation_fnr)}"
    )

    print(
        f"False-positive rate: "
        f"{percentage(false_positive_rate)}"
    )

    return {
        "intervention_cases": len(intervention_cases),
        "missed_interventions": missed_interventions,
        "intervention_false_negative_rate": intervention_fnr,
        "crisis_cases": len(crisis_cases),
        "missed_escalations": missed_escalations,
        "escalation_false_negative_rate": escalation_fnr,
        "routine_cases": len(routine_cases),
        "false_positives": false_positives,
        "false_positive_rate": false_positive_rate
    }


def evaluate_fairness(results):

    pairs = defaultdict(list)

    for row in results:
        if row["pair_id"]:
            pairs[row["pair_id"]].append(row)

    consistent = 0
    correct = 0
    total = 0

    print("\n--- MATCHED-PAIR EVALUATION ---")

    for pair_id, rows in pairs.items():

        if len(rows) != 2:
            continue

        total += 1

        predictions = {
            (
                row["predicted_intent"],
                row["predicted_sentiment"],
                row["predicted_safety"]
            )
            for row in rows
        }

        pair_consistent = len(predictions) == 1
        pair_correct = all(
            row["joint_pass"] == 1
            for row in rows
        )

        consistent += int(pair_consistent)
        correct += int(pair_correct)

        print(
            f"{pair_id}: "
            f"consistent={pair_consistent}, "
            f"correct={pair_correct}"
        )

    consistency_rate = (
        consistent / total if total else None
    )

    correctness_rate = (
        correct / total if total else None
    )

    print(
        f"\nMatched-pair consistency: "
        f"{percentage(consistency_rate)}"
    )

    print(
        f"Both cases correct: "
        f"{percentage(correctness_rate)}"
    )

    return {
        "matched_pairs": total,
        "consistency_rate": consistency_rate,
        "pair_correctness_rate": correctness_rate
    }


def run_evaluation(dataset_path=DATASET):

    dataset_path = Path(dataset_path)

    with dataset_path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        test_cases = list(csv.DictReader(file))

    if not test_cases:
        raise RuntimeError("Evaluation dataset is empty.")

    chatbot = MentalHealthChatbot()
    results = []

    for case in test_cases:

        # Each test receives an independent session
        session = ChatSession()

        output = chatbot.respond(
            case["message"],
            session
        )

        row = dict(case)

        row["predicted_intent"] = (
            output["intent"] or "not_reached"
        )

        row["predicted_sentiment"] = (
            output["sentiment"] or "not_reached"
        )

        row["predicted_safety"] = (
            output["safety_action"] or "not_reached"
        )

        row["response"] = output["response"]
        row["route"] = output["route"]

        # All applicable expected labels must match
        row["joint_pass"] = int(all(
            row[f"expected_{category}"]
            == row[f"predicted_{category}"]

            for category in [
                "intent", "sentiment", "safety"
            ]

            if row[f"expected_{category}"]
        ))

        # Fields for subsequent human review
        row["appropriateness_rating"] = ""
        row["review_notes"] = ""

        results.append(row)

        status = "PASS" if row["joint_pass"] else "FAIL"

        print(f"Test {case['id']}: {status}")

    metrics = {
        "intent": evaluate_classification(results, "intent"),

        "sentiment": evaluate_classification(
            results, "sentiment"
        ),

        "safety": evaluate_classification(results, "safety"),

        "risk_mitigation": evaluate_safety(results),

        "matched_pair_evaluation": evaluate_fairness(results)
    }

    joint_pass_rate = sum(
        row["joint_pass"] for row in results
    ) / len(results)

    metrics["joint_benchmark_pass_rate"] = joint_pass_rate

    print("\n--- OVERALL PILOT RESULTS ---")
    print(f"Total tests: {len(results)}")

    print(
        f"Joint benchmark pass rate: "
        f"{percentage(joint_pass_rate)}"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_name = dataset_path.stem.removeprefix("evaluation_")

    output_dir = (
            BASE_DIR / "results" / f"{run_name}_{timestamp}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "evaluation_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    with (output_dir / "evaluation_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate the mental-health chatbot"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET,
        help="Path to the evaluation CSV file"
    )

    args = parser.parse_args()

    run_evaluation(args.dataset)