"""Check saved inputs, model calls, scores, and the finished notebook."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from PIL import Image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = Path(__file__).resolve().parent
    run = root / "results" / "qwen35_4b_q4_source_v3"
    data = root / "data" / run.name
    assert read_json(run / "progress.json")["stage"] == "complete"

    # Check the complete notebook, including the plain English notes.
    notebook = nbformat.read(root / "RAG_Deduplication_Experiment.ipynb", 4)
    nbformat.validate(notebook)
    code_cells = []
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        assert index > 0 and notebook.cells[index - 1].cell_type == "markdown"
        assert cell.execution_count is not None, f"Cell {index + 1} was not run."
        assert not any(output.output_type == "error" for output in cell.outputs)
        code_cells.append(cell)

    # The same question must never appear in two data splits.
    visible = {}
    hidden = {}
    split_questions = {}
    input_counts = {}
    expected_cases = {
        "pilot": 180,
        "train": 1080,
        "validation": 540,
        "test": 2160,
        "extension": 180,
    }
    for split, count in expected_cases.items():
        inputs = [
            json.loads(line)
            for line in (data / f"{split}_inputs.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        labels = [
            json.loads(line)
            for line in (data / f"{split}_hidden.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(inputs) == len(labels) == count
        input_counts[split] = len(inputs)
        split_questions[split] = {row["family_id"] for row in labels}
        for model_input, label in zip(inputs, labels):
            assert model_input["case_id"] == label["case_id"]
            assert set(model_input) == {"case_id", "question", "choices", "documents"}
            documents = model_input["documents"]
            assert len(documents) == len(label["documents"]) == 100
            assert (
                sum(item["correct"] for item in label["documents"])
                == label["correct_count"]
            )
            for document, item in zip(documents, label["documents"]):
                assert set(document) == {"id", "text"}
                assert document["id"] == item["id"]
                assert item["origin"] in document["text"]
            visible[label["case_id"]] = model_input
            hidden[label["case_id"]] = label
    for left, right in combinations(expected_cases, 2):
        assert split_questions[left].isdisjoint(split_questions[right])

    # A model request must contain only the visible question, choices, and text.
    call_files = list((run / "calls").glob("*.json"))
    calls = {}
    failure_count = 0
    prompt_tokens = []
    for path in call_files:
        call = read_json(path)
        messages = call["request"]["messages"]
        assert len(messages) == 2 and messages[0]["role"] == "system"
        request_input = json.loads(messages[1]["content"])
        assert set(request_input) == {"question", "choices", "documents"}
        assert all(
            set(document) == {"id", "text"} for document in request_input["documents"]
        )
        if call["status"] == "ok":
            used = call["response"].get("usage", {}).get("prompt_tokens")
            if used is not None:
                prompt_tokens.append(used)
        else:
            failure_count += 1
        calls[path.stem] = call
    assert max(prompt_tokens) < 8192, "A request may have used the full context."

    # Re-score each saved answer without trusting its stored correctness value.
    case_files = list((run / "cases").glob("*.json"))
    assert len(case_files) == 4140
    case_counts = Counter()
    anchor_sets = defaultdict(set)
    for path in case_files:
        case = read_json(path)
        case_counts[case["split"]] += 1
        kept = set(case["grouping"]["kept_ids"])
        model_call = calls[case["answers"]["model_filter"]["request_id"]]
        random_call = calls[case["answers"]["random_removal"]["request_id"]]
        filtered_input = json.loads(model_call["request"]["messages"][1]["content"])
        random_input = json.loads(random_call["request"]["messages"][1]["content"])
        assert {document["id"] for document in filtered_input["documents"]} == kept
        assert len(random_input["documents"]) == len(kept)
        for method, answer in case["answers"].items():
            expected = int(
                answer["valid"] and answer["answer"] == case["correct_choice"]
            )
            assert expected == case["correctness"][method]
        if case["case_id"] in hidden:
            label = hidden[case["case_id"]]
            reference_call = calls[case["answers"]["known_source"]["request_id"]]
            reference_input = json.loads(
                reference_call["request"]["messages"][1]["content"]
            )
            reference_ids = {
                document["id"] for document in reference_input["documents"]
            }
            all_origins = {item["origin"] for item in label["documents"]}
            kept_origins = {
                item["origin"]
                for item in label["documents"]
                if item["id"] in reference_ids
            }
            assert len(reference_ids) == len(kept_origins) == len(all_origins)
            assert all_origins == kept_origins
            anchor_sets[(case["question_id"], case["condition"])].add(
                tuple(sorted(reference_ids))
            )
    assert dict(case_counts) == {
        "pilot": 180,
        "train": 1080,
        "validation": 540,
        "test": 2160,
        "extension": 180,
    }
    assert all(len(value) == 1 for value in anchor_sets.values())

    # Check the final tables and budget-matched random baseline.
    table = pd.read_csv(run / "case_results.csv")
    assert len(table) == len(case_files) and table.case_id.is_unique
    test = table[table.split == "test"]
    assert test.groupby(["condition", "correct_count"]).size().eq(120).all()
    assert np.array_equal(
        test.gain.to_numpy(), (test.model_filter - test.direct).to_numpy()
    )
    policies = pd.read_csv(run / "trigger_policies.csv").set_index("policy")
    assert np.isclose(
        policies.loc["combined", "trigger_rate"], policies.loc["Random", "trigger_rate"]
    )
    assert np.isclose(policies.loc["Never", "accuracy"], test.direct.mean())
    assert np.isclose(policies.loc["Always", "accuracy"], test.model_filter.mean())
    settings = read_json(run / "trigger_settings.json")
    assert settings["combined"]["features"] == ["repetition", "margin"]
    decisions = pd.read_csv(run / "test_trigger_decisions.csv")
    assert set(decisions.case_id) == set(test.case_id)
    for name, saved in settings.items():
        columns = saved["features"]
        values = decisions[columns].fillna(saved["fill_values"]).to_numpy()
        missing = decisions[columns].isna().to_numpy().astype(float)
        features = np.column_stack([values, values**2, missing])
        scaled = (features - saved["scaler_mean"]) / saved["scaler_scale"]
        scores = scaled @ np.asarray(saved["coefficients"]) + saved["intercept"]
        assert np.allclose(scores, decisions[name + "_score"].to_numpy())
    combined_answers = np.where(
        decisions.combined_trigger, decisions.model_filter, decisions.direct
    )
    assert np.isclose(combined_answers.mean(), policies.loc["combined", "accuracy"])
    before_order = read_json(run / "primary_hashes_before_order.json")
    for name, expected_hash in before_order.items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == expected_hash, (
            name
        )
    orders = pd.read_csv(run / "order_check_cases.csv")
    pilot_question_ids = {
        row["question_id"] for row in hidden.values() if row["split"] == "pilot"
    }
    assert len(orders) == 720 and set(orders.question_id) == pilot_question_ids
    assert orders.groupby(["question_id", "condition", "id_mode"]).size().eq(6).all()
    assert len(list((run / "order_check").glob("*.json"))) == 720
    assert all(
        np.isfinite(policies[column]).all()
        for column in ["accuracy", "trigger_rate", "mean_seconds"]
    )
    for name in [
        "accuracy_by_ratio.png",
        "gain_curve.png",
        "overlap_retention_cost.png",
        "order_check.png",
    ]:
        with Image.open(run / "figures" / name) as figure:
            figure.verify()

    audit = {
        "status": "passed",
        "executed_code_cells": len(code_cells),
        "case_counts": dict(case_counts),
        "input_counts": input_counts,
        "raw_call_files": len(call_files),
        "failed_call_files": failure_count,
        "pilot_order_checks": len(orders),
        "largest_prompt_tokens": max(prompt_tokens),
        "checks": [
            "All code cells ran and have English notes.",
            "Question splits are separate; all main inputs have 100 documents.",
            "Requests have no hidden labels or answer keys.",
            "Stored answer scores match the answer key.",
            "Random removal keeps the same number of documents as the filter.",
            "Known-source answers keep exactly one document per source.",
            "Known-source representatives stay fixed across ratios.",
            "Random triggering matches the combined trigger's test count.",
            "Saved trigger coefficients reproduce the stored test scores.",
            "Extra order checks use pilot questions; primary result hashes are unchanged.",
            "Saved figures can be opened.",
        ],
    }
    (run / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
