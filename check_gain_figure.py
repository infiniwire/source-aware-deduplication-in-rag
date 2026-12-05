"""Reproduce the gain figure from raw responses or rerun its two model arms."""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import patsy
import requests
import statsmodels.api as sm
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RUN_NAME = "qwen35_4b_q4_source_v3"
ORIGINAL = ROOT / "results" / RUN_NAME
DATA = ROOT / "data" / RUN_NAME
NOTEBOOK = nbformat.read(ROOT / "RAG_Deduplication_Experiment.ipynb", as_version=4)
NOTEBOOK_CODE = "\n\n".join(cell.source for cell in NOTEBOOK.cells if cell.cell_type == "code")
GRID = np.linspace(0.1, 0.9, 81)
CONDITIONS = ["verbatim", "paraphrased"]
RATIOS = list(range(10, 91, 10))
SEED = 618026
BOOTSTRAPS = 1000
MODEL_SETTINGS = json.loads((ORIGINAL / "setup.json").read_text())["model_settings"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def notebook_block(context, test):
    """Use the published implementation for both reproductions."""
    context["test"] = test
    start = next(
        i for i, cell in enumerate(NOTEBOOK.cells)
        if cell.cell_type == "markdown" and cell.source.startswith("## 16. Fit a smooth accuracy curve")
    )
    stop = next(
        i for i, cell in enumerate(NOTEBOOK.cells)
        if cell.cell_type == "markdown" and cell.source.startswith("## 19. Learn when to filter")
    )
    for cell in NOTEBOOK.cells[start + 1 : stop]:
        if cell.cell_type == "code":
            exec(compile(cell.source, "notebook statistical analysis", "exec"), context)  # noqa: S102
    plt.close("all")


def prepare_data():
    visible = {
        record.pop("case_id"): record
        for record in json_lines(DATA / "test_inputs.jsonl")
    }
    hidden = {
        record["case_id"]: record for record in json_lines(DATA / "test_hidden.jsonl")
    }
    assert visible.keys() == hidden.keys()
    assert len(visible) == 2160
    groups = Counter(
        (row["condition"], row["correct_count"]) for row in hidden.values()
    )
    assert groups == {(mode, n): 120 for mode in CONDITIONS for n in RATIOS}
    for case_id, record in visible.items():
        labels = hidden[case_id]
        documents = record["documents"]
        assert set(record) == {"question", "choices", "documents"}
        assert len(documents) == len(labels["documents"]) == 100
        assert [d["id"] for d in documents] == [d["id"] for d in labels["documents"]]
        assert sum(d["correct"] for d in labels["documents"]) == labels["correct_count"]
        assert len({d["origin"] for d in labels["documents"]}) == 3
    return visible, hidden


def make_context(destination):
    (destination / "calls").mkdir(exist_ok=True, parents=True)
    (destination / "cases").mkdir(exist_ok=True)
    context = {
        "np": np,
        "pd": pd,
        "plt": plt,
        "patsy": patsy,
        "sm": sm,
        "expit": expit,
        "json": json,
        "hashlib": hashlib,
        "time": time,
        "requests": requests,
        "threading": threading,
        "Counter": Counter,
        "GRID": GRID,
        "SEED": SEED,
        "CONDITIONS": CONDITIONS,
        "BOOTSTRAPS": BOOTSTRAPS,
        "COLORS": {"model_filter": "#137c66", "direct": "#46648a"},
        "BASE_URL": os.getenv("RAG_BASE_URL", "http://127.0.0.1:1689"),
        "RUN_DIR": destination,
        "FIGURE_DIR": destination,
        "model_settings": MODEL_SETTINGS,
        "display": lambda frame: print(frame.to_string()),
    }
    tree = ast.parse(NOTEBOOK_CODE)
    names = {
        "stable_hash",
        "write_json",
        "read_json",
        "_model_call",
        "model_call",
        "answer_documents",
        "group_documents",
        "source_scores",
        "ANSWER_SYSTEM",
        "GROUP_SYSTEM",
        "GROUP_SCHEMA",
        "CALL_LOCKS",
    }
    chosen = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            chosen.append(node)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names
            for target in node.targets
        ):
            chosen.append(node)
    assert len(chosen) == len(names)
    # Only the selected functions and settings from our local source are loaded.
    exec(  # noqa: S102
        compile(ast.Module(body=chosen, type_ignores=[]), "notebook inference", "exec"),
        context,
    )
    return context


def score(hidden, case_id, direct, filtered, grouping):
    label = hidden[case_id]
    truth = label["correct_choice"]
    metadata = {
        key: label[key]
        for key in ("question_id", "condition", "correct_count", "correct_choice")
    }
    direct_correct = int(direct["valid"] and direct["answer"] == truth)
    filtered_correct = int(filtered["valid"] and filtered["answer"] == truth)
    return {
        "case_id": case_id,
        **metadata,
        "direct": direct_correct,
        "model_filter": filtered_correct,
        "gain": filtered_correct - direct_correct,
        "direct_answer": direct["answer"],
        "filtered_answer": filtered["answer"],
        "direct_valid": direct["valid"],
        "model_filter_valid": filtered["valid"],
        "filter_valid": grouping["valid"],
        "kept_ids": grouping["kept_ids"],
    }


def raw_answer(record):
    assert record["status"] == "ok"
    choice = record["response"]["choices"][0]
    value = choice["message"]["content"].strip()
    valid = value in {"A", "B"} and choice["finish_reason"] != "length"
    return {"answer": value if valid else None, "valid": valid}


def raw_kept_ids(record, original_documents):
    assert record["status"] == "ok"
    choice = record["response"]["choices"][0]
    allowed = [doc["id"] for doc in original_documents]
    try:
        kept = [
            group["keep_id"]
            for group in json.loads(choice["message"]["content"])["groups"]
        ]
        valid = (
            bool(kept)
            and len(kept) <= 100
            and set(kept) <= set(allowed)
            and len(kept) == len(set(kept))
            and choice["finish_reason"] != "length"
        )
    except (KeyError, ValueError, TypeError):
        valid = False
    return {"valid": valid, "kept_ids": kept if valid else allowed}


def load_saved_cases():
    return {
        row["case_id"]: row
        for row in (load_json(path) for path in (ORIGINAL / "cases").glob("*.json"))
        if row["split"] == "test"
    }


def score_saved(visible, hidden, originals):
    """Read original raw JSON and independently verify the scored chart inputs."""
    assert originals.keys() == visible.keys()
    rows = []
    for case_id, record in visible.items():
        saved = originals[case_id]
        raw_group = load_json(
            ORIGINAL / "calls" / (saved["grouping"]["request_id"] + ".json")
        )
        kept = raw_kept_ids(raw_group, record["documents"])
        assert kept["valid"] == saved["grouping"]["valid"]
        assert kept["kept_ids"] == saved["grouping"]["kept_ids"]
        assert json.loads(raw_group["request"]["messages"][1]["content"]) == record
        expected_filtered = {
            **record,
            "documents": [
                doc for doc in record["documents"] if doc["id"] in kept["kept_ids"]
            ],
        }
        answers = {}
        for arm, expected_input in [
            ("direct", record),
            ("model_filter", expected_filtered),
        ]:
            raw = load_json(
                ORIGINAL / "calls" / (saved["answers"][arm]["request_id"] + ".json")
            )
            assert (
                json.loads(raw["request"]["messages"][1]["content"]) == expected_input
            )
            answers[arm] = raw_answer(raw)
            assert answers[arm]["answer"] == saved["answers"][arm]["answer"]
            assert answers[arm]["valid"] == saved["answers"][arm]["valid"]
        row = score(hidden, case_id, answers["direct"], answers["model_filter"], kept)
        assert all(row[arm] == saved["correctness"][arm] for arm in answers)
        rows.append(row)
    return rows


def fresh_run(context, visible, hidden, original, workers):
    root = context["RUN_DIR"]
    get = lambda route: requests.get(context["BASE_URL"] + route, timeout=15).json()
    assert get("/health")["status"] == "ok"
    props = get("/props")
    model_path = Path(props["model_path"])
    with model_path.open("rb") as model_file:
        digest = hashlib.file_digest(model_file, "sha256").hexdigest()
    assert digest == MODEL_SETTINGS["model_sha256"]
    assert props["build_info"] == MODEL_SETTINGS["build"]
    assert (
        props["default_generation_settings"]["n_ctx"]
        == MODEL_SETTINGS["context_per_slot"]
    )
    assert len(get("/slots")) == workers
    context["write_json"](
        root / "setup.json",
        {
            "model_settings": MODEL_SETTINGS,
            "workers": workers,
            "scope": "2,160 original held-out inputs, fresh direct/grouping/filtered calls",
            "source_sha256": hashlib.sha256(NOTEBOOK_CODE.encode()).hexdigest(),
            "visible_inputs_sha256": hashlib.sha256(
                (DATA / "test_inputs.jsonl").read_bytes()
            ).hexdigest(),
        },
    )
    started = time.perf_counter()

    def run_case(case_id):
        path = root / "cases" / f"{case_id}.json"
        if path.exists():
            cached = load_json(path)
            if cached.get("http_ok") is True:
                return cached
        record = visible[case_id]
        direct = context["answer_documents"](record)
        grouping = context["group_documents"](record)
        filtered = context["answer_documents"](record, grouping["kept_ids"])
        row = score(hidden, case_id, direct, filtered, grouping)
        request_ids = [output["request_id"] for output in (direct, grouping, filtered)]
        row["http_ok"] = all(
            load_json(root / "calls" / f"{request_id}.json")["status"] == "ok"
            for request_id in request_ids
        )
        old = original[case_id]
        row["direct_answer_matches_old"] = (
            row["direct_answer"] == old["answers"]["direct"]["answer"]
        )
        row["filtered_answer_matches_old"] = (
            row["filtered_answer"] == old["answers"]["model_filter"]["answer"]
        )
        row["same_kept_documents"] = set(row["kept_ids"]) == set(
            old["grouping"]["kept_ids"]
        )
        row["request_ids"] = request_ids
        context["write_json"](path, row)
        return row

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_case, case_id) for case_id in visible]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
            done = len(rows)
            if done % 10 == 0 or done == len(visible):
                progress = {
                    "stage": "inference",
                    "completed": done,
                    "total": len(visible),
                    "elapsed_minutes": (time.perf_counter() - started) / 60,
                    "http_failures": sum(not row["http_ok"] for row in rows),
                }
                context["write_json"](root / "progress.json", progress)
                if done % 50 == 0 or done == len(visible):
                    print(json.dumps(progress), flush=True)
    assert all(row["http_ok"] for row in rows), (
        "HTTP failure: rerun to retry failed cases"
    )
    return rows


def summarize(context, rows, mode, destination):
    plt.rcParams.update(
        {
            "figure.figsize": (9, 4.5),
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )
    frame = (
        pd.DataFrame(rows)
        .sort_values(["question_id", "condition", "correct_count"])
        .reset_index(drop=True)
    )
    frame.to_csv(destination / "rescored_cases.csv", index=False)
    summary = frame.groupby(["condition", "correct_count"])[
        ["direct", "model_filter", "gain"]
    ].mean()
    summary.to_csv(destination / "measured_gains.csv")
    context["summary"] = summary
    context["write_json"](
        destination / "progress.json",
        {"stage": "bootstrapping", "completed_cases": len(frame)},
    )
    notebook_block(context, frame)
    original_summary = pd.read_csv(ORIGINAL / "ratio_summary.csv", index_col=[0, 1])
    deltas = (summary - original_summary[summary.columns]) * 100
    deltas.to_csv(destination / "difference_from_original_pp.csv")
    peak_table = context["peaks"].set_index("condition")
    bootstrap_diff = {}
    for mode_name in CONDITIONS:
        old = np.load(ORIGINAL / f"bootstrap_{mode_name}.npz")["samples"]
        new = np.load(destination / f"bootstrap_{mode_name}.npz")["samples"]
        bootstrap_diff[mode_name] = float(np.max(np.abs(old - new)) * 100)
    if mode == "saved":
        assert np.max(np.abs(deltas.to_numpy())) < 1e-10
        assert max(bootstrap_diff.values()) < 1e-8
    results = {
        "mode": mode,
        "test_cases": len(frame),
        "questions": frame.question_id.nunique(),
        "max_measured_gain_change_pp": float(deltas["gain"].abs().max()),
        "max_bootstrap_sample_change_pp": bootstrap_diff,
        "accuracy_and_gain": (
            frame.groupby("condition")[["direct", "model_filter", "gain"]].mean() * 100
        ).to_dict(),
        "peak_table": peak_table.to_dict(orient="index"),
        "max_observed_ratios": {
            name: summary.loc[name, "gain"]
            .index[
                np.isclose(summary.loc[name, "gain"], summary.loc[name, "gain"].max())
            ]
            .tolist()
            for name in CONDITIONS
        },
        "valid_rates": frame[["direct_valid", "model_filter_valid", "filter_valid"]]
        .mean()
        .to_dict(),
    }
    if mode == "fresh":
        results["original_agreement"] = (
            frame[
                [
                    "direct_answer_matches_old",
                    "filtered_answer_matches_old",
                    "same_kept_documents",
                ]
            ]
            .mean()
            .to_dict()
        )
    context["write_json"](destination / "verification.json", results)
    context["write_json"](
        destination / "progress.json",
        {"stage": "complete", "completed_cases": len(frame)},
    )
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "fresh"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    destination = args.output.resolve()
    assert destination != ORIGINAL.resolve()
    context = make_context(destination)
    visible, hidden = prepare_data()
    original = load_saved_cases()
    if args.mode == "saved":
        rows = score_saved(visible, hidden, original)
    else:
        rows = fresh_run(context, visible, hidden, original, args.workers)
    summarize(context, rows, args.mode, destination)


if __name__ == "__main__":
    main()
