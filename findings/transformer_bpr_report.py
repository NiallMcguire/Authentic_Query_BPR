"""Generate pooled mixed-source Transformer BPR results from completed Slurm runs.

Run from the repository root: python findings/transformer_bpr_report.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BPR = ROOT / "Audio_BPR"
OUTPUT = ROOT / "findings" / "transformer_bpr_report"
LEVELS = (0, 25, 50, 75, 90, 100)
METRICS = (("rr", "MRR"), ("hit_at_1", "Hit@1"), ("hit_at_10", "Hit@10"))
BATCHES = {
    "prepared_experiments_20261125_reading_generalization": "mixed_reading_20261125",
    "prepared_experiments_20261127_transformer_mixed": "mixed_transformer_20261127",
    "prepared_experiments_20261203_transformer_typing_oom_retries": "mixed_transformer_20261127",
    "prepared_experiments_20261207_transformer_main": "mixed_transformer_20261207",
}


def job_states(job_ids: set[str]) -> dict[str, str]:
    if not job_ids:
        raise ValueError("No matching Slurm logs found")
    command = ["sacct", "-n", "-P", "-j", ",".join(sorted(job_ids)), "--format=JobID,State"]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    states = {}
    for line in result.stdout.splitlines():
        job_id, state, *_ = line.split("|")
        if job_id.isdigit():
            states[job_id] = state
    missing = job_ids - states.keys()
    if missing:
        raise ValueError(f"Slurm returned no accounting for jobs: {sorted(missing)}")
    return states


def find_runs() -> tuple[list[dict], list[dict]]:
    candidates = []
    job_ids = set()
    for batch, cohort in BATCHES.items():
        directory = BPR / batch
        logs = defaultdict(list)
        pattern = "main_transformer*.out" if cohort == "mixed_transformer_20261207" else "gen_*transformer*.out"
        for path in (directory / "logs").glob(pattern):
            match = re.fullmatch(r"(.+)-(\d+)\.out", path.name)
            if not match:
                raise ValueError(f"Unexpected log filename: {path}")
            logs[match.group(1)].append(match.group(2))
            job_ids.add(match.group(2))
        for config_path in sorted((directory / "results").glob("*/experiment_config.json")):
            config = json.loads(config_path.read_text())
            if config.get("eeg_arch") != "transformer":
                continue
            name = config_path.parent.name
            if cohort == "mixed_transformer_20261207":
                match = re.fullmatch(
                    r"main_transformer_(reading|typing_continuous|imagining)_audio_visual_seed(\d+)",
                    name,
                )
                if not match or config.get("split_strategy") != "pair":
                    raise ValueError(f"Unrecognised standard-split Transformer experiment: {name}")
                split, modality, fold, seed = "pair", match.group(1), None, int(match.group(2))
                if config.get("seed") != seed:
                    raise ValueError(f"Seed does not match experiment name: {name}")
            else:
                match = re.fullmatch(
                    r"gen_(query|subject)_10fold_transformer_"
                    r"(reading|typing_continuous|imagining)_fold(\d+)_seed(\d+)",
                    name,
                )
                if not match:
                    raise ValueError(f"Unrecognised Transformer experiment: {name}")
                split, modality, fold, seed = (
                    match.group(1), match.group(2), int(match.group(3)), int(match.group(4))
                )
            candidates.append({
                "cohort": cohort, "batch": batch, "name": name,
                "split": split, "modality": modality, "fold": fold, "seed": seed,
                "jobs": logs.get(name, []), "directory": config_path.parent,
            })
    states = job_states(job_ids)
    included, excluded = [], []
    seen = set()
    for run in candidates:
        completed = [j for j in run["jobs"] if states[j] == "COMPLETED"]
        metrics = run["directory"] / "test_by_source" / "all_sources_metrics.json"
        status = ",".join(f"{j}:{states[j]}" for j in sorted(run["jobs"]))
        run["status"] = status or "no matching log"
        if not completed or not metrics.is_file():
            run["reason"] = "no completed job" if not completed else "missing all-source metrics"
            excluded.append(run)
            continue
        identity = (run["cohort"], run["split"], run["modality"], run["fold"], run["seed"])
        if identity in seen:
            raise ValueError(f"Duplicate completed fold and seed in cohort: {identity}")
        seen.add(identity)
        included.append(run)
    return included, excluded


def metric_value(data: dict, level: int, metric: str, noise: bool = False) -> float | None:
    key = f"test_ranking/noise/masking_{level}/{metric}" if noise else f"test_ranking/masking_{level}/{metric}"
    value = data.get(key)
    if value is None and noise and level == 90:
        value = data.get(f"test_ranking/noise/{metric}")
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite metric {key}: {value}")
    return number


def read_observations(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        folder = run["directory"] / "test_by_source"
        files = [folder / "all_sources_metrics.json"]
        for path in files:
            source = path.name.removesuffix("_metrics.json")
            data = json.loads(path.read_text())
            for level in LEVELS:
                docs = metric_value(data, level, "num_unique_documents")
                if docs is None:
                    raise ValueError(f"Missing document count at {level}%: {path}")
                noise_docs = metric_value(data, level, "num_unique_documents", noise=True)
                row = {k: run[k] for k in ("cohort", "batch", "name", "split", "modality", "fold", "seed")}
                row.update({"source": source, "level": level, "documents": docs,
                            "noise_documents": noise_docs,
                            "jobs": run["status"], "metrics_file": str(path.relative_to(ROOT))})
                for metric, _ in METRICS:
                    row[metric] = metric_value(data, level, metric)
                    row[f"noise_{metric}"] = metric_value(data, level, metric, noise=True)
                    if row[metric] is None:
                        raise ValueError(f"Missing {metric} at {level}%: {path}")
                    if run["split"] == "pair" and row[f"noise_{metric}"] is None:
                        raise ValueError(f"Missing noise {metric} at {level}%: {path}")
                row["raw_hit_at_10"] = row["hit_at_10"]
                row["raw_noise_hit_at_10"] = row["noise_hit_at_10"]
                if docs < 10:
                    row["hit_at_10"] = None
                if row["noise_hit_at_10"] is not None:
                    if noise_docs is None:
                        raise ValueError(f"Missing noise document count at {level}%: {path}")
                    if noise_docs < 10:
                        row["noise_hit_at_10"] = None
                rows.append(row)
    if not rows:
        raise ValueError("No completed Transformer metrics were found")
    return rows


def aggregate(rows: list[dict], field: str, level: int) -> tuple[float | None, float | None, int]:
    by_fold = defaultdict(list)
    if field in ("hit_at_10", "noise_hit_at_10") and any(
        row[field] is None for row in rows if row["level"] == level
    ):
        return None, None, 0
    for row in rows:
        if row["level"] == level and row[field] is not None:
            by_fold[row["fold"]].append(row[field])
    fold_means = [mean(values) for values in by_fold.values()]
    if not fold_means:
        return None, None, 0
    return mean(fold_means), stdev(fold_means) if len(fold_means) > 1 else None, len(fold_means)


def tex_escape(text: str) -> str:
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def render_figure(rows: list[dict], title: str, destination: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), sharex=True)
    positions = np.arange(len(LEVELS))
    document_axes = []
    document_label = "Document pool" if rows[0]["split"] == "pair" else "Mean document pool"
    document_axis_label = "Unique documents" if rows[0]["split"] == "pair" else "Mean unique documents"
    for ax, (metric, label) in zip(axes, METRICS):
        document_axis = ax.twinx()
        document_axes.append(document_axis)
        document_axis.bar(
            positions, [aggregate(rows, "documents", level)[0] for level in LEVELS],
            width=0.66, color="#d5d5d5", label=document_label, zorder=0,
        )
        document_axis.set_ylabel(document_axis_label)
        document_axis.grid(False)
        ax.set_zorder(document_axis.get_zorder() + 1)
        ax.patch.set_visible(False)
        model = [aggregate(rows, metric, level)[0] for level in LEVELS]
        noise = [aggregate(rows, f"noise_{metric}", level)[0] for level in LEVELS]
        ax.plot(positions, [x if x is not None else np.nan for x in model], color="#3465a4",
                marker="o", linewidth=1.8, label="EEG")
        ax.plot(positions, [x if x is not None else np.nan for x in noise], color="#cc5929",
                marker="x", linestyle="--", linewidth=1.5, label="Gaussian noise")
        ax.set_ylim(0, 1.02)
        ax.set_title(label)
        ax.set_xticks(positions, [str(level) for level in LEVELS])
        ax.set_xlabel("Masking (%)")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
    handles, labels = axes[0].get_legend_handles_labels()
    bars, bar_labels = document_axes[0].get_legend_handles_labels()
    fig.legend(handles + bars, labels + bar_labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(title, fontsize=11, y=1.02)
    if rows[0]["split"] != "pair" or any(
        row["hit_at_10"] is None or row["noise_hit_at_10"] is None for row in rows
    ):
        fig.text(0.5, 0.01, "Missing Hit@10: one or more candidate pools have fewer than 10 documents.",
                 ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.88))
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_table(rows: list[dict], title: str) -> str:
    folds = len({row["fold"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    if rows[0]["split"] == "pair" and len(seeds) != 1:
        raise ValueError("Standard pair-split tables require exactly one seed")
    aggregation = (f"Single pair-level split; seed {seeds[0]}. Docs is the unique-document count. "
                   if rows[0]["split"] == "pair" else
                   f"Means over {folds} completed folds; seeds {', '.join(map(str, seeds))} "
                   "are averaged within each fold. Docs is the mean unique-document count. ")
    caption = (f"{title}. {aggregation}"
               "A dash denotes an unavailable noise result or an invalid Hit@10 from a pool "
               "with fewer than ten documents.")
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        rf"\caption{{{tex_escape(caption)}}}",
        r"\begin{tabular}{rrrrrrrr}", r"\hline",
        r"Mask & Docs & MRR & Noise & Hit@1 & Noise & Hit@10 & Noise \\",
        r"\hline",
    ]
    for level in LEVELS:
        docs = aggregate(rows, "documents", level)[0]
        values = []
        for metric, _ in METRICS:
            for key in (metric, f"noise_{metric}"):
                value = aggregate(rows, key, level)[0]
                values.append("--" if value is None else f"{value:.3f}")
        lines.append(f"{level}\\% & {docs:.1f} & " + " & ".join(values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    included, excluded = find_runs()
    observations = read_observations(included)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = OUTPUT / "figures"
    figures.mkdir(exist_ok=True)
    columns = ["cohort", "batch", "name", "split", "modality", "fold", "seed", "source", "level",
               "documents", "noise_documents", "rr", "noise_rr", "hit_at_1", "noise_hit_at_1",
               "hit_at_10", "noise_hit_at_10", "raw_hit_at_10", "raw_noise_hit_at_10",
               "jobs", "metrics_file"]
    write_csv(OUTPUT / "fold_metrics.csv", observations, columns)
    write_csv(OUTPUT / "excluded_runs.csv", excluded,
              ["cohort", "batch", "name", "split", "modality", "fold", "seed", "status", "reason"])
    grouped = defaultdict(list)
    for row in observations:
        grouped[(row["cohort"], row["split"], row["modality"], row["source"])].append(row)
    tables = {"pair": [], "query": [], "subject": []}
    index = []
    for (cohort, split, modality, source), rows in sorted(grouped.items()):
        folds = len({row["fold"] for row in rows})
        seeds = sorted({row["seed"] for row in rows})
        split_label = "standard pair split" if split == "pair" else f"{split}-held-out"
        count_label = (f"seed {seeds[0]}" if split == "pair" else
                       f"{folds}/10 folds; seeds {','.join(map(str, seeds))}")
        title = (f"{cohort.replace('_', ' ')} | {split_label} | "
                 f"{modality.replace('_', ' ')} | All sources ({count_label})")
        slug = f"{cohort}__{split}__{modality}__{source}"
        render_figure(rows, title, figures / slug)
        tables[split].append(render_table(rows, title))
        index.append(f"- {title}: [PDF](figures/{slug}.pdf) | [PNG](figures/{slug}.png)")
    for split, content in tables.items():
        chunks = ["\n".join(content[i:i + 4]) for i in range(0, len(content), 4)]
        filename = "main_tables.tex" if split == "pair" else f"{split}_held_out_tables.tex"
        (OUTPUT / filename).write_text(
            "\n\\clearpage\n".join(chunks), encoding="utf-8")
    notes = [
        "# Mixed-source Transformer BPR results",
        "",
        f"Snapshot generated at {datetime.now(timezone.utc).isoformat()} (UTC).",
        "Generated from mixed-source Transformer runs with a Slurm COMPLETED state and saved",
        "pooled all-source test metrics. Task-only and per-source results are excluded.",
        "Regenerate with `python findings/transformer_bpr_report.py` on the Slurm cluster.",
        "Main results use a single seed-42 standard pair-level split, not a held-out fold.",
        "The per-source split is approximately 80/10/10 train/validation/test and is disjoint",
        "at pair-index level; it does not hold out entire subjects or queries, and repeated",
        "texts or trials may occur across partitions.",
        "",
        "Experiments are separated by batch and split; independently submitted batches are not",
        "combined. All-source metrics use that run's pooled test-document index.",
        "For held-out results, grey bars are mean unique-document counts, averaged over seeds",
        "within a fold and then over completed folds; lines use the same aggregation. Main",
        "results show the document count and metrics for the single run.",
        "Bars show the EEG evaluation's index; noise evaluation rebuilds its index independently,",
        "so dynamic masking can produce a different set and number of documents.",
        "Folds are not independent replicates, and 10/10 denotes folds, not independent seeds.",
        "Task response documents are not masked.",
        "The evaluation code reports Hit@10 as zero when the candidate pool contains fewer than",
        "10 documents. Those erroneous values are suppressed, not corrected; an aggregate point",
        "is unavailable if any contributing run has that problem. The original values are retained",
        "in the CSV's raw columns.",
        "These results are descriptive, and candidate pools differ across runs. Missing, running",
        "and unsuccessful runs are not counted.",
        "The separate combined-task expanded-index files are 90%-only evaluations and are not",
        "interchangeable with these six-level source/pooled plots.",
        "",
        f"Included runs: {len(included)}. Excluded runs with configurations: {len(excluded)}.",
        "See [fold-level metrics](fold_metrics.csv) and [excluded runs](excluded_runs.csv).",
        "",
        "## LaTeX tables",
        "- [Standard pair-split main tables](main_tables.tex)",
        "- [Query-held-out tables](query_held_out_tables.tex)",
        "- [Subject-held-out tables](subject_held_out_tables.tex)",
        "",
        "## Figures",
        *index,
        "",
    ]
    (OUTPUT / "README.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Included {len(included)} runs; excluded {len(excluded)}; generated {len(grouped)} figures.")
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
