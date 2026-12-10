import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transformer_bpr_report import LEVELS, aggregate, find_runs, metric_value, read_observations, render_table


class TransformerReportTests(unittest.TestCase):
    def test_old_noise_is_only_assigned_to_primary_masking(self):
        data = {"test_ranking/noise/rr": 0.2}
        self.assertEqual(metric_value(data, 90, "rr", noise=True), 0.2)
        self.assertIsNone(metric_value(data, 25, "rr", noise=True))

    def test_fold_means_get_equal_weight_even_with_missing_seed(self):
        rows = [
            {"fold": 1, "level": 90, "rr": 0.0},
            {"fold": 1, "level": 90, "rr": 1.0},
            {"fold": 2, "level": 90, "rr": 1.0},
            {"fold": 3, "level": 90, "rr": None},
        ]
        value, _, count = aggregate(rows, "rr", 90)
        self.assertEqual(value, 0.75)
        self.assertEqual(count, 2)

    def test_masking_specific_noise_takes_precedence(self):
        data = {"test_ranking/noise/rr": 0.2, "test_ranking/noise/masking_90/rr": 0.3}
        self.assertEqual(metric_value(data, 90, "rr", noise=True), 0.3)

    def test_invalid_hit_at_10_does_not_change_the_fold_population(self):
        rows = [
            {"fold": 1, "level": 90, "hit_at_10": 0.8},
            {"fold": 2, "level": 90, "hit_at_10": None},
        ]
        self.assertEqual(aggregate(rows, "hit_at_10", 90), (None, None, 0))

    def test_reads_only_pooled_all_source_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "run" / "test_by_source"
            folder.mkdir(parents=True)
            metrics = {}
            for level in LEVELS:
                prefix = f"test_ranking/masking_{level}"
                metrics.update({f"{prefix}/num_unique_documents": 11,
                                f"{prefix}/rr": 0.2, f"{prefix}/hit_at_1": 0.1,
                                f"{prefix}/hit_at_10": 0.5})
            (folder / "all_sources_metrics.json").write_text(json.dumps(metrics))
            (folder / "alice_metrics.json").write_text("not valid JSON")
            run = {"directory": root / "run", "cohort": "mixed", "batch": "batch",
                   "name": "run", "split": "query", "modality": "reading",
                   "fold": 1, "seed": 42, "status": "completed"}
            with patch("transformer_bpr_report.ROOT", root):
                rows = read_observations([run])
            self.assertEqual(len(rows), len(LEVELS))
            self.assertEqual({row["source"] for row in rows}, {"all_sources"})

    def test_discovers_completed_standard_split_without_a_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / "main_batch"
            name = "main_transformer_reading_audio_visual_seed42"
            result = batch / "results" / name
            result.mkdir(parents=True)
            (batch / "logs").mkdir()
            (batch / "logs" / f"{name}-123.out").touch()
            (result / "experiment_config.json").write_text(json.dumps(
                {"eeg_arch": "transformer", "split_strategy": "pair", "seed": 42}
            ))
            (result / "test_by_source").mkdir()
            (result / "test_by_source" / "all_sources_metrics.json").touch()
            with patch("transformer_bpr_report.BPR", root), \
                 patch("transformer_bpr_report.BATCHES", {"main_batch": "mixed_transformer_20261207"}), \
                 patch("transformer_bpr_report.job_states", return_value={"123": "COMPLETED"}):
                included, excluded = find_runs()
            self.assertEqual(len(included), 1)
            self.assertEqual(excluded, [])
            self.assertEqual((included[0]["split"], included[0]["fold"], included[0]["seed"]),
                             ("pair", None, 42))

    def test_main_table_labels_single_split_not_folds(self):
        rows = [{"split": "pair", "fold": None, "seed": 42, "level": level,
                 "documents": 100, "rr": 0.1, "noise_rr": 0.01,
                 "hit_at_1": 0.1, "noise_hit_at_1": 0.01,
                 "hit_at_10": 0.2, "noise_hit_at_10": 0.02} for level in LEVELS]
        table = render_table(rows, "Main result")
        self.assertIn("Single pair-level split; seed 42", table)
        self.assertNotIn("completed folds", table)

    def test_main_results_require_noise_at_every_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "run" / "test_by_source"
            folder.mkdir(parents=True)
            metrics = {f"test_ranking/masking_0/{key}": value for key, value in
                       {"num_unique_documents": 11, "rr": 0.2, "hit_at_1": 0.1,
                        "hit_at_10": 0.5}.items()}
            (folder / "all_sources_metrics.json").write_text(json.dumps(metrics))
            run = {"directory": root / "run", "cohort": "mixed", "batch": "batch",
                   "name": "run", "split": "pair", "modality": "reading",
                   "fold": None, "seed": 42, "status": "completed"}
            with patch("transformer_bpr_report.ROOT", root):
                with self.assertRaisesRegex(ValueError, "Missing noise rr at 0%"):
                    read_observations([run])


if __name__ == "__main__":
    unittest.main()
