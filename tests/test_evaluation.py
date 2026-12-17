import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evaluation"))
import json
import os
from pathlib import Path
import tempfile
import unittest

from evaluate import evaluate, threshold_from
from metrics import (all_scored, classification, coco, invalid_summary, iou, latency, localization,
                     localization_sweep, primary, score_image, temporal)
from predict import read_export, write_record

GOOD = [10, 10, 30, 30]
WRONG = [45, 45, 60, 60]
INVALID = [20, 20, 20, 25]


def detection(box, score):
    return dict(box=box, score=score, category_id=1)


def image(index, positive, *detections):
    return dict(image_id=str(index), order=index, width=64, height=64, positive=positive,
                ground_truth=[GOOD] if positive else [], predictions=list(detections),
                source_group="reef", recording_id=None, frame_index=None, timestamp_seconds=None)


def example():
    return [image(0, True, detection(GOOD, .8)), image(1, True, detection(WRONG, .6)),
            image(2, True), image(3, False, detection(GOOD, .2)),
            image(4, False, detection(INVALID, .99)), image(5, False)]


class MetricsTests(unittest.TestCase):
    def test_operating_and_ranking_metrics(self):
        result = classification(example(), threshold=.5)
        self.assertAlmostEqual(result["roc_auc"], 7/9)
        self.assertAlmostEqual(result["average_precision"], 5/6)
        point = result["operating_point"]
        self.assertEqual([point[k] for k in ("tp", "fp", "tn", "fn")], [2, 0, 3, 1])
        self.assertAlmostEqual(point["specificity"], 1)
        self.assertAlmostEqual(point["f1"], .8)
        self.assertEqual(result["sweep"][0]["endpoint"], "all_negative")
        self.assertEqual(result["sweep"][-1]["endpoint"], "all_positive")
        self.assertEqual(result["sweep"][-1]["threshold"], 0)

    def test_empty_predictions_and_ties(self):
        rows = [image(0, True), image(1, False)]
        result = classification(rows, threshold=.1)
        self.assertEqual(result["roc_auc"], .5)
        self.assertEqual(result["average_precision"], .5)
        self.assertEqual(score_image(primary(rows[0])), 0)
        self.assertIsNone(classification(rows[:1])["roc_auc"])
        self.assertIsNone(classification(rows[1:])["average_precision"])

    def test_incorrect_localization_and_duplicate_detections(self):
        rows = example()
        rows[0]["predictions"].append(detection(GOOD, .7))
        result = localization(rows, threshold=.5)["matching"]["0.5"]
        self.assertEqual([result[k] for k in ("tp", "fp", "fn")], [1, 2, 2])
        self.assertAlmostEqual(result["mean_best_iou"], 1/3)
        self.assertEqual(iou(GOOD, [20, 10, 40, 30]), 1/3)
        for point in localization_sweep(rows):
            direct = localization(rows, threshold=point["threshold"])["matching"]["0.5"]
            self.assertEqual(point["precision_50"], direct["precision"])
            self.assertEqual(point["recall_50"], direct["recall"])

    def test_invalid_geometry_and_sensitivity(self):
        rows = example()
        raw = list(rows[4]["predictions"])
        rows[4]["predictions"] += [detection([-1, 10, 20, 20], .2), detection([30,20,10,25], .3),
                                   detection([float("nan"), 0, 4, 5], .4)]
        self.assertEqual(primary(rows[4]), [])
        self.assertEqual(score_image(all_scored(rows[4])), .99)
        self.assertEqual(raw[0]["box"], INVALID)
        diag = invalid_summary(rows)
        self.assertEqual((diag["invalid_geometry"], diag["affected_images"], diag["invalid_only_images"]), (4,1,1))
        self.assertLess(classification(rows, all_scored)["roc_auc"], classification(rows)["roc_auc"])
        self.assertEqual(localization(rows, all_scored, .5)["matching"]["0.5"]["fp"], 2)

    def test_temporal_and_latency(self):
        rows = [image(0,False,detection(GOOD,.8)), image(1,True),
                image(2,True,detection(WRONG,.8)), image(3,True,detection(GOOD,.8))]
        for i, r in enumerate(rows):
            r.update(recording_id="video", frame_index=i, timestamp_seconds=i/25, source_group=None)
        report = temporal(rows, .5)["operating_point"]
        self.assertEqual(report["false_alarm_runs"], 1)
        self.assertEqual(report["false_alarm_duration_s"], .04)
        self.assertEqual(report["events"][0]["detection_delay_s"], .04)
        self.assertEqual(report["events"][0]["localization_delay_s"], .08)
        self.assertEqual(latency([dict(images=2,end_to_end_ms=10)])["images_per_second"], 200)

    def test_coco_perfect_wrong_and_empty(self):
        try:
            import pycocotools.coco
        except ImportError:
            if os.environ.get("REQUIRE_COCO_TESTS"):
                raise
            self.skipTest("pycocotools is unavailable")
        perfect = [image(0, True, detection(GOOD, .8)), image(1, False, detection(INVALID, .99))]
        result = coco(perfect)
        for key in ("ap", "ap50", "ap75", "ar1", "ar10", "ar100"):
            self.assertAlmostEqual(result[key], 1)
        self.assertIsNone(result["ap_large"])
        for pred in ([detection(WRONG, .8)], [], [detection(INVALID, .9)]):
            self.assertEqual(coco([image(0, True, *pred), image(1, False)])["ap"], 0)
        self.assertIsNone(coco([image(0, False)])["ap"])

    def test_export_and_plots(self):
        from plots import render
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            export = directory / "raw.jsonl"
            rows = example()
            data = dict(type="run", schema=1, dataset="synthetic", release="synthetic", representation="RGB",
                        manifest_sha256="example", expected_images=len(rows), partial=False, adapter={"model":"test"})
            batch = dict(type="timing", images=len(rows), image_ids=[r["image_id"] for r in rows], end_to_end_ms=7)
            with export.open("w", encoding="utf-8") as stream:
                write_record(stream, **data)
                for r in rows:
                    write_record(stream, type="image", **r)
                write_record(stream, **batch)
                write_record(stream, type="complete", images=len(rows))
            metadata, images, batches = read_export(export)
            self.assertEqual(images[4]["predictions"][0]["box"], INVALID)
            provenance = directory / "threshold.json"
            record = dict(source="external", source_groups_disjoint=True, model="test", representation="RGB",
                          threshold=.5, calibration_manifest_sha256="development", selection_rule="Frozen synthetic test")
            provenance.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                threshold_from(provenance, metadata)
            record["source"] = "development"
            provenance.write_text(json.dumps(record), encoding="utf-8")
            frozen = threshold_from(provenance, metadata)
            report = evaluate(metadata, images, batches, frozen, coco_enabled=False)
            render(report, directory)
            for name in ("roc", "pr", "threshold_sweep", "localization_sweep", "confusion_matrix", "source_groups"):
                self.assertTrue((directory / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
            export.write_text(export.read_text().rsplit('{"type":"complete"', 1)[0])
            with self.assertRaises(ValueError):
                read_export(export)


if __name__ == "__main__":
    unittest.main()
