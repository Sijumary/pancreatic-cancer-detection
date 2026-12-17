"""Comprehensive unit & regression test suite for pancreatic-cancer-detection.

Compatible with both `pytest` and standard-library `python -m unittest discover -s tests`.
"""

from __future__ import annotations

import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    create_patient_splits,
    extract_2_5d_slab,
    extract_patient_id,
    window_and_normalize_hu,
)
from data_processing.preprocess_dataset import preprocess_volume_array
from immunotherapy.antigen_predictor import predict_best_antigen
from immunotherapy.crs_risk import estimate_crs_risk
from immunotherapy.immune_pipeline import run_immune_optimization
from immunotherapy.tme_score import compute_tme_hostility_score
from inference.analyze_ct_volume import compute_physical_volume, postprocess_3d_masks
from radiomics_pipeline.predict_cancer_risk import (
    normalize_model_artifact,
    predict_risk_from_features,
)
from radiomics_pipeline.radiomics_feature_extraction import compute_numpy_radiomics_features
from radiomics_pipeline.train_xgboost import compute_feature_stats, select_non_collinear_features
from training.dataset import CTSegmentationDataset, load_slice_and_mask_arrays
from training.metrics import compute_binary_segmentation_metrics


class DummyPipeline:
    """Lightweight mock sklearn pipeline for testing serialization & feature alignment without xgboost."""

    steps = [("mock", object())]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        vals = df.to_numpy(dtype=np.float64)
        score = float(1.0 / (1.0 + np.exp(-np.nanmean(vals) * 0.01)))
        return np.array([[1.0 - score, score]], dtype=np.float64)


class TestRepositoryCompilation(unittest.TestCase):
    def test_all_python_files_compile_cleanly(self) -> None:
        """Regression test against merge conflict markers (`<<<<<<<`) or syntax errors."""
        excluded_dirs = {".git", "medical_env", "venv", ".venv", "__pycache__"}
        py_files = [
            p
            for p in PROJECT_ROOT.rglob("*.py")
            if not any(part in excluded_dirs for part in p.relative_to(PROJECT_ROOT).parts)
        ]
        self.assertGreaterEqual(len(py_files), 20)
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            for line in source.splitlines():
                self.assertFalse(
                    line.startswith(("<<<<<<<", "=======", ">>>>>>>")),
                    f"Unresolved merge conflict marker in {py_file}",
                )
            py_compile.compile(str(py_file), doraise=True)


class TestConfigAndHUWindowing(unittest.TestCase):
    def test_hu_windowing_resists_bone_outliers(self) -> None:
        """A +2500 HU bone spike must not shift soft-tissue (+70 HU) normalized intensity."""
        slice_no_bone = np.array([[-1000.0, 70.0, 200.0]], dtype=np.float32)
        slice_with_bone = np.array([[-1000.0, 70.0, 2500.0]], dtype=np.float32)

        w1 = window_and_normalize_hu(slice_no_bone, hu_min=-100.0, hu_max=240.0)
        w2 = window_and_normalize_hu(slice_with_bone, hu_min=-100.0, hu_max=240.0)

        self.assertAlmostEqual(float(w1[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(w2[0, 1]), 0.5, places=5)
        self.assertEqual(float(w1[0, 0]), 0.0)
        self.assertEqual(float(w2[0, 2]), 1.0)

    def test_2_5d_slab_boundary_clamping(self) -> None:
        vol = np.zeros((8, 8, 4), dtype=np.uint8)
        for z in range(4):
            vol[:, :, z] = z * 10
        slab_first = extract_2_5d_slab(vol, z_idx=0, context_slices=1)
        self.assertEqual(slab_first.shape, (8, 8, 3))
        self.assertEqual(list(slab_first[0, 0]), [0, 0, 10])

        slab_last = extract_2_5d_slab(vol, z_idx=3, context_slices=1)
        self.assertEqual(list(slab_last[0, 0]), [20, 30, 30])

    def test_patient_splits_are_disjoint_and_complete(self) -> None:
        pids = [f"pancreas_{i:03d}" for i in range(1, 21)]
        splits = create_patient_splits(pids, train_ratio=0.75, val_ratio=0.15, seed=42)
        train_s, val_s, test_s = set(splits["train"]), set(splits["val"]), set(splits["test"])

        self.assertTrue(train_s.isdisjoint(val_s))
        self.assertTrue(train_s.isdisjoint(test_s))
        self.assertTrue(val_s.isdisjoint(test_s))
        self.assertEqual(train_s | val_s | test_s, set(pids))
        self.assertEqual(extract_patient_id("pancreas_014_z032.png"), "pancreas_014")
        self.assertEqual(extract_patient_id("pancreas_014.nii.gz"), "pancreas_014")


class TestPreprocessingAndDataset(unittest.TestCase):
    def test_mask_scaling_bug_is_fixed_for_new_and_legacy_masks(self) -> None:
        """Regression test for the critical v1 `1/255 = 0.0039` pancreas mask target bug."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            mask_dir = tmp_path / "masks"
            mc_dir = tmp_path / "mc_masks"

            ct_vol = np.random.uniform(-120.0, 260.0, size=(32, 32, 6)).astype(np.float32)
            mask_vol = np.zeros((32, 32, 6), dtype=np.uint8)
            mask_vol[8:20, 8:20, 2] = 1  # pancreas parenchyma
            mask_vol[12:16, 12:16, 2] = 2  # tumor mass

            records = preprocess_volume_array(
                img_vol=ct_vol,
                mask_vol=mask_vol,
                patient_id="pancreas_001",
                split="train",
                out_image_dir=img_dir,
                out_mask_dir=mask_dir,
                out_multiclass_dir=mc_dir,
                target_mode="pancreas",
                context_slices=1,
                neg_ratio=0.5,
            )
            self.assertGreaterEqual(len(records), 1)

            manifest_path = tmp_path / "manifest.csv"
            pd.DataFrame(records).to_csv(manifest_path, index=False)

            ds = CTSegmentationDataset(
                image_dir=img_dir,
                mask_dir=mask_dir,
                manifest_csv=manifest_path,
                split="train",
                in_channels=3,
                augment=False,
            )
            self.assertEqual(len(ds), len(records))

            # Find positive slice z=2
            pos_idx = [i for i, f in enumerate(ds.images) if f.endswith("_z002.png")][0]
            img_chw, mask_chw = ds.get_numpy_item(pos_idx)
            self.assertEqual(img_chw.shape, (3, 32, 32))
            self.assertEqual(mask_chw.shape, (1, 32, 32))
            self.assertEqual(set(np.unique(mask_chw).tolist()), {0.0, 1.0})

            # Also verify legacy unscaled mask PNG (pixels 0, 1, 2) still produces clean {0.0, 1.0}!
            legacy_mask_path = tmp_path / "legacy_mask.png"
            cv2.imwrite(str(legacy_mask_path), mask_vol[:, :, 2])
            _, legacy_bin = load_slice_and_mask_arrays(img_dir / "pancreas_001_z002.png", legacy_mask_path)
            self.assertEqual(set(np.unique(legacy_bin).tolist()), {0.0, 1.0})

            # Verify 3-class mode preserves {0, 1, 2}
            _, mc_mask = load_slice_and_mask_arrays(
                img_dir / "pancreas_001_z002.png", mc_dir / "pancreas_001_z002.png", multiclass=True
            )
            self.assertEqual(set(np.unique(mc_mask).tolist()), {0, 1, 2})


class TestMetricsAndInferencePostprocessing(unittest.TestCase):
    def test_binary_segmentation_metrics(self) -> None:
        gt = np.zeros((16, 16), dtype=np.float32)
        gt[4:12, 4:12] = 1.0
        exact = compute_binary_segmentation_metrics(gt, gt)
        self.assertAlmostEqual(exact["dice"], 1.0, places=4)
        self.assertAlmostEqual(exact["iou"], 1.0, places=4)

        empty = np.zeros((16, 16), dtype=np.float32)
        empty_metrics = compute_binary_segmentation_metrics(empty, empty)
        self.assertEqual(empty_metrics["dice"], 1.0)

    def test_physical_volume_respects_anisotropic_spacing(self) -> None:
        mask = np.zeros((10, 10, 10), dtype=np.uint8)
        mask[:5, :4, :2] = 1  # 40 voxels
        stats = compute_physical_volume(mask, voxel_spacing_mm=(0.75, 0.75, 2.5))
        self.assertEqual(stats["voxel_count"], 40)
        # 40 * (0.75 * 0.75 * 2.5) = 40 * 1.40625 = 56.25 mm³
        self.assertAlmostEqual(stats["volume_mm3"], 56.25, places=2)
        self.assertAlmostEqual(stats["volume_ml"], 0.056, places=3)

    def test_3d_postprocessing_suppresses_distant_false_positives(self) -> None:
        p_prob = np.zeros((32, 32, 3), dtype=np.float32)
        t_prob = np.zeros((32, 32, 3), dtype=np.float32)
        p_prob[6:16, 6:16, 1] = 0.9
        t_prob[8:13, 8:13, 1] = 0.9  # true lesion inside pancreas
        t_prob[26:30, 26:30, 1] = 0.9  # false positive far outside pancreas

        p_bin, t_bin, mc = postprocess_3d_masks(p_prob, t_prob, threshold=0.5)
        self.assertGreater(int(np.sum(t_bin[8:13, 8:13, 1])), 0)
        self.assertEqual(int(np.sum(t_bin[26:30, 26:30, 1])), 0)
        self.assertEqual(set(np.unique(mc).tolist()), {0, 1, 2})


class TestRadiomicsAndImmunotherapy(unittest.TestCase):
    def test_numpy_3d_radiomics_and_non_saturating_tme_score(self) -> None:
        yy, xx, zz = np.ogrid[:24, :24, :24]
        sphere_mask = (((xx - 12) ** 2 + (yy - 12) ** 2 + (zz - 12) ** 2) <= 36).astype(np.uint8)

        # Homogeneous smooth CT sphere
        smooth_ct = np.full((24, 24, 24), 75.0, dtype=np.float32)
        smooth_feats = compute_numpy_radiomics_features(smooth_ct, sphere_mask, spacing_mm=(1.0, 1.0, 1.0))
        self.assertIn("original_firstorder_Mean", smooth_feats)
        self.assertIn("original_shape_Sphericity", smooth_feats)
        self.assertIn("original_glcm_Contrast", smooth_feats)
        self.assertGreater(smooth_feats["original_shape_Sphericity"], 0.65)

        # Heterogeneous, jagged noisy mass
        rng = np.random.default_rng(42)
        noisy_ct = rng.uniform(-80.0, 220.0, size=(24, 24, 24)).astype(np.float32)
        jagged_mask = sphere_mask.copy()
        jagged_mask[::2, ::2, :] = 0
        jagged_mask[10:14, 10:14, 10:14] = 1
        rough_feats = compute_numpy_radiomics_features(noisy_ct, jagged_mask, spacing_mm=(1.0, 1.0, 1.0))

        tme_smooth = compute_tme_hostility_score(smooth_feats)
        tme_rough = compute_tme_hostility_score(rough_feats)

        # Neither saturates blindly to 1.000, and heterogeneous jagged ROI scores strictly higher hostility!
        self.assertLess(tme_smooth["tme_hostility_score"], 0.45)
        self.assertGreater(tme_rough["tme_hostility_score"], tme_smooth["tme_hostility_score"])
        self.assertLess(tme_rough["tme_hostility_score"], 1.0)

        # Full immune pipeline runs cleanly without circular import or KeyError
        report = run_immune_optimization(rough_feats, cancer_risk_probability=0.82, verbose=False)
        self.assertEqual(len(report["antigen_targets"]), 4)
        self.assertIn(
            report["crs_risk"]["crs_grade"],
            {"LOW_RESEARCH_SIGNAL", "MODERATE_RESEARCH_SIGNAL", "ELEVATED_RESEARCH_SIGNAL"},
        )

        # Empty feature dictionary fallback never raises KeyError
        empty_tme = compute_tme_hostility_score({})
        self.assertEqual(empty_tme["tme_hostility_score"], 0.5)

    def test_collinearity_filter_and_legacy_tuple_artifact_compatibility(self) -> None:
        df = pd.DataFrame(
            {
                "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
                "f1_dup": [2.0, 4.0, 6.0, 8.0, 10.0],  # r = 1.0 collinear duplicate
                "const": [7.0, 7.0, 7.0, 7.0, 7.0],  # zero variance
                "f2": [5.0, 1.0, 4.0, 2.0, 3.0],
            }
        )
        kept = select_non_collinear_features(df)
        self.assertEqual(kept, ["f1", "f2"])
        stats = compute_feature_stats(df)
        self.assertAlmostEqual(stats["f1"]["mean"], 3.0)

        # Legacy tuple `(model, columns)` from v1 no longer crashes `predict_risk_from_features`
        legacy_tuple = (DummyPipeline(), ["f1", "f2"])
        norm_art = normalize_model_artifact(legacy_tuple)
        prob = predict_risk_from_features({"f1": 10.0, "f2": 20.0, "label": 1}, norm_art)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)


if __name__ == "__main__":
    unittest.main()
