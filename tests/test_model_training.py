import hashlib
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import rotate

from pspi.model import build_model
from pspi.training import augmentation_angles, experimental_order, prepare_training_set


RELEASE = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def test_model_signature_and_training_loss(self):
        model = build_model()
        self.assertEqual(model.name, "MRDM_Simplified_DualIn")
        self.assertEqual([tensor.name for tensor in model.inputs], ["input_lf", "input_hf"])
        self.assertEqual(model.input_shape, [(None, 32, 32, 1), (None, 32, 32, 1)])
        self.assertEqual(model.output_shape, (None, 16, 16, 1))
        self.assertFalse(model.compiled)

        compiled = build_model(compile_for_training=True)
        self.assertEqual(compiled.loss, "mae")
        self.assertEqual(compiled.optimizer.__class__.__name__, "Adam")
        self.assertAlmostEqual(float(compiled.optimizer.learning_rate.numpy()), 1e-4)
        self.assertEqual(compiled.get_layer("DomainAttention").lam_ent, 0.0)

    def test_frozen_checkpoint_loads_and_predicts(self):
        checkpoint = RELEASE / "checkpoints" / "aupd_experimental.weights.h5"
        if not checkpoint.is_file():
            self.skipTest("Install the experimental checkpoint to exercise weight loading.")
        expected = "9150a6425ea1a9a80ba3d007ca02ef4bb83d8653d14df2ca2b07ce901e8ac63f"
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), expected)
        model = build_model()
        model.load_weights(checkpoint)
        channel = np.zeros((1, 32, 32, 1), dtype=np.float32)
        patches = model([channel, channel], training=False).numpy()
        alpha = model.get_layer("DomainAttention").last_alpha.numpy()
        self.assertEqual(patches.shape, (1, 16, 16, 1))
        self.assertTrue(np.all(np.isfinite(patches)))
        np.testing.assert_allclose(alpha.sum(axis=1), 1, atol=2e-6)


class TrainingRecipeTests(unittest.TestCase):
    def test_recovers_original_rng_streams(self):
        original_rng = np.random.RandomState(42)
        original_scan_indices = original_rng.choice(160000, 15000, replace=False)
        original_angles = np.array([
            [original_rng.uniform(-180, 180) for _ in range(15000)]
            for _ in range(4)
        ])
        scan_indices, angles = augmentation_angles()
        np.testing.assert_array_equal(scan_indices, original_scan_indices)
        np.testing.assert_array_equal(angles, original_angles)

        order_rng = np.random.RandomState(42)
        order_rng.choice(90000, size=5, replace=False)
        expected = order_rng.choice(75000, 75000, replace=False)
        np.testing.assert_array_equal(experimental_order(), expected)

    def test_smoke_uses_a_subset_of_original_entry_order(self):
        order = experimental_order(pair_limit=7)
        np.testing.assert_array_equal(
            order, experimental_order()[experimental_order() % 15000 < 7]
        )
        self.assertEqual(len(order), 35)

    def test_real_aupd_pairs_use_same_angles_and_crop_after_rotation(self):
        data = RELEASE / "data" / "aupd_training.h5"
        if not data.is_file():
            self.skipTest("Install the AuPd training data to compare prepared real pairs.")
        from pspi.preprocessing import preprocess

        x, y, indices, angles, order = prepare_training_set(data, pair_limit=7)
        with h5py.File(data) as source:
            diffraction = source["data_k"][:7]
            phase = source["teacher_phase"][:7]
            np.testing.assert_array_equal(indices, source["scan_indices"][:7])
        for i, entry in enumerate(order):
            repeat, row = divmod(entry, 15000)
            frame, target = diffraction[row], phase[row]
            if repeat:
                angle = angles[repeat - 1, row]
                frame = rotate(frame, angle, reshape=False, order=1, mode="reflect")
                target = rotate(target, angle, reshape=False, order=1, mode="reflect")
            np.testing.assert_array_equal(x[i], preprocess(frame[None])[0])
            np.testing.assert_array_equal(y[i], target[23:39, 23:39].astype(np.float32))


if __name__ == "__main__":
    unittest.main()
