"""Detection primitive tests on permitted images. Does not open the 600-image set."""

import unittest

from PIL import Image

from .detect import compare_images, hamming_min, open_rgb
from .protocol import PROJECT_ROOT, TRAIN_SPLIT
from .universe import read_lines


class DetectTests(unittest.TestCase):
    def setUp(self):
        path = read_lines(TRAIN_SPLIT)[0]
        self.rgb = open_rgb(PROJECT_ROOT / path, False)

    def test_identity_is_detected(self):
        result = compare_images(self.rgb, self.rgb.copy())
        self.assertTrue(result["pixel_sha_equal"])
        self.assertEqual(result["min_hash"], 0)
        self.assertGreaterEqual(result["zncc"], 0.99)
        self.assertTrue(result["found_by_any"])

    def test_hflip_is_detected_without_relying_on_file_sha(self):
        flipped = self.rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        result = compare_images(flipped, self.rgb)
        self.assertFalse(result["pixel_sha_equal"])
        self.assertLessEqual(result["min_hash"], 12)
        self.assertTrue(result["found_by_any"])

    def test_hamming_zero_on_identical_hashes(self):
        from .detect import dihedral_features
        features = dihedral_features(self.rgb)
        self.assertEqual(hamming_min(features["phash"], features["phash"]), 0)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DetectTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
