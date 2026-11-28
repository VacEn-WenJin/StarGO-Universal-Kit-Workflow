import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock
import numpy as np
from astropy.table import Table
from sukw.acquisition import fetch_pair, field_volume, volume_mask


class AcquisitionTest(unittest.TestCase):
    def test_sightline_apertures(self):
        angle, sphere = field_volume(0, 0, 100, 10)
        self.assertAlmostEqual(angle, np.degrees(np.arcsin(0.1)))
        _, cylinder = field_volume(0, 0, 100, 10, 6)
        ra = np.array([0, 0, 3, 12])
        plx = 1000 / np.array([100, 108, 100, 100])
        np.testing.assert_equal(
            volume_mask(ra, np.zeros(4), plx, sphere), [True, True, True, False]
        )
        np.testing.assert_equal(
            volume_mask(ra, np.zeros(4), plx, cylinder), [True, False, True, False]
        )

    def test_archived_mock_pair_and_source_precision(self):
        try:
            import pyvo
        except ImportError:
            self.skipTest("Install the archive extra to test TAP I/O")
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            t = Table(
                dict(
                    source_id=np.array(
                        [9007199254740993, 9007199254740995], dtype="int64"
                    ),
                    ra=[1.0, 50.0],
                    dec=[0.0, 0.0],
                    parallax=[2.0, 2.0],
                    parallax_error=[0.02, 0.02],
                    popid=[1, 1],
                )
            )
            t.write(base / "mock.fits")
            result = Mock(status=("OK", ""))
            result.to_table.return_value = t[:1]
            with patch("pyvo.dal.TAPService") as service:
                service.return_value.run_sync.return_value = result
                fetch_pair(
                    1,
                    0,
                    0.2,
                    base / "result",
                    synchronous=True,
                    mock_file=base / "mock.fits",
                )
                self.assertEqual(service.call_count, 1)
            self.assertEqual(
                list(Table.read(base / "result/mock.fits")["source_id"]),
                [9007199254740993],
            )
            self.assertIn(
                "angular_radius_deg", (base / "result/geometry.json").read_text()
            )
