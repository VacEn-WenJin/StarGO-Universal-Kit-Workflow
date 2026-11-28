import unittest
import pandas as pd, numpy as np
from sukw.catalog import reconcile


class ReleaseMembershipTest(unittest.TestCase):
    def test_nested_and_adjacent_fields(self):
        stars = pd.DataFrame(
            {
                "source_id": np.arange(100, 150, dtype=np.int64),
                "ra": np.arange(50) * 0.02,
                "dec": 20.0,
                "parallax": 2.0,
                "pmra": 1.0,
                "pmdec": 2.0,
                "phot_g_mean_mag": 12.0,
                "phot_bp_mean_mag": 13.0,
                "phot_rp_mean_mag": 11.0,
            }
        )
        a = stars.iloc[:30].assign(cluster_name="A")
        copy = a.iloc[:20].assign(cluster_name="Nested")
        b = stars.iloc[25:].assign(cluster_name="B")
        refs = pd.concat([a.iloc[:20], copy.iloc[:15], b.iloc[5:]]).assign(prob=1.0)
        src = pd.concat([a, copy, b], ignore_index=True)
        out, d, _ = reconcile(src, refs, core_distance=3.0)
        again, _, _ = reconcile(
            src.sample(frac=1, random_state=2), refs, core_distance=3.0
        )
        self.assertEqual(len(out), 50)
        self.assertTrue(out.source_id.is_unique)
        self.assertEqual(set(out.cluster_name), {"A", "B"})
        self.assertEqual(
            d.set_index("cluster_name").at["Nested", "representative"], "A"
        )
        pd.testing.assert_frame_equal(out, again)


if __name__ == "__main__":
    unittest.main()
