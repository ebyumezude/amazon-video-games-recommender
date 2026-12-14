import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from engine import metrics, rank, score


class Tests(unittest.TestCase):
    def test_mask(self):
        self.assertEqual(rank(np.array([2, 8, 4]), np.array([False, True, False])).tolist(), [2, 0])

    def test_discount(self):
        p, r, n = metrics(np.array([0, 1]), np.array([False, True, True]))
        self.assertEqual((p, r), (.5, .5))
        self.assertAlmostEqual(n, 1 / (1 + np.log2(3)))

    def test_empty(self):
        model = {k: np.eye(2) for k in ("Text", "Item", "SVD")}
        self.assertFalse(score(np.zeros(2), model)["Hybrid"].any())

    def test_application(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.subheader[0].value, "Your matches")
        app.selectbox[0].select("PC").run()
        self.assertIn("PC", app.caption[1].value)
        app.multiselect[0].set_value([]).run()
        self.assertEqual(app.subheader[0].value, "Popular before 2020")
