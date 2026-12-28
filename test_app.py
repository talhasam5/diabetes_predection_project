import unittest
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard(self):
        app = AppTest.from_file("streamlit_app.py", default_timeout=40).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "97.09%")
        app.selectbox[0].select("majority_baseline").run()
        self.assertEqual(app.metric[2].value, "0.00%")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Predicted label", app.info[0].value)
