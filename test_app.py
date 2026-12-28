import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class StudioTest(unittest.TestCase):
    def test_real_entry_point_and_controls(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=30).run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.metric[0].label,"Valid unique rows")
        self.assertEqual(app.metric[1].label,"Unseen test rows")
        original=app.metric[4].value
        app.slider[0].set_value(35).run()
        self.assertEqual(len(app.exception),0)
        self.assertNotEqual(app.metric[4].value,original)
        self.assertEqual(len(app.tabs),3)
        self.assertEqual(len(app.dataframe),2)

if __name__ == "__main__": unittest.main()
