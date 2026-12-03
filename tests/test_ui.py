"""Streamlit interactions with the real model and mocked speech."""
import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


class UITests(unittest.TestCase):
    def test_research_navigation_and_heldout(self):
        app = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertTrue(any('Demonstration only — replay data may include model training data' in x.value for x in app.info))
        for page in ['Evaluation', 'Model Comparison', 'Research / About']:
            app.radio(key='navigation').set_value(page).run()
            self.assertFalse(app.exception)
        app.radio(key='navigation').set_value('Held-Out Demo').run()
        app.button(key='start').click().run()
        self.assertFalse(app.exception)
        self.assertIn('S001 R04', app.session_state.controller.latest.trial.source)
        self.assertTrue(any('Actual dataset label:' in x.value for x in app.markdown))
        self.assertEqual(app.session_state.controller.processed, 1)
        app.selectbox(key='heldout_run').set_value('R08').run()
        self.assertEqual(app.session_state.controller.processed, 0)
        app.button(key='start').click().run()
        self.assertIn('S001 R08', app.session_state.controller.latest.trial.source)

    def test_command_flow(self):
        app = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider(key="threshold").value, 0.7)
        self.assertFalse(app.checkbox(key="debug").value)
        app.button(key="start").click().run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["RIGHT", "96.04%", "NO"])
        self.assertEqual(len(app.get("vega_lite_chart")), 1)
        self.assertFalse(any("Actual dataset label:" in m.value for m in app.markdown))
        app.checkbox(key="debug").check().run()
        self.assertTrue(any("Actual dataset label: RIGHT" in m.value for m in app.markdown))
        app.checkbox(key="audio").check().run()
        with patch("src.twss.speech.Speaker.speak") as speak:
            app.button(key="speak").click().run()
            speak.assert_called_once_with("No.")
        app.slider(key="threshold").set_value(0.99).run()
        self.assertEqual([m.value for m in app.metric], ["UNKNOWN", "96.04%", "—"])
        self.assertIsNone(app.session_state.controller.latest.sentence)
        self.assertTrue(app.button(key="speak").disabled)
        self.assertEqual(app.session_state.controller.processed, 1)
        app.button(key="start").click().run()
        self.assertEqual(app.session_state.controller.processed, 2)
        self.assertEqual(app.metric[1].value, "72.14%")
        app.button(key="reset").click().run()
        self.assertEqual(app.session_state.controller.processed, 0)
        self.assertIsNone(app.session_state.controller.latest)
        self.assertFalse(app.exception)

    def test_exhaustion_and_failure(self):
        app = AppTest.from_file(APP_PATH, default_timeout=30).run()
        app.button(key="start").click().run()
        controller = app.session_state.controller
        controller.trials = iter(())
        app.button(key="start").click().run()
        self.assertTrue(controller.exhausted)
        self.assertIsNone(controller.latest)
        self.assertTrue(app.button(key="speak").disabled)
        app.run()
        self.assertTrue(app.button(key="start").disabled)
        app.button(key="reset").click().run()
        def broken_source():
            raise OSError("Simulated source failure")
            yield
        app.session_state.controller.trials = broken_source()
        app.button(key="start").click().run()
        self.assertIn("Simulated source failure", app.session_state.status)
        self.assertIsNone(app.session_state.controller.latest)
        self.assertFalse(app.exception)


