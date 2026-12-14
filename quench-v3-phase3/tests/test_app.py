import os
from streamlit.testing.v1 import AppTest

def test_app_runs_without_exception():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
    at = AppTest.from_file(path, default_timeout=120).run()
    assert not at.exception
    assert any("RMSE" in i.value for i in at.info)
