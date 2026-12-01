import pandas as pd
import pytest
from src.data import load_dataset, combine_text

def test_load_dataset_adds_optional_columns(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"CONTENT": ["hello", "hello again", "spam", "spam again"], "CLASS": [0, 0, 1, 1]}).to_csv(path, index=False)
    frame = load_dataset(path)
    assert "AUTHOR" in frame and "VIDEO_NAME" in frame

def test_invalid_labels_raise(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"CONTENT": ["a", "b"], "CLASS": [0, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path)

def test_combines_original_notebook_fields():
    frame = pd.DataFrame({"CONTENT": ["comment"], "AUTHOR": ["user"], "VIDEO_NAME": ["video"]})
    assert combine_text(frame).iloc[0] == "comment user video"
