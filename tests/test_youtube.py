from src.youtube import fetch_video_comments
import pytest

def test_requires_api_key():
    with pytest.raises(ValueError):
        fetch_video_comments("abc", "")
