import importlib


def test_kaggle_tool_has_every_package_it_needs():
    """Kaggle's tool imports `six` without installing it; this fails in a clean image if it is missing."""
    importlib.import_module("kaggle.api.kaggle_api_extended")
