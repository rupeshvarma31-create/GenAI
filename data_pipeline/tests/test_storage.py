import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from data_pipeline.storage import StorageClient


def test_upload_file_returns_object_url():
    client = StorageClient.__new__(StorageClient)
    client._client = MagicMock()
    client._client.fput_object.return_value = None
    client.endpoint = "localhost:9000"
    client.secure = False

    with patch("builtins.open"), patch("pathlib.Path.exists", return_value=True):
        url = client.upload_file("test-bucket", "scans/scan1.dcm", "/tmp/scan1.dcm")

    assert url == "http://localhost:9000/test-bucket/scans/scan1.dcm"
    client._client.fput_object.assert_called_once_with("test-bucket", "scans/scan1.dcm", "/tmp/scan1.dcm")


def test_ensure_bucket_creates_if_not_exists():
    client = StorageClient.__new__(StorageClient)
    client._client = MagicMock()
    client._client.bucket_exists.return_value = False

    client.ensure_bucket("new-bucket")

    client._client.make_bucket.assert_called_once_with("new-bucket")


def test_ensure_bucket_skips_if_exists():
    client = StorageClient.__new__(StorageClient)
    client._client = MagicMock()
    client._client.bucket_exists.return_value = True

    client.ensure_bucket("existing-bucket")

    client._client.make_bucket.assert_not_called()
