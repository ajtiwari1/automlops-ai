from io import BytesIO
from unittest.mock import Mock

import pytest
from starlette.datastructures import UploadFile

import services.dataset_service as dataset_service


class FakeDatabase:
    def __init__(self):
        self.added = None

    def add(self, value):
        self.added = value

    def commit(self):
        pass

    def refresh(self, value):
        pass

    def rollback(self):
        pass


@pytest.mark.asyncio
async def test_csv_upload_profiles_arbitrary_column_names(monkeypatch):
    storage = Mock()
    monkeypatch.setattr(dataset_service, "s3_client", storage)
    database = FakeDatabase()
    upload = UploadFile(
        filename="customer-data.csv",
        file=BytesIO(
            b"Account age (years),Locale / region,Subscribed?\n"
            b"31,North,yes\n"
            b",South,no\n"
        ),
    )

    response = await dataset_service.upload_dataset(upload, database)

    assert response["row_count"] == 2
    assert response["column_count"] == 3
    assert response["profile"]["columns"] == [
        "Account age (years)",
        "Locale / region",
        "Subscribed?",
    ]
    assert response["profile"]["missing_values"]["Account age (years)"] == 1
    assert database.added.storage_uri == response["storage_uri"]
    storage.upload_fileobj.assert_called_once()


def test_dataset_service_uses_path_style_minio_client():
    addressing_style = (
        dataset_service.s3_client.meta.config.s3["addressing_style"]
    )

    assert addressing_style == "path"


def test_download_paths_do_not_collide_for_equal_filenames(monkeypatch):
    storage = Mock()
    monkeypatch.setattr(dataset_service, "s3_client", storage)

    first = dataset_service.download_dataset(
        "s3://datasets/first/data.csv"
    )
    second = dataset_service.download_dataset(
        "s3://datasets/second/data.csv"
    )

    assert first != second
    assert first.endswith("/data.csv")
    assert second.endswith("/data.csv")
