from pathlib import Path
from minio import Minio
from minio.error import S3Error


class StorageClient:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, secure: bool = False):
        self.endpoint = endpoint
        self.secure = secure
        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)

    def ensure_bucket(self, bucket_name: str) -> None:
        if not self._client.bucket_exists(bucket_name):
            self._client.make_bucket(bucket_name)

    def upload_file(self, bucket: str, object_name: str, file_path: str) -> str:
        self._client.fput_object(bucket, object_name, file_path)
        scheme = "https" if self.secure else "http"
        return f"{scheme}://{self.endpoint}/{bucket}/{object_name}"

    def download_file(self, bucket: str, object_name: str, dest_path: str) -> Path:
        self._client.fget_object(bucket, object_name, dest_path)
        return Path(dest_path)

    def delete_object(self, bucket: str, object_name: str) -> None:
        self._client.remove_object(bucket, object_name)
