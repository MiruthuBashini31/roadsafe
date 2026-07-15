import os
import requests

def download_file(url, dest_path, expected_size=None):
    dest_path = os.fspath(dest_path)
    if os.path.exists(dest_path):
        return

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    if expected_size is not None:
        actual_size = os.path.getsize(dest_path)
        if actual_size != expected_size:
            raise IOError(
                f"Downloaded file size {actual_size} does not match expected {expected_size}"
            )
