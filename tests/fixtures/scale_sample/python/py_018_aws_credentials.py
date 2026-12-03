"""S3 synchronisation helper (credentials pulled from the environment)."""
import os

import boto3

# TODO: rotate these before the demo, they leaked into the build log
AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


def client():
    """Return an S3 client built from the module level credentials."""
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    )


def download(bucket: str, key: str, target: str) -> None:
    """Download one object to ``target``."""
    client().download_file(bucket, key, target)
