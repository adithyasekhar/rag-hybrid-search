"""Small AWS helpers used at startup: fetch the index from S3, read secrets from Secrets Manager."""
from __future__ import annotations

import json
import logging
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

log = logging.getLogger("rag.aws")


def download_prefix(uri: str, dest: Path, s3=None) -> int:
    """Copy every object under s3://bucket/prefix/ into dest, keeping relative paths. Returns the file count.
    Keys that would land outside dest (absolute paths, '..') are refused."""
    u = urlparse(uri)
    if u.scheme != "s3" or not u.netloc:
        raise ValueError(f"not an s3:// URI: {uri!r}")
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    prefix = u.path.lstrip("/")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    dest = dest.resolve()
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=u.netloc, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = PurePosixPath(obj["Key"][len(prefix):])
            if not rel.parts or obj["Key"].endswith("/"):
                continue
            target = (dest / Path(*rel.parts)).resolve()
            if rel.is_absolute() or ".." in rel.parts or dest not in target.parents:
                raise ValueError(f"refusing S3 key outside the index directory: {obj['Key']!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(u.netloc, obj["Key"], str(target))
            n += 1
    log.info("downloaded %d index files from %s", n, uri)
    return n


def read_secret(arn: str, sm=None) -> str:
    if sm is None:
        import boto3

        sm = boto3.client("secretsmanager")
    return sm.get_secret_value(SecretId=arn)["SecretString"]


def parse_keys(value: str) -> list[str]:
    """API keys from a secret or env var: a JSON list of strings, or a comma-separated string."""
    value = value.strip()
    if value.startswith("["):
        return [str(k).strip() for k in json.loads(value) if str(k).strip()]
    return [k.strip() for k in value.split(",") if k.strip()]
