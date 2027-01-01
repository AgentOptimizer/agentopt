"""Write an immutable JSON snapshot through Hugging Face's path-style S3 gateway."""
from datetime import datetime, timezone
from hashlib import sha256
import hmac
import json
import re
import unicodedata
from urllib.parse import quote, urljoin, urlsplit

from workers import fetch


def signed_headers(env, method, host, path, digest):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date = stamp[:8]
    scope = f"{date}/us-east-1/s3/aws4_request"
    fields = "host;x-amz-content-sha256;x-amz-date"
    headers = f"host:{host}\nx-amz-content-sha256:{digest}\nx-amz-date:{stamp}\n"
    canonical = "\n".join([method, path, "", headers, fields, digest])
    sign = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, sha256(canonical.encode()).hexdigest()])
    key = ("AWS4" + env.HF_S3_SECRET_ACCESS_KEY).encode()
    for part in (date, "us-east-1", "s3", "aws4_request"):
        key = hmac.digest(key, part.encode(), "sha256")
    sig = hmac.new(key, sign.encode(), sha256).hexdigest()
    return {"Authorization": f"AWS4-HMAC-SHA256 Credential={env.HF_S3_ACCESS_KEY_ID}/{scope}, "
            f"SignedHeaders={fields}, Signature={sig}", "x-amz-date": stamp, "x-amz-content-sha256": digest}


def reserve_filename(sql, sid, name):
    slug = re.sub(r"[^\w]+", "-", unicodedata.normalize("NFC", name))
    slug = slug.encode("utf-8")[:160].decode("utf-8", "ignore").strip("-_") or "Experiment"
    compact_id = sid.replace("-", "")
    for length in range(8, len(compact_id) + 1, 4):
        filename = f"{slug}_{compact_id[:length]}.json"
        if sql.exec("INSERT OR IGNORE INTO archive_names(id,filename) VALUES(?,?)", sid, filename).rowsWritten:
            return sql.exec("SELECT filename,stored FROM archive_names WHERE id=?", sid).one()
    raise RuntimeError("Unable to reserve a unique archive filename")


async def private_bucket(env):
    owner, bucket = env.HF_BUCKET.split("/")
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", part) for part in (owner, bucket)):
        raise ValueError("Invalid HF bucket")
    info = await fetch(f"https://huggingface.co/api/buckets/{owner}/{bucket}", redirect="manual",
                       headers={"Authorization": "Bearer " + env.HF_TOKEN})
    if info.status != 200 or json.loads(await info.text()).get("private") is not True:
        raise RuntimeError("Private bucket verification failed")
    return f"{owner.lower()}.s3.hf.co", bucket


async def _existing(env, host, path):
    url = "https://" + host + path
    old = await fetch(url, redirect="manual", headers=signed_headers(env, "GET", host, path, sha256(b"").hexdigest()))
    # HF's S3 gateway normally redirects existing objects to a signed CDN URL.
    # Follow with a fresh unsigned GET so the S3 Authorization stays at the gateway.
    location = url
    for _ in range(3):
        if old.status not in (301, 302, 303, 307, 308):
            break
        location = urljoin(location, old.headers.get("location") or "")
        target = urlsplit(location)
        if target.scheme != "https" or not target.hostname or target.username or target.password:
            raise RuntimeError("Invalid archive download redirect")
        old = await fetch(location, redirect="manual")
        if old.status == 404:
            raise RuntimeError("Archived object is temporarily unavailable at the CDN")
    if old.status == 200:
        return await old.bytes()
    if old.status != 404:
        raise RuntimeError("Archive lookup failed")
    return None


async def read_part(env, location, filename, digest):
    host, bucket = location
    path = f"/{bucket}/submissions/{quote(filename, safe='')}"
    data = await _existing(env, host, path)
    if data is None or sha256(data).hexdigest() != digest:
        raise RuntimeError("Private archive receipt could not be verified")
    return json.loads(data.decode("utf-8"))


async def store(env, filename, body, digest):
    host, bucket = await private_bucket(env)
    path = f"/{bucket}/submissions/{quote(filename, safe='')}"
    previous = await _existing(env, host, path)
    if previous is not None:
        return sha256(previous).hexdigest() == digest
    url = "https://" + host + path
    result = await fetch(url, method="PUT", redirect="manual", headers=signed_headers(env, "PUT", host, path, digest),
                         body=body)
    if not 200 <= result.status < 300:
        raise RuntimeError("Archive write failed")
    return True
