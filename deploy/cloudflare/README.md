# Cloudflare submission receiver

The Python Worker forwards the request body to a SQLite-backed Durable Object at
`POST /v1/submissions`. The object validates each document with the package validator, reserves its ID in SQLite,
checks that the destination Hugging Face bucket is private and archives the JSON
under `submissions/<experiment-name>_<short-id>.json`. The package uses the dataset
label when no experiment name is supplied. Use `benchmark_name` with the SDK or
`--experiment-name` with the benchmark runner to supply a name. Each JSON
document records its UTC creation timestamp in `created_at`. The receiver keeps letters and digits
from the label and reserves a unique filename before writing. The ID suffix
starts at eight hex characters and grows on collision. Retries and Explorer URLs
still use the full submission ID. Retries of pre-upgrade submissions reuse the
original UUID-only filename, including uploads interrupted before acknowledgement.
A single receiver owns a dedicated bucket.
Keep the Durable Object's index and bucket paired across deployments.

The `auto-upload` pilot uses `agentopt-submissions-test.agentopt-lab.workers.dev`
and its dedicated private test bucket. Its numeric feed powers the
[test Explorer](https://agentopt-explorer-pilot.agentopt-lab.workers.dev/).
The production receiver at `agentopt-submissions.agentopt-lab.workers.dev` has
its own index and private bucket, `agentopt-router/agentopt-submissions`.
The package submits to `/v1/submissions` and the website reads `/v1/explorer/runs`.

### Build the two websites separately

GitHub Pages sets `AGENTOPT_SITE=production` in the docs workflow. To build
the test website from the repo root, unset `AGENTOPT_EXPLORER_FEED_URL`,
set `AGENTOPT_SITE=pilot` for this build only, then run
`python -m mkdocs build --strict --site-dir site-pilot`. Deploy only this
output to the static `agentopt-explorer-pilot` Worker. Each build pins its own
guide, result checker and feed and fails on cross-environment addresses.

For approved synthetic test runs, use a fresh test home with an empty queue.
Set `AGENTOPT_SUBMISSION_URL` for the test process to the URL in the test
site's `start.md` and pass the same URL to the runner. The website build
does not change the installed package's default destination.

### Upload receipts

The receiver responds with a receipt after the archive and index writes succeed.
Retries can finish interrupted writes, including a bucket write whose response was
lost. A conflicting submission ID returns HTTP 409. The Worker prepares Explorer
summaries during upload and publishes eligible, consented snapshots through
`GET /v1/explorer/runs`. That endpoint reads only the public summary index.
Cell fingerprints allow the index to keep independent or incomparable runs and
hide superseded checkpoints.

For split uploads, send each private trace part before its manifest. The
receiver checks the existing receipt index and the ordered UUIDs derived
from the parent submission ID. A missing, reordered or unrelated part
returns HTTP 422 without reserving a new manifest ID. Resending all parts
and then the manifest is safe after interruption. Existing receipts keep
their previous IDs. This check requires no database migration.

## Token breakdowns and rollout

Stage this Worker with the matching package validator and projection from
`prepare.py` before rolling out clients that send schema 1.3. Both new
and duplicate storage receipts echo the submitted 1.2 or 1.3 version.
The private archive keeps the per-question counters for a numerical
submission. The Explorer feed omits these counters. A mismatch between
row summaries and their 1.3 observations returns HTTP 422 before an ID
is reserved. The corrected payload can still use the same ID.

## Local test

Use a local Wrangler 4 executable and an environment with AgentOpt's test
dependencies installed. From the repository root, point `AGENTOPT_TEST_WRANGLER`
to the executable (on Windows use the full path to `wrangler.cmd`) and run:

```sh
python -m pytest tests/test_cloudflare_receiver.py tests/test_submission_outbox.py
```

The Worker test stages the Python sources and starts a temporary local Durable
Object. Requests to the Hub and its S3 gateway go to a loopback fixture using
dummy credentials. The test exercises a failed archive receipt, private-bucket
verification, a resumed HotpotQA run and the numeric Explorer response.
For manual local startup, run `python prepare.py` in this directory and then
`wrangler dev --local`. The object initializes its SQLite index on first use.

## Deployment settings

The Wrangler configuration declares the SQLite object and its initial migration.
A live installation requires the following server-side settings:

| Setting | Purpose |
| --- | --- |
| `HF_BUCKET` | Dedicated private Bucket name in `owner/bucket` form. |
| `HF_TOKEN` (secret) | Scoped access to check the bucket's private status through the Hub API. |
| `HF_S3_ACCESS_KEY_ID`, `HF_S3_SECRET_ACCESS_KEY` (secrets) | HF-issued S3 credentials with read and write access to that bucket. |

Configure the verified HTTPS upload endpoint in AgentOpt and the numeric endpoint
as the website's `AGENTOPT_EXPLORER_FEED_URL`. The ordinary Worker only forwards
the HTTP stream. Validation, archiving and projection use the Durable Object's
separate CPU budget. The private bucket holds the original JSON. For a new
multipart manifest the receiver reads each private part, verifies its existing
receipt digest, and checks the run, question, answer and candidate identity.
Older UUID filenames are supported without a database migration or re-upload.
Temporary archive failures return HTTP 503 so the client can retry. Replaying
a completed manifest reuses the stored receipt without downloading the parts.
Allow for these additional reads when sizing the pilot. The Free plan's
Durable Object storage and daily request, duration, and SQLite usage limits also apply.
Local tests exercise functionality; a hosted pilot must verify account quotas and usage.

[Hugging Face S3 gateway](https://huggingface.co/docs/hub/storage-buckets-s3) ·
[Workers limits](https://developers.cloudflare.com/workers/platform/limits/) ·
[Durable Object limits](https://developers.cloudflare.com/durable-objects/platform/limits/)
