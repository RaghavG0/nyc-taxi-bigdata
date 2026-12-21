"""BigQuery connection handling.

Credentials are never read from this repository. The client uses Google
Application Default Credentials, i.e. one of:

* ``gcloud auth application-default login`` (local development), or
* ``GOOGLE_APPLICATION_CREDENTIALS=/path/outside/repo/key.json`` (service account), or
* the attached service account when running on GCP.

For local testing without a Google Cloud project, set ``BQ_EMULATOR_HOST``
(e.g. ``http://127.0.0.1:9050``) to talk to the open-source
``bigquery-emulator``. Results from the emulator validate SQL and loading
logic only; it does not report real bytes processed and does not prune
partitions.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from nyctaxi.config import BigQuerySettings

log = logging.getLogger(__name__)


class BigQueryUnavailable(RuntimeError):
    """Raised when the BigQuery stage cannot run (missing library, project or credentials)."""


@dataclass
class BQContext:
    client: object
    project: str
    dataset: str
    location: str
    emulator: bool

    def table_id(self, table: str) -> str:
        return f"{self.project}.{self.dataset}.{table}"


def get_context(settings: BigQuerySettings) -> BQContext:
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise BigQueryUnavailable(
            "google-cloud-bigquery is not installed: pip install -r requirements.txt"
        ) from exc

    emulator_host = os.environ.get("BQ_EMULATOR_HOST")
    if emulator_host:
        from google.api_core.client_options import ClientOptions
        from google.auth.credentials import AnonymousCredentials

        project = settings.project or "local-test"
        client = bigquery.Client(
            project=project,
            client_options=ClientOptions(api_endpoint=emulator_host),
            credentials=AnonymousCredentials(),
        )
        log.warning("Using BigQuery EMULATOR at %s (not real BigQuery)", emulator_host)
        return BQContext(client, project, settings.dataset, settings.location, True)

    if not settings.project:
        raise BigQueryUnavailable("GCP_PROJECT_ID is not set (see .env.example)")
    try:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError

        try:
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        except DefaultCredentialsError as exc:
            raise BigQueryUnavailable(
                "No Google Cloud credentials found. Run `gcloud auth application-default login` "
                "or set GOOGLE_APPLICATION_CREDENTIALS to a key file stored outside the repository."
            ) from exc
        client = bigquery.Client(project=settings.project, credentials=credentials, location=settings.location)
    except BigQueryUnavailable:
        raise
    except Exception as exc:  # pragma: no cover - network/auth specific
        raise BigQueryUnavailable(f"could not create BigQuery client: {exc}") from exc
    return BQContext(client, settings.project, settings.dataset, settings.location, False)


def ensure_dataset(ctx: BQContext) -> None:
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound

    ds_id = f"{ctx.project}.{ctx.dataset}"
    try:
        ctx.client.get_dataset(ds_id)
    except NotFound:
        ds = bigquery.Dataset(ds_id)
        ds.location = ctx.location
        ctx.client.create_dataset(ds)
        log.info("created dataset %s (%s)", ds_id, ctx.location)
