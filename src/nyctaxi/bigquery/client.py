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

from datetime import date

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


class PartitionExpirationError(RuntimeError):
    """The dataset would expire the (historical) partitions as soon as they are loaded."""


def blocking_partition_expiration_days(ctx: BQContext, oldest_date: str, today: date | None = None) -> int | None:
    """Days of the dataset's default partition expiration if it would drop ``oldest_date``, else None.

    BigQuery expires a column-partitioned table's partitions by their partition
    date, so a partition older than the expiration is expired immediately. The
    BigQuery sandbox (no billing account) forces a 60-day default, which removes
    every 2016 trip right after loading.
    """
    if ctx.emulator:
        return None
    ds = ctx.client.get_dataset(f"{ctx.project}.{ctx.dataset}")
    ms = ds.default_partition_expiration_ms
    if not ms:
        return None
    age_days = ((today or date.today()) - date.fromisoformat(oldest_date)).days
    exp_days = int(ms) // 86_400_000
    return exp_days if age_days >= exp_days else None


def check_partition_expiration(ctx: BQContext, oldest_date: str, today: date | None = None) -> None:
    """Raise PartitionExpirationError if a date-partitioned load would lose its rows."""
    exp_days = blocking_partition_expiration_days(ctx, oldest_date, today)
    if exp_days is None:
        return
    raise PartitionExpirationError(
        f"dataset {ctx.project}.{ctx.dataset} expires partitions after {exp_days} days, but the oldest "
        f"partition ({oldest_date}) is older, so BigQuery would drop the loaded rows at once. "
        "This is the BigQuery sandbox default. Either use the unpartitioned layout "
        "(BQ_TABLE_LAYOUT=clustered or auto), or link a billing account and run:\n"
        f"  bq update --default_partition_expiration 0 --default_table_expiration 0 {ctx.project}:{ctx.dataset}\n"
        "and load again."
    )
