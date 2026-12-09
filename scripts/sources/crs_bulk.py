"""Load the OECD CRS bulk file from the oda-dashboard `oecd-bulk-data` release.

OECD serves CRS.parquet behind a Cloudflare browser challenge, so oda-reader cannot
download it (ONEcampaign/oda_reader#50). The oda-dashboard repo keeps a browser-downloaded
copy as an asset of its public `oecd-bulk-data` GitHub release. This module downloads that
asset, checks its sha256 digest, and registers it in the oda-reader cache under the
asset's upload time, so a re-upload to the release is picked up on the next run.
"""

import hashlib
import tempfile
from pathlib import Path
from typing import NamedTuple

import oda_reader
import requests
from oda_reader import BulkFileNotCachedError, ScannedTable

from scripts.logger import logger

RELEASE_API_URL: str = "https://api.github.com/repos/ONEcampaign/oda-dashboard/releases/tags/oecd-bulk-data"
CRS_ASSET_NAME: str = "CRS.parquet"
OECD_CRS_URL: str = "https://webfs-dcd.oecd.org/files/dotStat/DSD_CRS/CRS.parquet"
RELEASE_TOKEN_PREFIX: str = "oecd-bulk-data-"  # Same tokens oda-dashboard registers
API_TIMEOUT_S: float = 30.0
DOWNLOAD_TIMEOUT_S: float = 600.0  # Per read; the file is about 1.2 GB
CHUNK_BYTES: int = 8 * 1024 * 1024


class ReleaseAsset(NamedTuple):
    """The CRS asset on the release: where to get it and how to check it."""

    download_url: str
    version: str
    sha256: str


def _release_asset() -> ReleaseAsset:
    """Look up the CRS asset on the release.

    Raises:
        requests.HTTPError: The GitHub API refused the request.
        ValueError: The release has no CRS asset, or the asset has no sha256 digest.
    """
    response = requests.get(RELEASE_API_URL, timeout=API_TIMEOUT_S)
    response.raise_for_status()
    assets = {a["name"]: a for a in response.json().get("assets", [])}
    if CRS_ASSET_NAME not in assets:
        raise ValueError(f"{RELEASE_API_URL} has no {CRS_ASSET_NAME}: {sorted(assets)}")

    asset = assets[CRS_ASSET_NAME]
    digest = asset.get("digest") or ""
    if not digest.startswith("sha256:"):
        raise ValueError(f"{CRS_ASSET_NAME} on the release has no sha256 digest")
    return ReleaseAsset(
        download_url=asset["browser_download_url"],
        version=f"{RELEASE_TOKEN_PREFIX}{asset['updated_at']}",
        sha256=digest.removeprefix("sha256:"),
    )


def _download(asset: ReleaseAsset, target: Path) -> None:
    """Stream the asset to `target` and check its sha256 digest.

    Raises:
        ValueError: The downloaded bytes do not match the release digest.
    """
    logger.info(f"Downloading {CRS_ASSET_NAME} ({asset.version}) from the release")
    sha = hashlib.sha256()
    with requests.get(asset.download_url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r:
        r.raise_for_status()
        with target.open("wb") as f:
            for chunk in r.iter_content(chunk_size=CHUNK_BYTES):
                f.write(chunk)
                sha.update(chunk)
    if sha.hexdigest() != asset.sha256:
        raise ValueError(
            f"{CRS_ASSET_NAME} digest {sha.hexdigest()} does not match release {asset.sha256}"
        )


def _cached() -> ScannedTable | None:
    """Return the cached CRS table, or None if the cache holds none."""
    try:
        return oda_reader.scan("crs", offline=True)
    except BulkFileNotCachedError:
        return None


def scan_crs() -> ScannedTable:
    """Return the CRS bulk table, registering the release copy if it is new.

    If GitHub cannot be reached but a CRS copy is cached, the cached copy is used
    and a warning names its release.

    Raises:
        requests.RequestException: GitHub is unreachable and nothing is cached.
        ValueError: The release lacks the asset, or the download is corrupt.
    """
    cached = _cached()
    try:
        asset = _release_asset()
    except requests.RequestException as exc:
        if cached is None:
            raise
        logger.warning(
            f"GitHub release unreachable ({exc}); using cached CRS {cached.release}"
        )
        return cached

    if cached is not None and cached.release == asset.version:
        return cached

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / CRS_ASSET_NAME
        _download(asset, path)
        oda_reader.register_bulk_file(
            path, dataset="crs", url=OECD_CRS_URL, version=asset.version
        )

    table = oda_reader.scan("crs", offline=True)
    if table.release != asset.version:
        raise ValueError(
            f"Registered CRS {asset.version} but the cache serves {table.release}"
        )
    return table
