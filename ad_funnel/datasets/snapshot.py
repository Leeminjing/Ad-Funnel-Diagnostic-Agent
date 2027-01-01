import json
from collections.abc import Iterable, Iterator
from datetime import UTC
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pydantic import AwareDatetime, model_validator

from ..artifacts.task import Payload
from . import ipinyou, recflow

_READERS = {"ipinyou": ipinyou, "recflow": recflow}
_RULES = "observations-v1"


class ObservationWindow(Payload):
    start: AwareDatetime
    end: AwareDatetime

    @model_validator(mode="after")
    def _ordered(self):
        if self.start >= self.end:
            raise ValueError("Observation windows must be nonempty")
        return self


class DatasetSnapshot:
    def __init__(self, path: Path, *, verify: bool = True):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        details = self.manifest
        if details["rules"] != _RULES or details["dataset"] not in _READERS:
            raise ValueError(f"Unsupported snapshot at {path}")
        identity = {
            key: details[key]
            for key in ("dataset", "source_version", "rules", "inputs")
        }
        if details.get("parent"):
            identity.update(
                parent=details["parent"], partitions=details["partitions"], coverage=details["coverage"],
            )
        if (
            details["version"] != _fingerprint(identity)
            or path.name != details["version"]
        ):
            raise ValueError(f"Snapshot address does not match manifest at {path}")
        if verify:
            for name, expected in details["partitions"].items():
                if Path(name).name != name or _digest(path / name) != expected:
                    raise ValueError(
                        f"Snapshot partition failed integrity check: {path / name}"
                    )
        self.reader = _READERS[details["dataset"]]

    @property
    def version(self) -> str:
        return self.manifest["version"]

    @classmethod
    def build(cls, dataset: str, source: Path, snapshots: Path) -> "DatasetSnapshot":
        reader = _READERS[dataset]
        files = reader.discover(source)
        if not files:
            raise ValueError(f"No supported {dataset} input files in {source}")
        checksums = {
            path.relative_to(source).as_posix(): _digest(path) for path in files
        }
        identity = {
            "dataset": dataset,
            "source_version": reader.SOURCE_VERSION,
            "rules": _RULES,
            "inputs": checksums,
        }
        version = _fingerprint(identity)
        snapshots.mkdir(parents=True, exist_ok=True)
        if (snapshots / version).exists():
            return cls(snapshots / version)
        with TemporaryDirectory(prefix=".snapshot-", dir=snapshots) as staging:
            directory = Path(staging)
            counts = {}
            info = reader.normalize(files, source, directory, counts)
            for name, digest in checksums.items():
                if _digest(source / name) != digest:
                    raise ValueError(
                        f"Input changed while building snapshot: {source / name}"
                    )
            return cls._publish(directory, snapshots, identity, info, counts)

    def _derive(
        self,
        snapshots: Path,
        frames: Iterable[pd.DataFrame],
        *,
        masked: tuple[str, ...] = (),
    ) -> "DatasetSnapshot":
        snapshots.mkdir(parents=True, exist_ok=True)
        identity = {
            key: self.manifest[key]
            for key in ("dataset", "source_version", "rules", "inputs")
        }
        identity["parent"] = self.version
        info = {**self.manifest["coverage"], "masked": list(masked)}
        with TemporaryDirectory(prefix=".snapshot-", dir=snapshots) as staging:
            directory = Path(staging)
            counts = {}
            for frame in frames:
                _write_partitions(directory, frame, self.reader.SCHEMA, counts)
            return self._publish(directory, snapshots, identity, info, counts)

    @classmethod
    def _publish(cls, directory, snapshots, identity, info, counts):
        partitions = {
            path.name: _digest(path) for path in sorted(directory.glob("*.parquet"))
        }
        if not partitions:
            raise ValueError("Snapshot has no observations")
        if "parent" in identity:
            identity["partitions"] = partitions
            identity["coverage"] = info
        version = _fingerprint(identity)
        target = snapshots / version
        dates = sorted(counts)
        coverage = {**info}
        day_files = sorted(directory.glob("*.parquet"))
        bounds = []
        for path in day_files:
            metadata = pq.ParquetFile(path).metadata
            index = metadata.schema.names.index("timestamp")
            bounds.extend(
                (statistics.min, statistics.max)
                for i in range(metadata.num_row_groups)
                if (statistics := metadata.row_group(i).column(index).statistics)
                is not None
            )
        manifest = {
            **identity,
            "version": version,
            "partitions": partitions,
            "coverage": coverage,
            "dates": dates,
            "records": sum(counts.values()),
            "records_by_date": counts,
            "first_observation": min(bound[0] for bound in bounds).isoformat(),
            "last_observation": max(bound[1] for bound in bounds).isoformat(),
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8"
        )
        try:
            directory.rename(target)
        except OSError:
            if not target.is_dir():
                raise
        return cls(target)

    def _frames(
        self,
        window: ObservationWindow,
        scope: str | None = None,
        *,
        max_rows: int | None = None,
        columns: list[str] | None = None,
    ) -> Iterator[pd.DataFrame]:
        first = window.start.astimezone(UTC).date().isoformat()
        last = window.end.astimezone(UTC).date().isoformat()
        files = [
            str(self.path / name)
            for name in self.manifest["partitions"]
            if first <= name[:10] <= last
        ]
        if not files:
            return
        condition = (ds.field("timestamp") >= window.start) & (
            ds.field("timestamp") < window.end
        )
        if scope is not None:
            condition &= ds.field(self.reader.SCOPE) == scope
        seen = 0
        pending = []
        buffered = 0
        for batch in ds.dataset(files, format="parquet").to_batches(
            filter=condition, columns=columns, batch_size=65536
        ):
            if batch.num_rows:
                seen += batch.num_rows
                if max_rows is not None and seen > max_rows:
                    raise ValueError("Case window exceeds the bounded replay size")
                pending.append(batch)
                buffered += batch.num_rows
                if buffered >= 65536:
                    yield pa.Table.from_batches(pending).to_pandas()
                    pending.clear()
                    buffered = 0
        if pending:
            yield pa.Table.from_batches(pending).to_pandas()

    def query(
        self,
        current: ObservationWindow,
        baseline: ObservationWindow,
        *,
        scope: str | None,
        metrics: tuple[str, ...],
        dimension: str | None = None,
        trace_limit: int = 0,
    ) -> dict:
        coverage = self.manifest["coverage"]
        observations = self.reader.observe(
            self._frames(current, scope),
            self._frames(baseline, scope),
            current,
            baseline,
            metrics,
            dimension,
            coverage,
            trace_limit,
        )
        windows = {
            "current": current.model_dump(mode="json"),
            "baseline": baseline.model_dump(mode="json"),
        }
        # Case snapshots expose a content address only. The derivation and input checksums are private.
        return {
            **observations,
            "source": self.manifest["dataset"],
            "source_version": self.manifest["source_version"],
            "snapshot": self.version,
            "windows": windows,
            "trace_coverage": {
                "window": "current",
                "kind": "sample",
                "returned": len(observations["traces"]),
                "limit": trace_limit,
            },
            "dimension": dimension,
            "scope": scope,
        }


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _write_partitions(directory, frame, schema, counts):
    if frame.empty:
        return
    dates = frame["timestamp"].dt.strftime("%Y-%m-%d")
    part = sum(counts.values())
    for day, rows in frame.groupby(dates, sort=True):
        # Keep short replay windows prunable through Parquet row-group statistics.
        rows = rows.sort_values("timestamp", kind="stable")
        table = pa.Table.from_pandas(rows, schema=schema, preserve_index=False)
        pq.write_table(
            table, directory / f"{day}-{part:06}.parquet", compression="zstd",
            row_group_size=16384,
        )
        counts[day] = counts.get(day, 0) + table.num_rows
