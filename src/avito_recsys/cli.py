"""Run from the repository root. Reference models and answers are read-only."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .config import Config, load_config
from .evaluation import ranked
from .events import MSG, A, I, T, U, before, event
from .output import RID, answers, fill_short, validate
from .pipeline import Snapshot

log = logging.getLogger(__name__)


def verify_files() -> None:
    for name, expected in json.loads(Path("checksums.json").read_text()).items():
        with Path(name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {name}")


def requests(root: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    catalog = pl.read_parquet(root / "catalog.parquet")
    small, full = [
        pl.read_parquet(root / f"requests{suffix}.parquet").rename({"anchor_view_offset_us": T})
        for suffix in ("", "_extra")
    ]
    if not small.join(full, on=small.columns, how="anti").is_empty():
        raise ValueError("Inconsistent request sets")
    queries = full.with_row_index("q").join(
        catalog.rename({I: A}), on=A, how="left", validate="m:1", maintain_order="left"
    )
    if queries["microcat_id"].null_count() or queries[T].max() >= 0:
        raise ValueError("Unknown anchor or invalid request time")
    test = small.select(RID).join(queries, on=RID, validate="1:1", maintain_order="left")
    return catalog, test, queries


def check(root: Path, folder: Path) -> None:
    catalog, test, full = requests(root)
    history = before(pl.scan_parquet(root / "history.parquet"), 0)
    blocked = history.filter(event == MSG).select(U, I).unique().collect()
    for name, queries in [("answer.csv", test), ("answer_extra.csv", full)]:
        log.info("%s %s", name, validate(folder / name, queries, catalog, blocked))
    a, b = [pl.read_csv(folder / name) for name in ("answer.csv", "answer_extra.csv")]
    if not a.join(b, on=a.columns, how="anti").is_empty():
        raise ValueError("Overlapping requests have different recommendations")


def predict(args: argparse.Namespace, config: Config) -> None:
    import torch

    from .ranking.ensemble import Ensemble
    from .ranking.item2vec import fit

    torch.set_num_threads(config.runtime.torch_threads)
    catalog, test, full = requests(args.data)
    queries = full if args.full else test
    history = pl.scan_parquet(args.data / "history.parquet")
    snapshot = Snapshot(history, 0, queries, config, catalog)
    model = Ensemble(args.models, config)
    vectors = fit(snapshot.past, 0, config)
    parts = []
    plans = [("answer.csv", test, test)]
    # Reuse the exact predictions for the smaller file in the extended export.
    if args.full:
        plans.append(("answer_extra.csv", full.join(test, on="q", how="anti").sort(U), full))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, subset, target in plans:
        for batch in subset.drop(RID).iter_slices(config.runtime.batch_size):
            frame = snapshot.materialize(batch)
            if frame.is_empty():
                top = frame.select("q", I).with_columns(rank=pl.lit(0, dtype=pl.UInt32))
            else:
                logits = model.predict(snapshot, batch, frame, vectors)
                top = ranked(frame, logits).filter(pl.col("rank") <= 10)
            parts.append(fill_short(batch, top, catalog, snapshot.blocked))
            log.info("Finished batch %d", len(parts))
        # Never replace a previous export until the new one passes all checks.
        with TemporaryDirectory(dir=args.output) as tmp:
            path = Path(tmp) / name
            answers(target, pl.concat(parts)).write_csv(path, line_terminator="\n")
            info = validate(path, target, catalog, snapshot.blocked)
            log.info("%s %s", name, info)
            path.replace(args.output / name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("predict", "verify", "train", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data", type=Path, default=Path("public_dataset"))
        if name != "verify":
            cmd.add_argument("--config", type=Path, default=Path("config.yaml"))
        if name in ("predict", "evaluate"):
            cmd.add_argument("--models", type=Path, default=Path("models"))
        if name == "predict":
            cmd.add_argument("--full", action="store_true")
            cmd.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if args.command == "verify":
        verify_files()
        check(args.data, Path("."))
        return
    try:
        config = load_config(args.config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.command == "predict":
        if args.output.resolve() == Path.cwd():
            parser.error("Choose an output directory separate from the reference answers")
        predict(args, config)
    else:
        from .training.run import run

        run(args, config)


if __name__ == "__main__":
    main()
