import sys
import math
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import click
import networkit as nk
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.feather as pf
import pyarrow.parquet as pq


def _read_column(path: str, column: str) -> pa.Array:
    if path.endswith(".feather"):
        return pf.read_table(path, memory_map=True)[column].chunk(0)
    elif path.endswith(".parquet"):
        return pq.read_table(path)[column].combine_chunks()

    print(f"Files must be .parquet or .feather, got {path}", file=sys.stderr)
    sys.exit(1)


## from Ladybug-Memory/icebug, v13.6
def run_parallel(steiner, queries, num_workers, threads_per_worker, max_batch_size=None):
    n = len(queries)
    if n == 0:
        return [], np.empty(0, dtype=np.uint64)
    num_workers = max(1, min(num_workers, n))

    batch_size = math.ceil(n / num_workers)
    if max_batch_size is not None:
        batch_size = min(batch_size, max_batch_size)
    batches = [queries[i : i + batch_size] for i in range(0, n, batch_size)]

    # the OpenMP thread count is per calling thread, so each worker sets its own
    with ThreadPoolExecutor(
        num_workers, initializer=nk.setNumberOfThreads, initargs=(threads_per_worker,)
    ) as pool:
        results = list(pool.map(steiner.communities, batches))
    members = [comm for batch_members, _ in results for comm in batch_members]
    coreness = np.concatenate([batch_coreness for _, batch_coreness in results])
    return members, coreness


@click.command()
@click.argument("indptr_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("indices_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("coredecomp_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("queries_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("output", type=click.Path(dir_okay=False))
@click.option("-t", "--num_threads", type=int, default=1)
@click.option("-b", "--max_batch_size", type=int, default=1)
def main(indptr_path, indices_path, coredecomp_path, queries_path, output, num_threads, max_batch_size):
    indptr = _read_column(indptr_path, "indptr")
    indices = _read_column(indices_path, "indices")
    cores = pl.read_csv(
        coredecomp_path,
        has_header=False,
        new_columns=["node_id", "core"],
        schema_overrides={"core": pl.UInt64},
    ).sort("node_id")
    scores = cores.get_column("core").to_numpy()

    n, m = len(indptr) - 1, len(indices) // 2
    graph = nk.Graph.fromCSR(n, directed=False, out_indices=indices, out_indptr=indptr)
    steiner = nk.scd.SteinerKCore(graph, scores)

    with open(queries_path) as f:
        queries = [set(map(int, line.split(","))) for line in f.readlines()]

    start = time.perf_counter()
    _ = run_parallel(steiner, queries, num_threads, 1, max_batch_size)
    end = time.perf_counter()

    df = pl.DataFrame({"index": ["all"], "wall_s": [end - start]})
    df.write_csv(output)


if __name__ == "__main__":
    main()
