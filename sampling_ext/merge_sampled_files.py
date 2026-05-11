import polars as pl
import polars.selectors as cs
from pathlib import Path
from argparse import ArgumentParser
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn
)

def main(input_dir: Path | str, output_dir: Path | str, file_name: str):


    output_dir = Path(output_dir) if isinstance(output_dir, str) else output_dir
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )

    input_files = list(
        Path(input_dir).glob("*.parquet") if isinstance(input_dir, str) else input_dir.glob("*.parquet")
    )
    # print(list(input_files))

    with progress:
        task = progress.add_task("Reading files", total=len(input_files))
        dataframes = []
        for file in input_files:
            # print(file)
            df = pl.scan_parquet(file).with_columns(
                 cs.float().cast(pl.Float16()), cell_line = pl.lit(file.stem)
            )
            dataframes.append(df)
            progress.advance(task)

    final_df = pl.concat(dataframes, how='diagonal_relaxed')
    progress.log("Writing Parquet File")
    final_df.sink_parquet(output_dir / file_name)


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--file_name", type=str, default="final_samples.parquet")

    args = parser.parse_args()
    # print(args)
    main(**vars(args))
        
