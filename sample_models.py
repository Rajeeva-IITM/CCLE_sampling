import logging
import os
from argparse import ArgumentParser
from pathlib import Path

import cobra as cb
import polars as pl
from cobra.sampling import OptGPSampler
from sampling_ext import FastOptGPSampler
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn
)

cobra_config = cb.Configuration()

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
)

logger = logging.getLogger(__name__)


def verify_path(path: Path):
    if not path.exists():
        console.print("Creating directory: [green]{}[/green]".format(path))
        os.makedirs(path)
    return path


def main(
    model_dir: str,
    output_dir: str,
    growth_path: str,
    sample_size: int,
    seed: int,
    thinning: int,
    njobs: int,
    nproj: int,
    growth_percent: float,
    growth_reaction: str,
):
    model_path = Path(model_dir)
    output_path = verify_path(Path(output_dir))

    # get growths for each model built
    growths = pl.read_csv(
        growth_path
    )  # Growths is a csv file that is one of the output of characterize_contextual_model.m
    growths = {condition.name.split("_")[1]: condition[0] for condition in growths.iter_columns()}

    mat_files = list(model_path.glob("*.mat"))

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        task = progress.add_task("Sampling models", total=len(mat_files))

        for file in mat_files:
            progress.update(task, description=f"[cyan]{file.stem}[/cyan]")

            if (output_path / (file.stem + ".parquet")).exists():
                console.log(f"File already sampled: [magenta]{file}[/magenta]")
                progress.advance(task)
                continue

            console.log(f"Sampling file: [magenta]{file}[/magenta]")
            model = cb.io.load_matlab_model(file)

            # get growth
            try:
                growth = growths[file.stem]
            except Exception as e:
                logger.error(
                    f"Mismatch between growths and model files. {file}: {e}. Ensure the files are from the same data"
                )

            # fix lower bound of growth reaction in the model
            try:
                logger.info("Fixing growth reaction lower bound")
                model.reactions.get_by_id(growth_reaction).lower_bound = (  # type: ignore
                    growth_percent * growth  # type: ignore
                )  # Hardcoded for now
            except Exception as e:
                logger.error(
                    f"{e}\n No biomass reaction in model: {file}. Please build the model again with growth as core reaction"
                )
                logger.info(
                    f"Might be useful, the objective function is: {model.objective.variables} "
                )

            try:
                logger.info(f"Beginning sampling file: {file}")
                sampler = FastOptGPSampler(
                    model, seed=seed, thinning=thinning, processes=njobs, nproj=nproj, progress=progress
                )
                samples = sampler.sample(
                    n=sample_size,
                )
            except Exception as e:
                logger.error(f"Sampling failed for file {file}: {e}")
                progress.advance(task)
                continue

            pl.from_pandas(samples).with_columns(pl.all().cast(pl.Float32)).write_parquet(
                output_path / (file.stem + ".parquet")
            )

            progress.advance(task)

    return None


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--growth_path", type=str, required=True)
    parser.add_argument("--sample_size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinning", type=int, default=100)
    parser.add_argument("--njobs", type=int, default=1)
    parser.add_argument("--nproj", type=int, default=None)
    parser.add_argument("--growth_percent", type=float, default=0.9)
    parser.add_argument("--growth_reaction", type=str, default="MAR13082")
    args = parser.parse_args()
    main(**vars(args))
