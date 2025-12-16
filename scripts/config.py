"""Project configuration and paths."""

from pathlib import Path

START_YEAR: int = 2015
END_YEAR: int = 2024
PROJECTION_YEARS: int = 3


class Paths:
    """Class to store the paths to the data and output folders."""

    project = Path(__file__).resolve().parent.parent
    raw_data = project / "raw_data"
    output = project / "output"
    scripts = project / "scripts"


# Ensure directories exist
Paths.raw_data.mkdir(exist_ok=True)
Paths.output.mkdir(exist_ok=True)
