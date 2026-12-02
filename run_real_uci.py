"""Run the UCI supplement through the isolated M5 experiment runner."""

from pathlib import Path

from run_all import main


if __name__ == "__main__":
    main(default_raw_path=Path(__file__).resolve().parent / "data" / "raw" / "hour.csv")
