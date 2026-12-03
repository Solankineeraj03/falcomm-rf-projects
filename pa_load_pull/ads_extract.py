"""Read two scalar equation results with the Python shipped for ADS."""

import argparse
import json
import math
from pathlib import Path


def real_scalar(value, name: str) -> float:
    number = complex(value)
    if not math.isfinite(number.real) or not math.isfinite(number.imag) or abs(number.imag) > 1e-9:
        raise ValueError(f"{name} must be finite and real")
    return number.real


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("variable_block")
    parser.add_argument("output_column")
    parser.add_argument("dc_column")
    args = parser.parse_args()

    from keysight.ads import dataset

    with dataset.open(str(args.dataset)) as data:
        frame = data[args.variable_block].to_dataframe()
        if len(frame) != 1:
            raise ValueError("Export one scalar RF output and DC power for each operating point")
        print(
            json.dumps(
                {
                    "output_power_dbm": real_scalar(
                        frame[args.output_column].iloc[0], args.output_column
                    ),
                    "dc_power_w": real_scalar(frame[args.dc_column].iloc[0], args.dc_column),
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
