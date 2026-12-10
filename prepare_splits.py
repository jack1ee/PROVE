"""Prepare the official and held-out EgoMe splits."""

from pathlib import Path

from prove.cli import parser_for, print_result
from prove.config import config_from_args
from prove.data import convert_annotations, prepare_splits


def main(argv=None):
    parser = parser_for(__doc__, use_device=False)
    parser.add_argument("--raw-annotations", type=Path, help="Convert the original EgoMe JSON files first.")
    args = parser.parse_args(argv)
    config = config_from_args(args)
    if args.raw_annotations is not None:
        convert_annotations(args.raw_annotations, config.data_path("annotation_dir"))
    print_result(prepare_splits(config))


if __name__ == "__main__":
    main()
