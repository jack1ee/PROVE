"""Plot EgoMe timelines, relations and descriptors from a PROVE checkpoint."""

from pathlib import Path

from prove.cli import parser_for, print_result, setup_run


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video-key", action="append", default=[], help="Select a timeline example. May be repeated.")
    parser.add_argument("--max-videos", type=int, default=192, help="Validation pairs for video t-SNE.")
    parser.add_argument("--step-videos", type=int, default=4, help="Correct paired examples for step t-SNE.")
    parser.add_argument("--predictions-dir", type=Path, help="Reuse files from eval.py --export-relations.")
    args = parser.parse_args(argv)
    config, device = setup_run(parser, args)

    from prove.analysis.visualization import visualize

    print_result(visualize(config, args, device))


if __name__ == "__main__":
    main()
