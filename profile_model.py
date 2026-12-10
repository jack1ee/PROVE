"""Measure cold and reference-cached PROVE inference cost."""

from pathlib import Path

from prove.cli import parser_for, print_result, setup_run


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    config, device = setup_run(parser, args)

    from prove.analysis.profiling import profile

    print_result(profile(config, device, args.output_dir))


if __name__ == "__main__":
    main()
