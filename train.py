"""Train PROVE or a paper ablation."""

from pathlib import Path

from prove.cli import parser_for, print_result, setup_run
from prove.config import PROTOCOLS, VARIANTS
from prove.training import train


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="prove")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="official")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    config, device = setup_run(parser, args)
    history = train(config, args.variant, args.protocol, device, args.output_dir, args.resume)
    print_result(history[-1] if history else {})


if __name__ == "__main__":
    main()
