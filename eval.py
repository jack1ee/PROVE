"""Evaluate a checkpoint or a prediction file on EgoMe."""

from pathlib import Path

from prove import build_prove
from prove.cli import parser_for, print_result, setup_run
from prove.config import MATCHERS, SPLITS, VARIANTS
from prove.data import EgoMe, annotation_paths, load_json, make_loader, save_json
from prove.evaluation import evaluate, score_predictions
from prove.training import load_checkpoint, load_weights


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="prove")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--matcher", choices=MATCHERS)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--checkpoint", type=Path)
    inputs.add_argument("--predictions", type=Path, help="Previously exported EgoMe prediction JSON.")
    parser.add_argument(
        "--already-reranked", action="store_true", help="Score a prediction file after proposal selection.",
    )
    parser.add_argument("--pseudo-pairs", action="store_true", help="Compute pseudo-correspondence metrics.")
    parser.add_argument("--export-relations", action="store_true", help="Export retained reference assignments.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.predictions and (args.matcher or args.pseudo_pairs or args.export_relations):
        parser.error("Matcher overrides and relation analysis require --checkpoint.")
    config, device = setup_run(parser, args)

    if args.predictions:
        records = load_json(args.predictions)["results"]
        truth = load_json(annotation_paths(config, args.split)[0])
        result = score_predictions(records, truth, rerank=not args.already_reranked)
        save_json(args.output_dir / "metrics.json", result)
    else:
        protocol = "held-out" if args.split in ("seen1906", "unseen719") else "official"
        model = build_prove(config, args.variant, protocol)
        load_weights(model, load_checkpoint(args.checkpoint))
        model.to(device)
        dataset = EgoMe(config, args.split, use_text=args.pseudo_pairs, use_pseudo=args.pseudo_pairs)
        result = evaluate(
            model, make_loader(dataset, config.eval_batch_size, device=device), device,
            matcher=args.matcher, output_dir=args.output_dir,
            pseudo=args.pseudo_pairs, export_relations=args.export_relations,
        )
    print_result(result)


if __name__ == "__main__":
    main()
