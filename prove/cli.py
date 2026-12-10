"""Shared arguments and setup for the root scripts."""

import argparse
import json
import logging

import torch

from .config import add_config_arguments, config_from_args
from .training import seed_process


def parser_for(description, *, use_device=True):
    parser = argparse.ArgumentParser(description=description)
    add_config_arguments(parser)
    if use_device:
        parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        parser.add_argument("--threads", type=int, default=4, help="Number of PyTorch CPU threads.")
    return parser


def setup_run(parser, args):
    if args.threads < 1:
        parser.error("--threads must be positive.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access a CUDA device.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = config_from_args(args)
    torch.set_num_threads(args.threads)
    seed_process(config.seed)
    return config, device


def print_result(result):
    print(json.dumps(result, indent=2, allow_nan=False))
