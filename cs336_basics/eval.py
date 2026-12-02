import json
import sys
import torch
import argparse
import logging
from pathlib import Path
from jsonargparse import ArgumentParser
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import TransformerLM, load_checkpoint
import ipdb


logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--tokenizer_path", type=str)
    parser.add_argument("--model_path", type=str)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    tokenizer = Tokenizer.load(args.tokenizer_path)

    ipdb.set_trace()

    model_path = Path(args.model_path)
    with open(model_path.with_name("config.json")) as config_file:
        config = json.load(config_file)
    model_config = argparse.Namespace(**config["model"])

    model = TransformerLM(
        vocab_size=model_config.vocab_size,
        context_length=model_config.context_length,
        num_layers=model_config.num_layers,
        d_model=model_config.d,
        num_heads=model_config.num_heads,
        d_ff=model_config.d_ff,
        rope_theta=model_config.rope_theta,
        device=model_config.device,
    )
    load_checkpoint(model_path, model)
    with torch.no_grad():
        model.eval()

        model.decode(
            torch.tensor(tokenizer.encode("Once upon a time,"), device=model_config.device),
            eos_token=tokenizer.eos_token_id(),
            tokenizer=tokenizer,
            temperature=1.0,
            top_p=0.95,
            max_tokens=256,
        )
