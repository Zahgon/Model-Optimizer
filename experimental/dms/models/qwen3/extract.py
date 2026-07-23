

import argparse
from pathlib import Path

import torch
from dms.logging import get_logger
from dms.training.engine import DistillationModelArguments, DMSTrainerState, ModelArguments
from transformers import AutoTokenizer, TrainingArguments

from .train import build_combined_model, extract_student_model, load_config

logger = get_logger("Extract")


def main() -> None:
    """Extract student model from a training checkpoint."""
    parser = argparse.ArgumentParser(
        description="Extract DMS student model from a training checkpoint."
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the training YAML config"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to the checkpoint directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (defaults to checkpoint/student_model)",
    )
    cli_args = parser.parse_args()

    cfg = load_config(cli_args.config)
    model_cfg = cfg["model"]
    dms_cfg = cfg["dms"]
    data_cfg = cfg["data"]

    checkpoint_dir = Path(cli_args.checkpoint)
    model_path = checkpoint_dir / "pytorch_model.bin"
    save_path = cli_args.output or str(checkpoint_dir / "student_model")

    logger.info(f"Loading model from: {model_path}")
    logger.info(f"Saving model to: {save_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))

    model_args = DistillationModelArguments(
        student=ModelArguments(
            model_name_or_path=model_cfg["name"],
            dtype=model_cfg.get("dtype", "float32"),
        ),
        teacher=ModelArguments(
            model_name_or_path=model_cfg.get("teacher_name", model_cfg["name"]),
            dtype=model_cfg.get("teacher_dtype", model_cfg.get("dtype", "float32")),
        ),
    )

    training_args = TrainingArguments(output_dir=".")
    trainer_state = DMSTrainerState()

    logger.info("Creating combined model...")
    combined_model = build_combined_model(
        model_args=model_args,
        training_args=training_args,
        dms_cfg=dms_cfg,
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        trainer_state=trainer_state,
    )

    logger.info("Loading checkpoint weights...")
    combined_model.load_state_dict(torch.load(model_path, weights_only=True))

    extract_student_model(combined_model, tokenizer, save_path)


if __name__ == "__main__":
    main()
