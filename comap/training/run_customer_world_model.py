from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

from common import ProjectLayout, write_json
from world_model.customer_service_dataset import CustomerServiceWorldModelDataset
from world_model.structured_losses import compute_structured_loss
from world_model.ema import EMATeacher


def train_world_model(
    *,
    model,
    tokenizer,
    train_dataset: CustomerServiceWorldModelDataset,
    output_dir: str,
    ema_momentum: float = 0.99,
    distill_weight: float = 0.1,
    distill_temperature: float = 2.0,
    business_weight: float = 1.0,
    belief_weight: float = 0.5,
    next_act_weight: float = 0.5,
    learning_rate: float = 2e-5,
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    ema = EMATeacher(model, momentum=ema_momentum, device=device)

    def collate_fn(batch):
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [item["input_ids"] for item in batch], batch_first=True, padding_value=tokenizer.pad_token_id or 0
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [item["attention_mask"] for item in batch], batch_first=True, padding_value=0
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [item["labels"] for item in batch], batch_first=True, padding_value=-100
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    optimizer = AdamW(model.parameters(), lr=learning_rate)

    metrics_log = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            student_logits = outputs.logits

            teacher_logits = None
            if distill_weight > 0:
                with torch.no_grad():
                    teacher_outputs = ema.teacher(input_ids=input_ids, attention_mask=attention_mask)
                    teacher_logits = teacher_outputs.logits

            loss_dict = compute_structured_loss(
                student_logits,
                labels,
                teacher_logits=teacher_logits,
                business_weight=business_weight,
                belief_weight=belief_weight,
                next_act_weight=next_act_weight,
                distill_weight=distill_weight,
                distill_temperature=distill_temperature,
            )

            loss = loss_dict["loss_total"] / gradient_accumulation_steps
            loss.backward()

            if (num_batches + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update()
                optimizer.zero_grad()

            total_loss += loss.item() * gradient_accumulation_steps
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        epoch_metrics = {
            "epoch": epoch,
            "avg_loss": avg_loss,
            "loss_hard": loss_dict.get("loss_hard", torch.tensor(0.0)).item(),
            "loss_kd": loss_dict.get("loss_kd", torch.tensor(0.0)).item(),
        }
        metrics_log.append(epoch_metrics)
        print(f"Epoch {epoch}: loss={avg_loss:.4f}")

    model.save_pretrained(output_path / "student")
    tokenizer.save_pretrained(output_path / "student")
    ema.save(output_path / "ema_teacher.pt")

    write_json(metrics_log, output_path / "wm_metrics.json")
    return {"output_dir": str(output_path), "final_metrics": metrics_log[-1] if metrics_log else {}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train customer service world model.")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ema-momentum", type=float, default=0.99)
    parser.add_argument("--distill-weight", type=float, default=0.1)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--business-weight", type=float, default=1.0)
    parser.add_argument("--belief-weight", type=float, default=0.5)
    parser.add_argument("--next-act-weight", type=float, default=0.5)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    if args.use_lora:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if torch.cuda.is_available():
        model.cuda()

    dataset = CustomerServiceWorldModelDataset(
        args.train_jsonl, tokenizer,
        max_prompt_length=2048, max_target_length=256,
    )

    train_world_model(
        model=model, tokenizer=tokenizer, train_dataset=dataset,
        output_dir=args.output_dir,
        ema_momentum=args.ema_momentum,
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
        business_weight=args.business_weight,
        belief_weight=args.belief_weight,
        next_act_weight=args.next_act_weight,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
