from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from common import ProjectLayout, write_json
from world_model.customer_service_dataset import CustomerServiceWorldModelDataset
from world_model.structured_losses import compute_structured_loss
from world_model.structured_metrics import compute_all_world_model_metrics
from world_model.ema import EMATeacher, LoRAEMATeacher


class WorldModelTrainerState:
    def __init__(self):
        self.epoch = 0
        self.global_step = 0
        self.total_epochs = 0
        self.best_loss = float("inf")
        self.start_time = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "total_epochs": self.total_epochs,
            "best_loss": self.best_loss,
            "elapsed_seconds": time.time() - self.start_time,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorldModelTrainerState":
        state = cls()
        state.epoch = data.get("epoch", 0)
        state.global_step = data.get("global_step", 0)
        state.total_epochs = data.get("total_epochs", 0)
        state.best_loss = data.get("best_loss", float("inf"))
        return state


def train_world_model(
    *,
    model,
    tokenizer,
    train_dataset: CustomerServiceWorldModelDataset,
    output_dir: str,
    ema_momentum: float = 0.99,
    distill_weight: float = 0.1,
    distill_temperature: float = 2.0,
    consistency_verification_weight: float = 0.0,
    learning_rate: float = 2e-5,
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 8,
    seed: int = 42,
    resume_from: Optional[str] = None,
    use_lora: bool = False,
    init_mode: str = 'continue_training',
) -> dict[str, Any]:
    torch.manual_seed(seed)

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device

    is_peft_model = hasattr(model, "base_model") and hasattr(model.base_model, "model")
    if use_lora_ema := (use_lora and is_peft_model and distill_weight > 0):
        ema = LoRAEMATeacher(model, momentum=ema_momentum, device=device)
    else:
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
    total_steps = epochs * len(train_loader) // gradient_accumulation_steps
    warmup_steps = max(1, total_steps // 10)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 1.0 - 0.5 * progress)

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)

    trainer_state = WorldModelTrainerState()
    trainer_state.total_epochs = epochs

    start_epoch = 0
    if resume_from:
        resume_path = Path(resume_from).expanduser().resolve()
        if init_mode == 'next_round_init':
            _load_checkpoint(
                resume_path, model, ema, None, None,
                trainer_state, use_lora_ema=use_lora_ema,
            )
            trainer_state.global_step = 0
            trainer_state.epoch = 0
            start_epoch = 0
            print(f"  next_round_init: loaded Student/EMA weights from {resume_path}, reset optimizer/step")
        else:
            _load_checkpoint(
                resume_path, model, ema, optimizer, scheduler,
                trainer_state, use_lora_ema=use_lora_ema,
            )
            start_epoch = trainer_state.epoch
            print(f"  Resumed from epoch {start_epoch}, global_step {trainer_state.global_step}")

    end_epoch = start_epoch + epochs
    metrics_log = []
    for epoch in range(start_epoch, end_epoch):
        model.train()
        total_loss = 0.0
        total_loss_hard = 0.0
        total_loss_kd = 0.0
        num_batches = 0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            student_logits = outputs.logits

            teacher_logits = None
            if distill_weight > 0:
                with torch.no_grad():
                    if use_lora_ema:
                        with ema.use_ema_weights():
                            teacher_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    else:
                        teacher_outputs = ema.teacher(input_ids=input_ids, attention_mask=attention_mask)
                    teacher_logits = teacher_outputs.logits

            loss_dict = compute_structured_loss(
                student_logits,
                labels,
                teacher_logits=teacher_logits,
                distill_weight=distill_weight,
                distill_temperature=distill_temperature,
            )

            loss = loss_dict["loss_total"] / gradient_accumulation_steps
            loss.backward()

            if (step_idx + 1) % gradient_accumulation_steps == 0 or step_idx == len(train_loader) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ema.update()
                optimizer.zero_grad()
                trainer_state.global_step += 1

            total_loss += loss.item() * gradient_accumulation_steps
            total_loss_hard += loss_dict.get("loss_hard", torch.tensor(0.0)).item()
            total_loss_kd += loss_dict.get("loss_kd", torch.tensor(0.0)).item()

        num_batches = step_idx + 1
        avg_loss = total_loss / max(num_batches, 1)
        avg_loss_hard = total_loss_hard / max(num_batches, 1)
        avg_loss_kd = total_loss_kd / max(num_batches, 1)

        trainer_state.epoch = epoch + 1
        if avg_loss < trainer_state.best_loss:
            trainer_state.best_loss = avg_loss

        epoch_metrics = {
            "epoch": epoch,
            "avg_loss": avg_loss,
            "loss_hard": avg_loss_hard,
            "loss_kd": avg_loss_kd,
            "global_step": trainer_state.global_step,
        }
        metrics_log.append(epoch_metrics)
        print(f"Epoch {epoch}: loss={avg_loss:.4f} (hard={avg_loss_hard:.4f}, kd={avg_loss_kd:.4f})")

    _save_checkpoint(
        output_path, model, ema, optimizer, scheduler,
        trainer_state, tokenizer, metrics_log, use_lora_ema=use_lora_ema,
    )

    return {
        "output_dir": str(output_path),
        "final_metrics": metrics_log[-1] if metrics_log else {},
        "trainer_state": trainer_state.to_dict(),
        "use_lora_ema": use_lora_ema,
        "ema_checkpoint_info": {
            "ema_teacher_path": str(output_path / "ema_teacher_lora.pt") if use_lora_ema else str(output_path / "ema_teacher.pt"),
            "ema_adapter_dir": str(output_path / "ema_teacher_adapter") if use_lora_ema else None,
            "ema_momentum": ema_momentum,
        },
    }


def _save_checkpoint(
    output_path: Path,
    model,
    ema,
    optimizer,
    scheduler,
    trainer_state: WorldModelTrainerState,
    tokenizer,
    metrics_log: list[dict[str, Any]],
    *,
    use_lora_ema: bool = False,
) -> None:
    student_dir = output_path / "student"
    student_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(student_dir))
    tokenizer.save_pretrained(str(student_dir))

    if use_lora_ema:
        ema_adapter_dir = output_path / "ema_teacher_adapter"
        ema.save_adapter(ema_adapter_dir)
        ema.save(output_path / "ema_teacher_lora.pt")
    else:
        ema.save(output_path / "ema_teacher.pt")

    torch.save(optimizer.state_dict(), output_path / "optimizer.pt")
    torch.save(scheduler.state_dict(), output_path / "scheduler.pt")

    write_json(trainer_state.to_dict(), output_path / "trainer_state.json")
    write_json(metrics_log, output_path / "wm_metrics.json")


def _load_checkpoint(
    resume_path: Path,
    model,
    ema,
    optimizer,
    scheduler,
    trainer_state: WorldModelTrainerState,
    *,
    use_lora_ema: bool = False,
) -> None:
    optimizer_path = resume_path / "optimizer.pt"
    if optimizer is not None and optimizer_path.exists():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))

    scheduler_path = resume_path / "scheduler.pt"
    if scheduler is not None and scheduler_path.exists():
        scheduler.load_state_dict(torch.load(scheduler_path, map_location="cpu"))

    trainer_state_path = resume_path / "trainer_state.json"
    if trainer_state_path.exists():
        with open(trainer_state_path, "r", encoding="utf-8") as f:
            ts_data = json.load(f)
        loaded = WorldModelTrainerState.from_dict(ts_data)
        trainer_state.epoch = loaded.epoch
        trainer_state.global_step = loaded.global_step
        trainer_state.best_loss = loaded.best_loss

    if use_lora_ema:
        ema_path = resume_path / "ema_teacher_lora.pt"
    else:
        ema_path = resume_path / "ema_teacher.pt"
    if ema_path.exists():
        ema.load_state_dict(torch.load(ema_path, map_location="cpu"))


def evaluate_world_model(
    *,
    model,
    tokenizer,
    test_records: list[dict],
    env,
    tool_schemas: dict[str, Any],
    output_dir: str,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> dict[str, Any]:
    from world_model.customer_service_inference import world_model_predict
    from customer_service.state_delta import compute_business_delta

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []

    for record in test_records:
        visible_state = record.get("agent_visible_business_state")
        if visible_state is None:
            full_state = record.get("business_state_before", {})
            visible_state = {k: v for k, v in full_state.items() if k != "return_eligible"}

        inference_result = world_model_predict(
            model,
            tokenizer,
            goal=record.get("goal", ""),
            dialogue_history=record.get("dialogue_history", []),
            visible_business_state=visible_state,
            belief_state=record.get("belief_state_before", {}),
            candidate_action=record.get("agent_action", {}),
            available_tools=tool_schemas,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            retry_once=True,
        )

        true_tool_success = (record.get("tool_result") or {}).get("success", False)
        true_business_delta = record.get("business_state_delta", {})
        belief_after = record.get("belief_state_after", {})
        belief_before = record.get("belief_state_before", {})
        known_slots_added = {
            k: v for k, v in belief_after.get("known_slots", {}).items()
            if k not in belief_before.get("known_slots", {})
        }
        true_belief_transition = {
            "intent": belief_after.get("intent"),
            "known_slots_added": known_slots_added,
            "missing_slots": belief_after.get("missing_slots", []),
            "commitment": belief_after.get("commitment", "unknown"),
            "unresolved_issues": belief_after.get("unresolved_issues", []),
        }
        true_next_user_act = belief_after.get("next_user_act")

        result_entry = {
            "prediction": inference_result.prediction.model_dump() if inference_result.prediction else None,
            "parse_success": inference_result.parse_success,
            "raw_output": inference_result.raw_output,
            "parse_error": inference_result.parse_error,
            "retried": inference_result.retried,
            "true_tool_success": true_tool_success,
            "true_business_delta": true_business_delta,
            "true_belief_transition": true_belief_transition,
            "true_next_user_act": true_next_user_act,
            "task_id": record.get("task_id"),
            "step_id": record.get("step_id"),
        }
        results.append(result_entry)

    metrics = compute_all_world_model_metrics(results)

    write_json(metrics, output_path / "wm_eval_metrics.json")
    write_json(results, output_path / "wm_eval_results.json")

    return {"metrics": metrics, "num_samples": len(results), "output_dir": str(output_path)}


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
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--resume-from", default=None, help="Path to previous WM checkpoint dir to resume from.")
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
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        resume_from=args.resume_from,
        use_lora=args.use_lora,
    )


if __name__ == "__main__":
    main()
