from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW

from common import ProjectLayout, read_jsonl, write_json


def prepare_policy_for_lora(model, policy_cfg: dict[str, Any]):
    from peft import PeftModel, LoraConfig, get_peft_model
    if isinstance(model, PeftModel):
        return model
    lora_config = LoraConfig(
        r=policy_cfg.get("lora_rank", 16),
        lora_alpha=policy_cfg.get("lora_alpha", 32),
        lora_dropout=policy_cfg.get("lora_dropout", 0.05),
        target_modules=policy_cfg.get("lora_target_modules", ["q_proj", "v_proj"]),
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


def compute_adapter_hash(model) -> str:
    import hashlib
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        if param.requires_grad:
            h.update(name.encode())
            h.update(param.data.cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def weighted_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    vocab_size = shift_logits.shape[-1]
    flat_logits = shift_logits.reshape(-1, vocab_size)
    flat_labels = shift_labels.reshape(-1)
    per_token_ce = F.cross_entropy(flat_logits, flat_labels, reduction="none", ignore_index=ignore_index)
    per_token_ce = per_token_ce.view(shift_labels.shape)
    mask = shift_labels.ne(ignore_index).float()
    per_sample_loss = (per_token_ce * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    weighted = per_sample_loss * sample_weights
    return weighted.mean()


class PolicySFTDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer,
        *,
        max_input_length: int = 2048,
        max_output_length: int = 256,
        success_sample_weight: float = 1.0,
        correction_sample_weight: float = 1.5,
    ):
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.success_weight = success_sample_weight
        self.correction_weight = correction_sample_weight
        self.examples = []
        for record in records:
            example = self._encode(record)
            if example is not None:
                self.examples.append(example)

    _rejected_count: int = 0

    def _encode(self, record: dict[str, Any]) -> Optional[dict[str, Any]]:
        prompt = self._build_prompt(record)
        sample_type = record.get("sample_type")
        if sample_type == "correction":
            target_action = record.get("correction_action")
        else:
            target_action = record.get("agent_action")

        if not target_action:
            PolicySFTDataset._rejected_count += 1
            return None

        target = json.dumps(target_action, sort_keys=True, ensure_ascii=False)

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False, truncation=True, max_length=self.max_input_length)
        target_ids = self.tokenizer.encode(target, add_special_tokens=False, truncation=True, max_length=self.max_output_length)

        eos = self.tokenizer.eos_token_id
        if eos is not None:
            target_ids = target_ids + [eos]

        input_ids = prompt_ids + target_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + target_ids

        is_correction = sample_type == "correction"
        weight = self.correction_weight if is_correction else self.success_weight

        if len(input_ids) == 0:
            return None

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_weight": torch.tensor(weight, dtype=torch.float),
        }

    def _build_prompt(self, record: dict[str, Any]) -> str:
        dialogue = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in record.get("dialogue_history", [])
        )
        visible_state = json.dumps(record.get("agent_visible_business_state", {}), sort_keys=True)
        belief = json.dumps(record.get("belief_state_before", {}), sort_keys=True)
        tools = json.dumps(sorted(record.get("available_tools", {}).keys()))

        return (
            f"Task: {record.get('goal', '')}\n"
            f"Dialogue:\n{dialogue}\n"
            f"Visible business state: {visible_state}\n"
            f"Belief state: {belief}\n"
            f"Available tools: {tools}\n"
            f"Output the next action as JSON:\n"
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


def train_policy_sft(
    *,
    model,
    tokenizer,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    output_dir: str,
    learning_rate: float = 1e-4,
    epochs: int = 2,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    success_sample_weight: float = 1.0,
    correction_sample_weight: float = 1.5,
    max_input_length: int = 2048,
    max_output_length: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    train_dataset = PolicySFTDataset(
        train_records, tokenizer,
        max_input_length=max_input_length,
        max_output_length=max_output_length,
        success_sample_weight=success_sample_weight,
        correction_sample_weight=correction_sample_weight,
    )
    val_dataset = PolicySFTDataset(
        val_records, tokenizer,
        max_input_length=max_input_length,
        max_output_length=max_output_length,
        success_sample_weight=1.0,
        correction_sample_weight=1.0,
    )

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
        weights = torch.stack([item["sample_weight"] for item in batch])
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "sample_weight": weights}

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = AdamW(model.parameters(), lr=learning_rate)
    device = next(model.parameters()).device

    metrics_log = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            weights = batch["sample_weight"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            weighted_loss = weighted_causal_lm_loss(outputs.logits, labels, weights)
            weighted_loss = weighted_loss / gradient_accumulation_steps
            weighted_loss.backward()

            if (step_idx + 1) % gradient_accumulation_steps == 0 or step_idx == len(train_loader) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            total_loss += weighted_loss.item() * gradient_accumulation_steps
            num_batches += 1

        avg_train_loss = total_loss / max(num_batches, 1)

        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                weights = batch["sample_weight"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                val_loss += weighted_causal_lm_loss(outputs.logits, labels, weights).item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        }
        metrics_log.append(epoch_metrics)
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    write_json(metrics_log, output_path / "metrics.json")
    return {"output_dir": str(output_path), "final_metrics": metrics_log[-1] if metrics_log else {}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train customer service policy with LoRA-SFT.")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--success-sample-weight", type=float, default=1.0)
    parser.add_argument("--correction-sample-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, trust_remote_code=True, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )

    try:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    except ImportError:
        print("peft not available, training full model.")

    train_records = list(read_jsonl(args.train_jsonl))
    if args.val_jsonl:
        val_records = list(read_jsonl(args.val_jsonl))
    else:
        episode_ids = list({r.get("episode_id", r.get("task_id", "")) for r in train_records})
        val_eids: set[str] = set()
        for eid in episode_ids:
            digest = hashlib.sha1(eid.encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) / 0xFFFFFFFF
            if bucket < 0.1:
                val_eids.add(eid)
        if not val_eids and episode_ids:
            val_eids = {episode_ids[0]}
        val_records = [r for r in train_records if r.get("episode_id", r.get("task_id", "")) in val_eids]
        train_records = [r for r in train_records if r.get("episode_id", r.get("task_id", "")) not in val_eids]
        if not val_records:
            val_records = train_records[:max(1, len(train_records) // 10)]

    train_policy_sft(
        model=model,
        tokenizer=tokenizer,
        train_records=train_records,
        val_records=val_records,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        success_sample_weight=args.success_sample_weight,
        correction_sample_weight=args.correction_sample_weight,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
