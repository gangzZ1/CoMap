from __future__ import annotations

import torch
from unittest.mock import MagicMock

from integrations.mock_retail.environment import MockRetailEnvironment
from training.run_co_evolution import rollout


class TestRolloutVisibleState:
    def test_rollout_populates_agent_visible_business_state(self):
        env = MockRetailEnvironment()
        config = {
            "tools": env.tool_schemas,
            "rollout": {"max_steps": 2, "temperature": 0.0},
        }
        tasks = [
            {
                "task_id": "T_VIS_01",
                "goal": "Cancel order A1024",
                "intent": "cancel_order",
                "customer_id": "C001",
                "order_id": "A1024",
                "initial_db": {
                    "C001": {
                        "identity_verified": False,
                        "order_id": "A1024",
                        "order_status": "pending",
                        "payment_status": "paid",
                        "return_eligible": True,
                        "return_status": "not_started",
                        "refund_status": "not_started",
                    }
                },
            }
        ]

        param = torch.nn.Parameter(torch.zeros(1))

        class FakeModel:
            def parameters(self):
                return iter([param])
            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 3, 4, 5]])

        model = FakeModel()

        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2
        tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        tokenizer.decode.return_value = '{"strategy":"respond","response":"Let me help","tool_call":null}'

        records = rollout(model, tokenizer, env, tasks, config, round_id=0, policy_ckpt="test", output_dir="/tmp/test_vis")

        for record in records:
            assert "agent_visible_business_state" in record
            assert record["agent_visible_business_state"] is not None
            assert "return_eligible" not in record.get("agent_visible_business_state", {})
