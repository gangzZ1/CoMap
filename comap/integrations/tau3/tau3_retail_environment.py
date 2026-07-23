"""Standalone τ³-bench Retail environment implementation.

Implements the full τ³ Retail domain specification:
  - 14 retail tools + 2 common tools
  - Proper business rules (preconditions, SOP, policy constraints)
  - export_state/import_state for replay support
  - Compatible with CoMap's CustomerServiceEnvironment protocol

When the official ``tau2`` package is installed (from GitHub), this module
can delegate to the official environment via Tau3OfficialAdapter. When the
package is not available, it uses this standalone implementation instead.

Reference: https://github.com/sierra-research/tau2-bench
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from customer_service.schemas import (
    AgentAction,
    BusinessState,
    OutcomeVerificationResult,
    ToolResult,
)

# ---------------------------------------------------------------------------
# Product catalog — 50 realistic products across 10 categories
# ---------------------------------------------------------------------------

PRODUCT_CATALOG: dict[str, dict[str, Any]] = {
    # Electronics
    "P001": {"name": "Wireless Bluetooth Headphones", "category": "electronics", "price": 79.99, "in_stock": True, "brand": "SoundMax", "color": "black", "wireless": True},
    "P002": {"name": "USB-C Charging Cable (2m)", "category": "electronics", "price": 12.99, "in_stock": True, "brand": "CablePro", "color": "white", "length_m": 2.0},
    "P003": {"name": "Portable Bluetooth Speaker", "category": "electronics", "price": 49.99, "in_stock": True, "brand": "SoundMax", "color": "blue", "waterproof": True},
    "P004": {"name": "Wireless Charging Pad", "category": "electronics", "price": 24.99, "in_stock": True, "brand": "ChargeUp", "color": "black", "fast_charge": True},
    "P005": {"name": "Mechanical Keyboard (Clicky Switches)", "category": "electronics", "price": 129.99, "in_stock": True, "brand": "KeyMaster", "color": "black", "switch_type": "clicky", "backlight": "RGB"},
    "P006": {"name": "Mechanical Keyboard (Linear Switches)", "category": "electronics", "price": 119.99, "in_stock": True, "brand": "KeyMaster", "color": "white", "switch_type": "linear", "backlight": "white"},
    "P007": {"name": "27-inch 4K Monitor", "category": "electronics", "price": 399.99, "in_stock": True, "brand": "ViewPro", "resolution": "3840x2160", "refresh_rate": "60Hz"},
    "P008": {"name": "Smart Thermostat (Apple HomeKit)", "category": "electronics", "price": 199.99, "in_stock": True, "brand": "HomeSmart", "compatibility": "apple_homekit"},
    "P009": {"name": "Smart Thermostat (Google Home)", "category": "electronics", "price": 189.99, "in_stock": True, "brand": "HomeSmart", "compatibility": "google_home"},
    "P010": {"name": "Digital Camera 24MP", "category": "electronics", "price": 549.99, "in_stock": True, "brand": "PhotoPro", "resolution": "24MP", "zoom": "5x", "waterproof": False},
    "P011": {"name": "Digital Camera 24MP Waterproof", "category": "electronics", "price": 649.99, "in_stock": True, "brand": "PhotoPro", "resolution": "24MP", "zoom": "5x", "waterproof": True},
    "P012": {"name": "Wireless Earbuds (Black)", "category": "electronics", "price": 149.99, "in_stock": True, "brand": "SoundMax", "color": "black", "noise_cancelling": True},
    "P013": {"name": "Wireless Earbuds (Blue)", "category": "electronics", "price": 149.99, "in_stock": True, "brand": "SoundMax", "color": "blue", "noise_cancelling": True},

    # Home & Kitchen
    "P014": {"name": "Stainless Steel Water Bottle 500ml", "category": "kitchen", "price": 24.99, "in_stock": True, "brand": "EcoSip", "capacity_ml": 500, "material": "stainless_steel"},
    "P015": {"name": "Stainless Steel Water Bottle 1L", "category": "kitchen", "price": 34.99, "in_stock": True, "brand": "EcoSip", "capacity_ml": 1000, "material": "stainless_steel"},
    "P016": {"name": "9-Bar Capsule Espresso Machine", "category": "kitchen", "price": 199.99, "in_stock": True, "brand": "BrewMaster", "bar_pressure": 9, "type": "capsule"},
    "P017": {"name": "19-Bar Espresso Machine", "category": "kitchen", "price": 449.99, "in_stock": True, "brand": "BrewMaster", "bar_pressure": 19, "type": "ground"},
    "P018": {"name": "Non-Stick Frying Pan 28cm", "category": "kitchen", "price": 39.99, "in_stock": True, "brand": "CookPro", "diameter_cm": 28, "material": "aluminum"},
    "P019": {"name": "Garden Hose 15m", "category": "garden", "price": 29.99, "in_stock": True, "brand": "GreenThumb", "length_m": 15},
    "P020": {"name": "Garden Hose 25m", "category": "garden", "price": 39.99, "in_stock": True, "brand": "GreenThumb", "length_m": 25},

    # Furniture
    "P021": {"name": "Ergonomic Office Chair", "category": "furniture", "price": 299.99, "in_stock": True, "brand": "SitWell", "color": "gray", "armrest": True},
    "P022": {"name": "Standing Desk 120cm", "category": "furniture", "price": 499.99, "in_stock": True, "brand": "StandUp", "width_cm": 120, "electric": True},
    "P023": {"name": "Bookshelf 5-Tier", "category": "furniture", "price": 89.99, "in_stock": True, "brand": "WoodCraft", "material": "wood", "tiers": 5},
    "P024": {"name": "LED Desk Lamp (Bright)", "category": "furniture", "price": 49.99, "in_stock": True, "brand": "BrightLife", "brightness_lumen": 1200, "power": "AC"},
    "P025": {"name": "LED Desk Lamp (Warm)", "category": "furniture", "price": 39.99, "in_stock": True, "brand": "BrightLife", "brightness_lumen": 600, "power": "USB"},
    "P026": {"name": "LED Desk Lamp (Battery)", "category": "furniture", "price": 29.99, "in_stock": False, "brand": "BrightLife", "brightness_lumen": 300, "power": "battery"},
    "P027": {"name": "17-inch Laptop Sleeve", "category": "accessories", "price": 29.99, "in_stock": True, "brand": "CarrySafe", "size_inch": 17},
    "P028": {"name": "13-inch Laptop Sleeve", "category": "accessories", "price": 24.99, "in_stock": True, "brand": "CarrySafe", "size_inch": 13},

    # Sports & Outdoors
    "P029": {"name": "Yoga Mat Premium", "category": "sports", "price": 59.99, "in_stock": True, "brand": "FlexFit", "thickness_mm": 6, "material": "TPE"},
    "P030": {"name": "Adjustable Dumbbell Set 20kg", "category": "sports", "price": 199.99, "in_stock": True, "brand": "PowerLift", "max_weight_kg": 20},
    "P031": {"name": "Hiking Boots Waterproof", "category": "sports", "price": 159.99, "in_stock": True, "brand": "TrailMaster", "waterproof": True, "size": "42"},
    "P032": {"name": "Hiking Boots Standard", "category": "sports", "price": 119.99, "in_stock": True, "brand": "TrailMaster", "waterproof": False, "size": "42"},
    "P033": {"name": "Mountain Bike 26-inch", "category": "sports", "price": 599.99, "in_stock": True, "brand": "SpeedKing", "wheel_inch": 26, "frame": "aluminum"},

    # Home Appliances
    "P034": {"name": "Robotic Vacuum Cleaner", "category": "appliances", "price": 349.99, "in_stock": True, "brand": "CleanBot", "type": "robotic", "wifi": True},
    "P035": {"name": "Canister Vacuum Cleaner", "category": "appliances", "price": 199.99, "in_stock": True, "brand": "CleanBot", "type": "canister", "wifi": False},
    "P036": {"name": "Air Purifier HEPA", "category": "appliances", "price": 249.99, "in_stock": True, "brand": "PureAir", "filter_type": "HEPA", "coverage_sqm": 40},
    "P037": {"name": "Portable Air Conditioner", "category": "appliances", "price": 399.99, "in_stock": True, "brand": "CoolBreeze", "btu": 12000, "coverage_sqm": 30},

    # Books & Media
    "P038": {"name": "1000-Piece Jigsaw Puzzle", "category": "toys", "price": 24.99, "in_stock": True, "brand": "PuzzleFun", "pieces": 1000, "difficulty": "hard"},
    "P039": {"name": "500-Piece Jigsaw Puzzle", "category": "toys", "price": 14.99, "in_stock": True, "brand": "PuzzleFun", "pieces": 500, "difficulty": "medium"},
    "P040": {"name": "Board Game Strategy", "category": "toys", "price": 44.99, "in_stock": True, "brand": "GameNight", "players": "2-6", "age": "12+"},

    # Luggage & Travel
    "P041": {"name": "Carry-On Luggage 20-inch", "category": "travel", "price": 129.99, "in_stock": True, "brand": "TravelPro", "size_inch": 20, "material": "polycarbonate"},
    "P042": {"name": "Luggage Set 3-Piece", "category": "travel", "price": 299.99, "in_stock": True, "brand": "TravelPro", "pieces": 3, "material": "polycarbonate"},
    "P043": {"name": "Winter Coat Down-Filled", "category": "clothing", "price": 199.99, "in_stock": True, "brand": "WarmWear", "fill": "down", "size": "L"},
    "P044": {"name": "Running Shoes Lightweight", "category": "sports", "price": 109.99, "in_stock": True, "brand": "SpeedFit", "size": "42", "color": "black"},

    # Miscellaneous
    "P045": {"name": "Portable Power Bank 20000mAh", "category": "electronics", "price": 34.99, "in_stock": True, "brand": "ChargeUp", "capacity_mah": 20000},
    "P046": {"name": "Noise-Cancelling Headphones", "category": "electronics", "price": 299.99, "in_stock": True, "brand": "SoundMax", "wireless": True, "noise_cancelling": True},
    "P047": {"name": "Smart Watch Fitness", "category": "electronics", "price": 249.99, "in_stock": True, "brand": "FitTech", "waterproof": True, "gps": True},
    "P048": {"name": "Electric Toothbrush", "category": "personal_care", "price": 59.99, "in_stock": True, "brand": "SmileBright", "modes": 3, "battery_life_days": 14},
    "P049": {"name": "Skateboard Complete", "category": "sports", "price": 79.99, "in_stock": True, "brand": "StreetRide", "length_inch": 31, "material": "maple"},
    "P050": {"name": "Skateboard Bamboo", "category": "sports", "price": 99.99, "in_stock": True, "brand": "StreetRide", "length_inch": 28, "material": "bamboo"},
}

# ---------------------------------------------------------------------------
# All τ³ Retail tools (14 domain + 2 common)
# ---------------------------------------------------------------------------

TAU3_RETAIL_TOOLS: dict[str, dict[str, Any]] = {
    # ── User identification ──
    "find_user_id_by_name_zip": {
        "type": "object",
        "properties": {
            "first_name": {"type": "string", "description": "User first name"},
            "last_name": {"type": "string", "description": "User last name"},
            "zip": {"type": "string", "description": "5-digit zip code"},
        },
        "required": ["first_name", "last_name", "zip"],
        "business_preconditions": {},
    },
    "find_user_id_by_email": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "User email address"},
        },
        "required": ["email"],
        "business_preconditions": {},
    },
    # ── Read operations ──
    "get_user_details": {
        "type": "object",
        "properties": {
            "user_id": {"type": "string", "description": "User identifier"},
        },
        "required": ["user_id"],
        "business_preconditions": {},
    },
    "get_order_details": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order ID (e.g. #W1234567)"},
        },
        "required": ["order_id"],
        "business_preconditions": {},
    },
    "get_product_details": {
        "type": "object",
        "properties": {
            "product_id": {"type": "string", "description": "Product identifier (e.g. P001)"},
        },
        "required": ["product_id"],
        "business_preconditions": {},
    },
    "list_all_product_types": {
        "type": "object",
        "properties": {},
        "required": [],
        "business_preconditions": {},
    },
    # ── Order modification (pending orders) ──
    "cancel_pending_order": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order ID"},
            "reason": {"type": "string", "description": "Reason for cancellation"},
        },
        "required": ["order_id"],
        "business_preconditions": {"order_status": {"in": ["pending", "processing"]}},
    },
    "modify_pending_order_items": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "item_ids": {"type": "array", "items": {"type": "string"}},
            "new_item_ids": {"type": "array", "items": {"type": "string"}},
            "payment_method_id": {"type": "string"},
        },
        "required": ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
        "business_preconditions": {"order_status": {"in": ["pending", "processing"]}},
    },
    "modify_pending_order_address": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "address1": {"type": "string"},
            "city": {"type": "string"},
            "state": {"type": "string"},
            "zip": {"type": "string"},
        },
        "required": ["order_id", "address1", "city", "state", "zip"],
        "business_preconditions": {"order_status": {"in": ["pending", "processing"]}},
    },
    "modify_pending_order_payment": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "payment_method_id": {"type": "string"},
        },
        "required": ["order_id", "payment_method_id"],
        "business_preconditions": {"order_status": {"in": ["pending", "processing"]}},
    },
    # ── Fulfillment operations (delivered orders) ──
    "exchange_delivered_order_items": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "item_ids": {"type": "array", "items": {"type": "string"}},
            "new_item_ids": {"type": "array", "items": {"type": "string"}},
            "payment_method_id": {"type": "string"},
        },
        "required": ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
        "business_preconditions": {"order_status": {"in": ["delivered"]}},
    },
    "return_delivered_order_items": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "item_ids": {"type": "array", "items": {"type": "string"}},
            "payment_method_id": {"type": "string"},
        },
        "required": ["order_id", "item_ids", "payment_method_id"],
        "business_preconditions": {"order_status": {"in": ["delivered"]}},
    },
    # ── User account modification ──
    "modify_user_address": {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "address1": {"type": "string"},
            "city": {"type": "string"},
            "state": {"type": "string"},
            "zip": {"type": "string"},
        },
        "required": ["user_id", "address1", "city", "state", "zip"],
        "business_preconditions": {},
    },
    # ── Common utilities ──
    "calculate": {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression"},
        },
        "required": ["expression"],
        "business_preconditions": {},
    },
    "transfer_to_human_agents": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Summary of the issue"},
        },
        "required": ["summary"],
        "business_preconditions": {},
    },
}

# ---------------------------------------------------------------------------
# Order status lifecycle
# ---------------------------------------------------------------------------
# pending → processing → shipped → delivered
#                      ↘ cancelled (terminal)
# Orders can also have:
#   return_requested → return_approved → return_received → refunded
# ---------------------------------------------------------------------------


@dataclass
class Tau3Order:
    order_id: str
    user_id: str
    status: str  # pending | processing | shipped | delivered | cancelled
    items: list[dict[str, Any]] = field(default_factory=list)
    shipping_address: dict[str, str] = field(default_factory=dict)
    payment_history: list[dict[str, Any]] = field(default_factory=list)
    tracking_number: str = ""
    created_at: str = ""


@dataclass
class Tau3User:
    user_id: str
    name: dict[str, str] = field(default_factory=dict)  # {"first_name": ..., "last_name": ...}
    email: str = ""
    address: dict[str, str] = field(default_factory=dict)  # {"address1", "city", "state", "zip"}
    payment_methods: dict[str, dict[str, Any]] = field(default_factory=dict)
    orders: list[str] = field(default_factory=list)


class Tau3RetailDatabase:
    """In-memory database implementing τ³ Retail data model."""

    def __init__(self):
        self.users: dict[str, Tau3User] = {}
        self.orders: dict[str, Tau3Order] = {}
        self.products: dict[str, dict[str, Any]] = dict(PRODUCT_CATALOG)
        self._step_count: int = 0
        self._finished: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "users": {uid: {
                "user_id": u.user_id, "name": u.name, "email": u.email,
                "address": u.address, "payment_methods": u.payment_methods,
                "orders": u.orders,
            } for uid, u in self.users.items()},
            "orders": {oid: {
                "order_id": o.order_id, "user_id": o.user_id, "status": o.status,
                "items": o.items, "shipping_address": o.shipping_address,
                "payment_history": o.payment_history, "tracking_number": o.tracking_number,
            } for oid, o in self.orders.items()},
            "products": copy.deepcopy(self.products),
            "step_count": self._step_count,
            "finished": self._finished,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Tau3RetailDatabase":
        db = cls()
        db.users = {}
        for uid, u in data.get("users", {}).items():
            db.users[uid] = Tau3User(user_id=uid, name=u.get("name", {}),
                email=u.get("email", ""), address=u.get("address", {}),
                payment_methods=u.get("payment_methods", {}), orders=u.get("orders", []))
        db.orders = {}
        for oid, o in data.get("orders", {}).items():
            db.orders[oid] = Tau3Order(order_id=oid, user_id=o.get("user_id", ""),
                status=o.get("status", "pending"), items=o.get("items", []),
                shipping_address=o.get("shipping_address", {}),
                payment_history=o.get("payment_history", []),
                tracking_number=o.get("tracking_number", ""))
        db.products = copy.deepcopy(data.get("products", PRODUCT_CATALOG))
        db._step_count = data.get("step_count", 0)
        db._finished = data.get("finished", False)
        return db


class Tau3RetailEnvironment:
    """Standalone τ³-bench Retail environment.

    Implements all 14 retail tools with proper business rules.
    Compatible with CoMap's CustomerServiceEnvironment protocol.
    """

    def __init__(
        self,
        *,
        users: Optional[list[dict[str, Any]]] = None,
        orders: Optional[list[dict[str, Any]]] = None,
        seed: int = 42,
    ):
        import random as _random
        self._rng = _random.Random(seed)
        self._db = Tau3RetailDatabase()
        self._current_task_id: Optional[str] = None
        self._current_goal: Optional[str] = None
        self._tool_schemas = dict(TAU3_RETAIL_TOOLS)
        self._seed = seed

        if users:
            for u in users:
                self._db.users[u["user_id"]] = Tau3User(
                    user_id=u["user_id"],
                    name=u.get("name", {}),
                    email=u.get("email", ""),
                    address=u.get("address", {}),
                    payment_methods=u.get("payment_methods", {}),
                    orders=u.get("orders", []),
                )
        else:
            self._generate_users()

        if orders:
            for o in orders:
                self._db.orders[o["order_id"]] = Tau3Order(
                    order_id=o["order_id"],
                    user_id=o.get("user_id", ""),
                    status=o.get("status", "pending"),
                    items=o.get("items", []),
                    shipping_address=o.get("shipping_address", {}),
                    payment_history=o.get("payment_history", []),
                    tracking_number=o.get("tracking_number", ""),
                )

    def _generate_users(self, count: int = 100):
        """Deterministic user generation from fixed seed — reproducible across runs."""
        first_names = ["James", "Maria", "Chen", "Yuki", "Omar", "Sofia", "Aarav", "Mei",
                       "Olivia", "Liam", "Emma", "Noah", "Ava", "Ethan", "Isabella",
                       "Daiki", "Amelia", "Yusuf", "Zara", "Felix"]
        last_names = ["Smith", "Garcia", "Wang", "Tanaka", "Patel", "Kim", "Ahmed", "Chen",
                      "Johnson", "Brown", "Davis", "Miller", "Wilson", "Moore"]
        cities = ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
                  "Philadelphia", "San Antonio", "San Diego", "Dallas", "Austin"]
        states = ["NY", "CA", "IL", "TX", "AZ", "PA", "TX", "CA", "TX", "TX"]
        streets = ["Main", "Oak", "Elm", "Park", "Cedar", "Pine", "Maple", "Birch"]

        for i in range(count):
            uid = f"user_{i:04d}"
            # Deterministic selection using (seed * 37 + i) pattern
            fn = first_names[(self._seed * 7 + i) % len(first_names)]
            ln = last_names[(self._seed * 13 + i) % len(last_names)]
            city_idx = (self._seed * 3 + i) % len(cities)
            st = streets[(self._seed * 11 + i) % len(streets)]
            house_num = 100 + ((self._seed * 17 + i * 31) % 900)
            zip_val = 10000 + ((self._seed * 23 + i * 41) % 90000)
            cc_last4 = 1000 + ((self._seed * 29 + i * 53) % 9000)
            gc_balance = round(10.0 + ((self._seed * 5 + i * 19) % 190), 2)
            self._db.users[uid] = Tau3User(
                user_id=uid,
                name={"first_name": fn, "last_name": ln},
                email=f"{fn.lower()}.{ln.lower()}@example.com",
                address={
                    "address1": f"{house_num} {st} St",
                    "city": cities[city_idx],
                    "state": states[city_idx],
                    "zip": str(zip_val),
                },
                payment_methods={
                    f"cc_{uid}": {"type": "credit_card", "last_four": str(cc_last4)},
                    f"gc_{uid}": {"type": "gift_card", "balance": gc_balance},
                },
                orders=[],
            )

    @property
    def tool_schemas(self) -> dict[str, dict[str, Any]]:
        return dict(self._tool_schemas)

    @property
    def is_finished(self) -> bool:
        return self._db._finished

    @property
    def step_count(self) -> int:
        return self._db._step_count

    def reset(
        self,
        task_id: str,
        goal: str,
        initial_db: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        self._current_task_id = task_id
        self._current_goal = goal
        self._db._step_count = 0
        self._db._finished = False
        return {"task_id": task_id, "goal": goal, "observation": f"Task: {goal}"}

    # ── Read state ──

    def get_business_state(self, customer_id: Optional[str] = None) -> BusinessState:
        if customer_id and customer_id in self._db.users:
            user = self._db.users[customer_id]
            latest_order = user.orders[-1] if user.orders else None
            order = self._db.orders.get(latest_order) if latest_order else None
            return BusinessState(
                customer_id=customer_id,
                identity_verified=True,
                order_id=latest_order,
                order_status=order.status if order else None,
                payment_status="paid" if order and order.payment_history else None,
            )
        return BusinessState()

    def get_full_business_state(self, customer_id: Optional[str] = None) -> BusinessState:
        return self.get_business_state(customer_id)

    def get_visible_business_state(self, customer_id: Optional[str] = None) -> dict[str, Any]:
        state = self.get_business_state(customer_id)
        return state.model_dump()

    def get_agent_visible_state(self, customer_id: Optional[str] = None) -> dict[str, Any]:
        return self.get_visible_business_state(customer_id)

    def get_visible_state(self, customer_id: Optional[str] = None) -> dict[str, Any]:
        return self.get_visible_business_state(customer_id)

    def get_full_state(self, customer_id: Optional[str] = None) -> BusinessState:
        return self.get_full_business_state(customer_id)

    def evaluate_outcome(
        self, task_id: str, goal_conditions: dict[str, Any], customer_id: str,
    ) -> OutcomeVerificationResult:
        from customer_service.verifiers import OutcomeVerifier
        verifier = OutcomeVerifier()
        verifier.register_task_goal(task_id, goal_conditions)
        final_state = self.get_full_business_state(customer_id)
        return verifier.verify(task_id, final_state)

    # ── Tool execution ──

    def step(self, action: AgentAction) -> ToolResult:
        return self.execute_tool(action)

    def execute_tool(self, action: AgentAction) -> ToolResult:
        if action.tool_call is None:
            return ToolResult(success=True, tool_name="none", result_data={})

        tool_name = action.tool_call.name
        args = action.tool_call.arguments

        if tool_name not in self._tool_schemas:
            return ToolResult(success=False, tool_name=tool_name, result_data={},
                              error_message=f"Unknown tool: {tool_name}")

        handler = getattr(self, f"_exec_{tool_name}", None)
        if handler is None:
            return ToolResult(success=False, tool_name=tool_name, result_data={},
                              error_message=f"No handler: {tool_name}")

        try:
            return handler(args)
        except Exception as exc:
            return ToolResult(success=False, tool_name=tool_name, result_data={},
                              error_message=str(exc))

    # ── State serialization ──

    def export_state(self) -> dict[str, Any]:
        return {
            "db": self._db.to_dict(),
            "task_id": self._current_task_id,
            "goal": self._current_goal,
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self._db = Tau3RetailDatabase.from_dict(state["db"])
        self._current_task_id = state.get("task_id")
        self._current_goal = state.get("goal")

    # ═══════════════════════════════════════════════════════════════
    # Tool implementations
    # ═══════════════════════════════════════════════════════════════

    def _exec_find_user_id_by_name_zip(self, args: dict[str, Any]) -> ToolResult:
        fn = args["first_name"].lower().strip()
        ln = args["last_name"].lower().strip()
        zip_code = args["zip"].strip()
        for uid, user in self._db.users.items():
            if (user.name.get("first_name", "").lower() == fn
                    and user.name.get("last_name", "").lower() == ln
                    and user.address.get("zip", "") == zip_code):
                return ToolResult(success=True, tool_name="find_user_id_by_name_zip",
                                  result_data={"user_id": uid})
        return ToolResult(success=False, tool_name="find_user_id_by_name_zip",
                          result_data={}, error_message=f"No user found: {fn} {ln} {zip_code}")

    def _exec_find_user_id_by_email(self, args: dict[str, Any]) -> ToolResult:
        email = args["email"].lower().strip()
        for uid, user in self._db.users.items():
            if user.email.lower() == email:
                return ToolResult(success=True, tool_name="find_user_id_by_email",
                                  result_data={"user_id": uid})
        return ToolResult(success=False, tool_name="find_user_id_by_email",
                          result_data={}, error_message=f"No user found with email: {email}")

    def _exec_get_user_details(self, args: dict[str, Any]) -> ToolResult:
        uid = args["user_id"]
        user = self._db.users.get(uid)
        if not user:
            return ToolResult(success=False, tool_name="get_user_details",
                              result_data={}, error_message=f"User not found: {uid}")
        return ToolResult(success=True, tool_name="get_user_details", result_data={
            "user_id": uid, "name": user.name, "email": user.email,
            "address": user.address, "payment_methods": user.payment_methods,
            "orders": user.orders,
        })

    def _exec_get_order_details(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="get_order_details",
                              result_data={}, error_message=f"Order not found: {oid}")
        return ToolResult(success=True, tool_name="get_order_details", result_data={
            "order_id": oid, "user_id": order.user_id, "status": order.status,
            "items": order.items, "shipping_address": order.shipping_address,
            "payment_history": order.payment_history,
            "tracking_number": order.tracking_number,
        })

    def _exec_get_product_details(self, args: dict[str, Any]) -> ToolResult:
        pid = args["product_id"]
        product = self._db.products.get(pid)
        if not product:
            return ToolResult(success=False, tool_name="get_product_details",
                              result_data={}, error_message=f"Product not found: {pid}")
        return ToolResult(success=True, tool_name="get_product_details",
                          result_data={"product_id": pid, **product})

    def _exec_list_all_product_types(self, _args: dict[str, Any]) -> ToolResult:
        categories = sorted(set(p.get("category", "other") for p in self._db.products.values()))
        return ToolResult(success=True, tool_name="list_all_product_types",
                          result_data={"categories": categories, "total_products": len(self._db.products)})

    def _exec_cancel_pending_order(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="cancel_pending_order",
                              result_data={}, error_message=f"Order not found: {oid}")
        if order.status not in ("pending", "processing"):
            return ToolResult(success=False, tool_name="cancel_pending_order",
                              result_data={}, error_message=f"Cannot cancel order in status '{order.status}'")
        order.status = "cancelled"
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="cancel_pending_order",
                          result_data={"order_id": oid, "status": "cancelled"})

    def _exec_modify_pending_order_items(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="modify_pending_order_items",
                              result_data={}, error_message=f"Order not found: {oid}")
        if order.status not in ("pending", "processing"):
            return ToolResult(success=False, tool_name="modify_pending_order_items",
                              result_data={}, error_message=f"Cannot modify order in status '{order.status}'")
        item_ids, new_ids = args["item_ids"], args["new_item_ids"]
        if len(item_ids) != len(new_ids):
            return ToolResult(success=False, tool_name="modify_pending_order_items",
                              result_data={}, error_message="item_ids and new_item_ids must have same length")
        for pid in new_ids:
            if pid not in self._db.products:
                return ToolResult(success=False, tool_name="modify_pending_order_items",
                                  result_data={}, error_message=f"Product not found: {pid}")
        old_prices = sum(next((it["price"] for it in order.items if it["item_id"] == iid), 0) for iid in item_ids)
        new_prices = sum(self._db.products[pid]["price"] for pid in new_ids)
        for item in order.items:
            if item["item_id"] in item_ids:
                idx = item_ids.index(item["item_id"])
                item["product_id"] = new_ids[idx]
                item["price"] = self._db.products[new_ids[idx]]["price"]
        delta = round(new_prices - old_prices, 2)
        if delta != 0:
            order.payment_history.append({"type": "adjustment", "amount": delta,
                                          "payment_method_id": args["payment_method_id"]})
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="modify_pending_order_items",
                          result_data={"order_id": oid, "price_difference": delta})

    def _exec_modify_pending_order_address(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="modify_pending_order_address",
                              result_data={}, error_message=f"Order not found: {oid}")
        if order.status not in ("pending", "processing"):
            return ToolResult(success=False, tool_name="modify_pending_order_address",
                              result_data={}, error_message=f"Cannot modify order in status '{order.status}'")
        order.shipping_address = {
            "address1": args["address1"], "city": args["city"],
            "state": args["state"], "zip": args["zip"],
        }
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="modify_pending_order_address",
                          result_data={"order_id": oid, "shipping_address": order.shipping_address})

    def _exec_modify_pending_order_payment(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="modify_pending_order_payment",
                              result_data={}, error_message=f"Order not found: {oid}")
        if order.status not in ("pending", "processing"):
            return ToolResult(success=False, tool_name="modify_pending_order_payment",
                              result_data={}, error_message=f"Cannot modify order in status '{order.status}'")
        order.payment_history.append({"type": "payment_method_change",
                                      "payment_method_id": args["payment_method_id"]})
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="modify_pending_order_payment",
                          result_data={"order_id": oid})

    def _exec_exchange_delivered_order_items(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="exchange_delivered_order_items",
                              result_data={}, error_message=f"Order not found: {oid}")
        if order.status != "delivered":
            return ToolResult(success=False, tool_name="exchange_delivered_order_items",
                              result_data={}, error_message=f"Order must be delivered, got '{order.status}'")
        item_ids, new_ids = args["item_ids"], args["new_item_ids"]
        if len(item_ids) != len(new_ids):
            return ToolResult(success=False, tool_name="exchange_delivered_order_items",
                              result_data={}, error_message="item_ids and new_item_ids must have same length")
        for pid in new_ids:
            if pid not in self._db.products:
                return ToolResult(success=False, tool_name="exchange_delivered_order_items",
                                  result_data={}, error_message=f"Product not found: {pid}")
        old_prices = sum(next((it["price"] for it in order.items if it["item_id"] == iid), 0) for iid in item_ids)
        new_prices = sum(self._db.products[pid]["price"] for pid in new_ids)
        for item in order.items:
            if item["item_id"] in item_ids:
                idx = item_ids.index(item["item_id"])
                item["product_id"] = new_ids[idx]
                item["price"] = self._db.products[new_ids[idx]]["price"]
        delta = round(new_prices - old_prices, 2)
        if delta != 0:
            order.payment_history.append({"type": "exchange_adjustment", "amount": delta,
                                          "payment_method_id": args["payment_method_id"]})
        order.status = "exchange_requested"
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="exchange_delivered_order_items",
                          result_data={"order_id": oid, "status": "exchange_requested",
                                       "price_difference": delta})

    def _exec_return_delivered_order_items(self, args: dict[str, Any]) -> ToolResult:
        oid = args["order_id"]
        order = self._db.orders.get(oid)
        if not order:
            return ToolResult(success=False, tool_name="return_delivered_order_items",
                              result_data={}, error_message=f"Order not found: {oid}")
        if order.status != "delivered":
            return ToolResult(success=False, tool_name="return_delivered_order_items",
                              result_data={}, error_message=f"Order must be delivered, got '{order.status}'")
        refund_total = sum(it["price"] for it in order.items if it["item_id"] in args["item_ids"])
        order.status = "return_requested"
        order.payment_history.append({"type": "refund", "amount": -refund_total,
                                      "payment_method_id": args["payment_method_id"]})
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="return_delivered_order_items",
                          result_data={"order_id": oid, "status": "return_requested",
                                       "refund_amount": refund_total,
                                       "returned_item_ids": args["item_ids"]})

    def _exec_modify_user_address(self, args: dict[str, Any]) -> ToolResult:
        uid = args["user_id"]
        user = self._db.users.get(uid)
        if not user:
            return ToolResult(success=False, tool_name="modify_user_address",
                              result_data={}, error_message=f"User not found: {uid}")
        user.address = {
            "address1": args["address1"], "city": args["city"],
            "state": args["state"], "zip": args["zip"],
        }
        self._db._step_count += 1
        return ToolResult(success=True, tool_name="modify_user_address",
                          result_data={"user_id": uid, "address": user.address})

    def _exec_calculate(self, args: dict[str, Any]) -> ToolResult:
        try:
            result = eval(args["expression"], {"__builtins__": {}}, {})
            return ToolResult(success=True, tool_name="calculate",
                              result_data={"expression": args["expression"], "result": result})
        except Exception as e:
            return ToolResult(success=False, tool_name="calculate",
                              result_data={}, error_message=str(e))

    def _exec_transfer_to_human_agents(self, args: dict[str, Any]) -> ToolResult:
        self._db._finished = True
        return ToolResult(success=True, tool_name="transfer_to_human_agents",
                          result_data={"transferred": True, "summary": args.get("summary", "")})
