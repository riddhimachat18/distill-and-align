"""Deterministic mock tools, Pydantic argument models and JSON schemas.

Tool split (the generalisation test):
  SEEN_TOOLS    - appear in training data
  HELDOUT_TOOLS - never appear in training; only in `test_heldout_tools`
Every tool returns a dict with a primary field "value" used by the answer-consistency check.
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError

CITIES = ["Paris", "London", "Tokyo", "Delhi", "New York", "Sydney", "Berlin", "Cairo"]
SYMBOLS = ["AAPL", "MSFT", "GOOG", "TSLA", "AMZN", "NVDA"]
LENGTH = {"km": 1000.0, "m": 1.0, "mi": 1609.344, "ft": 0.3048}
MASS = {"kg": 1000.0, "g": 1.0, "lb": 453.59237, "oz": 28.349523125}
UNITS = list(LENGTH) + list(MASS) + ["c", "f"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        l, r = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(r) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](l, r)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


class CalculatorArgs(Strict):
    expression: str = Field(description="Arithmetic expression using + - * / ** % and parentheses, e.g. '(12+8)*3'")


def calculator(a: CalculatorArgs) -> dict:
    v = _eval(ast.parse(a.expression.strip(), mode="eval").body)
    return {"value": round(float(v), 6)}


# ----------------------------------------------------------------------------- unit_convert
class UnitConvertArgs(Strict):
    value: float
    from_unit: Literal[tuple(UNITS)]  # type: ignore[valid-type]
    to_unit: Literal[tuple(UNITS)]  # type: ignore[valid-type]


def unit_convert(a: UnitConvertArgs) -> dict:
    f, t, v = a.from_unit, a.to_unit, a.value
    if f in ("c", "f") and t in ("c", "f"):
        out = v if f == t else (v * 9 / 5 + 32 if f == "c" else (v - 32) * 5 / 9)
    else:
        for table in (LENGTH, MASS):
            if f in table and t in table:
                out = v * table[f] / table[t]
                break
        else:
            raise ValueError("incompatible units")
    return {"value": round(out, 4), "unit": t}


# ----------------------------------------------------------------------------- get_weather
WEATHER = {
    "Paris": (18, "cloudy"), "London": (14, "rainy"), "Tokyo": (24, "sunny"), "Delhi": (33, "hazy"),
    "New York": (20, "windy"), "Sydney": (22, "sunny"), "Berlin": (12, "overcast"), "Cairo": (35, "sunny"),
}


class WeatherArgs(Strict):
    city: Literal[tuple(CITIES)]  # type: ignore[valid-type]
    unit: Literal["c", "f"] = "c"


def get_weather(a: WeatherArgs) -> dict:
    t, cond = WEATHER[a.city]
    if a.unit == "f":
        t = round(t * 9 / 5 + 32, 1)
    return {"value": t, "unit": a.unit, "condition": cond, "city": a.city}


# ----------------------------------------------------------------------------- search_docs
DOCS = [
    ("Refund Policy", "Customers may request a refund within 30 days of purchase with a receipt."),
    ("Shipping Times", "Standard shipping takes 5 to 7 business days; express shipping takes 2 days."),
    ("Password Reset", "To reset your password open Settings, choose Security, and click Reset Password."),
    ("Warranty Terms", "All devices include a 12 month limited warranty covering manufacturing defects."),
    ("Data Privacy", "We never sell personal data and you may request deletion of your data at any time."),
    ("Office Hours", "Support is available Monday to Friday from 9am to 6pm India Standard Time."),
    ("Mobile App", "The mobile app supports offline mode and syncs automatically when online."),
    ("Subscription Plans", "The Pro plan costs 12 dollars a month and the Team plan costs 30 dollars a month."),
]


class SearchDocsArgs(Strict):
    query: str = Field(description="Keywords to look for in the help documentation")
    top_k: int = Field(default=1, ge=1, le=3)


def search_docs(a: SearchDocsArgs) -> dict:
    q = set(re.findall(r"[a-z0-9]+", a.query.lower()))
    scored = []
    for title, body in DOCS:
        words = set(re.findall(r"[a-z0-9]+", (title + " " + body).lower()))
        scored.append((len(q & words), title, body))
    scored.sort(key=lambda x: (-x[0], x[1]))
    hits = [{"title": t, "text": b} for s, t, b in scored[: a.top_k] if s > 0]
    return {"value": hits[0]["title"] if hits else "no results", "results": hits}


# ----------------------------------------------------------------------------- create_event
class CreateEventArgs(Strict):
    title: str
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")
    time: str = Field(pattern=r"^\d{2}:\d{2}$", description="24h HH:MM")
    duration_minutes: int = Field(default=60, ge=5, le=600)


def create_event(a: CreateEventArgs) -> dict:
    eid = "EVT-" + hashlib.md5(f"{a.title}{a.date}{a.time}".encode()).hexdigest()[:6].upper()
    return {"value": eid, "title": a.title, "date": a.date, "time": a.time, "duration_minutes": a.duration_minutes}


# ----------------------------------------------------------------------------- get_stock_price
STOCKS = {"AAPL": 187.25, "MSFT": 412.8, "GOOG": 141.5, "TSLA": 242.1, "AMZN": 178.35, "NVDA": 925.6}


class StockArgs(Strict):
    symbol: Literal[tuple(SYMBOLS)]  # type: ignore[valid-type]


def get_stock_price(a: StockArgs) -> dict:
    return {"value": STOCKS[a.symbol], "symbol": a.symbol, "currency": "USD"}


# ----------------------------------------------------------------------------- todo_add
class TodoArgs(Strict):
    task: str
    priority: Literal["low", "medium", "high"] = "medium"


def todo_add(a: TodoArgs) -> dict:
    tid = "TODO-" + hashlib.md5(a.task.encode()).hexdigest()[:4].upper()
    return {"value": tid, "task": a.task, "priority": a.priority}


# ----------------------------------------------------------------------------- HELD-OUT: translate_word
WORDS = {
    "hello": {"es": "hola", "fr": "bonjour", "de": "hallo"},
    "thank you": {"es": "gracias", "fr": "merci", "de": "danke"},
    "water": {"es": "agua", "fr": "eau", "de": "wasser"},
    "friend": {"es": "amigo", "fr": "ami", "de": "freund"},
    "book": {"es": "libro", "fr": "livre", "de": "buch"},
    "house": {"es": "casa", "fr": "maison", "de": "haus"},
}


class TranslateArgs(Strict):
    word: Literal[tuple(WORDS)]  # type: ignore[valid-type]
    target_lang: Literal["es", "fr", "de"]


def translate_word(a: TranslateArgs) -> dict:
    return {"value": WORDS[a.word][a.target_lang], "lang": a.target_lang}


# ----------------------------------------------------------------------------- HELD-OUT: currency_convert
RATES_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012, "JPY": 0.0067}


class CurrencyArgs(Strict):
    amount: float
    from_currency: Literal[tuple(RATES_TO_USD)]  # type: ignore[valid-type]
    to_currency: Literal[tuple(RATES_TO_USD)]  # type: ignore[valid-type]


def currency_convert(a: CurrencyArgs) -> dict:
    out = a.amount * RATES_TO_USD[a.from_currency] / RATES_TO_USD[a.to_currency]
    return {"value": round(out, 2), "currency": a.to_currency}


# ----------------------------------------------------------------------------- HELD-OUT: get_time
UTC_OFFSET = {"Paris": 1, "London": 0, "Tokyo": 9, "Delhi": 5.5, "New York": -5, "Sydney": 10, "Berlin": 1, "Cairo": 2}


class TimeArgs(Strict):
    city: Literal[tuple(CITIES)]  # type: ignore[valid-type]


def get_time(a: TimeArgs) -> dict:
    """The mock clock is fixed at 12:00 UTC so results are deterministic."""
    mins = int(12 * 60 + UTC_OFFSET[a.city] * 60) % (24 * 60)
    return {"value": f"{mins // 60:02d}:{mins % 60:02d}", "city": a.city}


# ----------------------------------------------------------------------------- registry
@dataclass
class Tool:
    name: str
    description: str
    Args: Type[BaseModel]
    fn: Callable[[Any], dict]


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("calculator", "Evaluate an arithmetic expression.", CalculatorArgs, calculator),
        Tool("unit_convert", "Convert a value between length, mass or temperature units.", UnitConvertArgs, unit_convert),
        Tool("get_weather", "Get the current weather for a city.", WeatherArgs, get_weather),
        Tool("search_docs", "Search the help documentation and return matching articles.", SearchDocsArgs, search_docs),
        Tool("create_event", "Create a calendar event.", CreateEventArgs, create_event),
        Tool("get_stock_price", "Get the latest price of a stock by ticker symbol.", StockArgs, get_stock_price),
        Tool("todo_add", "Add a task to the user's to-do list.", TodoArgs, todo_add),
        Tool("translate_word", "Translate a single common word or phrase into another language.", TranslateArgs, translate_word),
        Tool("currency_convert", "Convert an amount of money between currencies.", CurrencyArgs, currency_convert),
        Tool("get_time", "Get the current local time in a city.", TimeArgs, get_time),
    ]
}
SEEN_TOOLS = ["calculator", "unit_convert", "get_weather", "search_docs", "create_event", "get_stock_price", "todo_add"]
HELDOUT_TOOLS = ["translate_word", "currency_convert", "get_time"]
assert set(SEEN_TOOLS) | set(HELDOUT_TOOLS) == set(TOOLS)


def _strip_titles(o):
    if isinstance(o, dict):
        return {k: _strip_titles(v) for k, v in o.items() if k != "title"}
    if isinstance(o, list):
        return [_strip_titles(x) for x in o]
    return o


def tool_schema(name: str) -> dict:
    t = TOOLS[name]
    return {
        "type": "function",
        "function": {"name": t.name, "description": t.description, "parameters": _strip_titles(t.Args.model_json_schema())},
    }


def get_schemas(names: list[str]) -> list[dict]:
    return [tool_schema(n) for n in names]


def describe_tool(name: str) -> str:
    """Short human-readable description used when asking the teacher to write user requests."""
    t = TOOLS[name]
    props = t.Args.model_json_schema().get("properties", {})
    parts = []
    for k, v in props.items():
        d = v.get("type", "any")
        if "enum" in v:
            d = "one of " + ", ".join(map(str, v["enum"]))
        if "pattern" in v:
            d += f" ({v.get('description', '')})"
        parts.append(f"{k}: {d}")
    return f"{t.name} - {t.description} Arguments: " + "; ".join(parts)


def validate_call(call: dict) -> tuple[bool, str]:
    """Return (ok, error_kind). error_kind in {'unknown_tool', 'bad_args', ''}."""
    name = call.get("name")
    if name not in TOOLS:
        return False, "unknown_tool"
    try:
        TOOLS[name].Args.model_validate(call.get("arguments", {}))
    except ValidationError:
        return False, "bad_args"
    return True, ""


def execute(call: dict) -> tuple[bool, dict]:
    """Validate and run a call. Returns (ok, result_dict). On failure result has an 'error' key."""
    ok, kind = validate_call(call)
    if not ok:
        if kind == "unknown_tool":
            return False, {"error": f"unknown tool '{call.get('name')}'", "available": list(TOOLS)}
        try:
            TOOLS[call["name"]].Args.model_validate(call.get("arguments", {}))
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            return False, {"error": f"invalid arguments: {msgs}"}
    tool = TOOLS[call["name"]]
    try:
        return True, tool.fn(tool.Args.model_validate(call["arguments"]))
    except Exception as e:  # tool-level failure (e.g. bad expression)
        return False, {"error": f"tool failed: {e}"}


def result_to_message(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)
