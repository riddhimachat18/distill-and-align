import json

from src.common import canon_call, format_tool_call, parse_output, value_in_text
from src.tools import HELDOUT_TOOLS, SEEN_TOOLS, TOOLS, execute, get_schemas, validate_call


def test_split_disjoint():
    assert not set(SEEN_TOOLS) & set(HELDOUT_TOOLS)


def test_calculator_and_unit():
    assert execute({"name": "calculator", "arguments": {"expression": "(12+8)*3"}}) == (True, {"value": 60.0})
    ok, r = execute({"name": "unit_convert", "arguments": {"value": 10, "from_unit": "km", "to_unit": "mi"}})
    assert ok and abs(r["value"] - 6.2137) < 1e-3


def test_calculator_rejects_code():
    ok, r = execute({"name": "calculator", "arguments": {"expression": "__import__('os').system('ls')"}})
    assert not ok


def test_schema_validation_adversarial():
    assert validate_call({"name": "nope", "arguments": {}}) == (False, "unknown_tool")
    assert validate_call({"name": "get_weather", "arguments": {"city": "Atlantis"}}) == (False, "bad_args")
    assert validate_call({"name": "get_weather", "arguments": {"city": "Paris", "extra": 1}}) == (False, "bad_args")
    assert validate_call({"name": "create_event", "arguments": {"title": "x", "date": "tomorrow", "time": "10:00"}})[0] is False
    assert validate_call({"name": "get_weather", "arguments": {"city": "Paris"}}) == (True, "")


def test_all_tools_have_schemas_and_run_deterministically():
    assert len(get_schemas(list(TOOLS))) == len(TOOLS)
    c = {"name": "get_time", "arguments": {"city": "Tokyo"}}
    assert execute(c) == execute(c) == (True, {"value": "21:00", "city": "Tokyo"})


def test_parser():
    good = format_tool_call("get_weather", {"city": "Paris"})
    p = parse_output("Sure.\n" + good + "<|im_end|>")
    assert p["calls"] == [{"name": "get_weather", "arguments": {"city": "Paris"}}] and not p["errors"]
    assert parse_output("<tool_call>\n{not json}\n</tool_call>")["errors"]
    assert parse_output("<tool_call>\n{\"name\": \"x\"")["errors"]
    assert parse_output("hello there") == {"calls": [], "errors": [], "text": "hello there"}
    p = parse_output('<tool_call>{"name":"get_weather","arguments":"{\\"city\\": \\"Paris\\"}"}</tool_call>')
    assert p["calls"][0]["arguments"] == {"city": "Paris"}


def test_canon_fills_defaults_and_ignores_case():
    a = {"name": "get_weather", "arguments": {"city": "Paris"}}
    b = {"name": "get_weather", "arguments": {"city": " paris ", "unit": "c"}}
    assert canon_call(a) == canon_call(b)


def test_value_in_text():
    assert value_in_text(1234.5678, "It is about 1,234.57.")
    assert value_in_text("EVT-ABC123", "Created evt-abc123 for you")
    assert not value_in_text(60.0, "The answer is 61")
