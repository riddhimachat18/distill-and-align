import json

from src.common import format_tool_call
from src.rewards import reward_args, reward_efficiency, reward_format, reward_tool

GOLD = json.dumps([{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}])
GOOD = format_tool_call("get_weather", {"city": "Paris"})


def test_good():
    c = [GOOD]
    assert reward_format(c) == [1.0]
    assert reward_tool(c, [GOLD]) == [1.0]
    assert reward_args(c, [GOLD]) == [1.0]
    assert reward_efficiency(c, [GOLD]) == [0.0]


def test_malformed_and_wrong_tool():
    bad = "<tool_call>{oops</tool_call>"
    assert reward_format([bad]) == [0.0] and reward_tool([bad], [GOLD]) == [0.0]
    wrong = format_tool_call("get_time", {"city": "Paris"})
    assert reward_tool([wrong], [GOLD]) == [0.0]


def test_partial_args_dense():
    half = format_tool_call("get_weather", {"city": "London"})  # city wrong, unit default 'c' matches -> 0.5
    assert reward_args([half], [GOLD]) == [0.5]


def test_no_call_expected_blocks_minimal_call_hack():
    assert reward_tool([GOOD], ["[]"]) == [0.0]
    assert reward_tool(["Which city?"], ["[]"]) == [1.0]
    assert reward_args([GOOD], ["[]"]) == [0.0]


def test_efficiency_penalises_extra_calls_and_length():
    two = GOOD + "\n" + GOOD
    assert reward_efficiency([two], [GOLD]) == [-0.1]
    assert reward_efficiency(["x" * 800], ["[]"]) == [-0.2]
