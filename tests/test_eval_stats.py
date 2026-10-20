from src.eval import bootstrap_ci, classify_first_turn, mcnemar_exact, paired_bootstrap
from src.common import parse_output, format_tool_call


def test_mcnemar_and_bootstrap():
    a, b = [1] * 40 + [0] * 10, [0] * 10 + [1] * 40
    assert mcnemar_exact(a, b)["p"] < 0.001
    assert mcnemar_exact([1, 0] * 10, [1, 0] * 10)["p"] == 1.0
    m, lo, hi = bootstrap_ci([1] * 50 + [0] * 50)
    assert lo < 0.5 < hi


def test_failure_labels():
    gold = [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    av = ["get_weather", "get_time"]
    f = lambda t, g=gold: classify_first_turn(parse_output(t), g, av)
    assert f(format_tool_call("get_weather", {"city": "Paris"})) == "ok"
    assert f(format_tool_call("get_weather", {"city": "London"})) == "wrong_args"
    assert f(format_tool_call("get_time", {"city": "Paris"})) == "wrong_tool"
    assert f(format_tool_call("fly_to_moon", {})) == "hallucinated_tool"
    assert f(format_tool_call("get_weather", {"city": "Atlantis"})) == "bad_args"
    assert f("It is sunny") == "missed_call"
    assert f(format_tool_call("get_weather", {"city": "Paris"}), []) == "unneeded_call"
    assert f("<tool_call>{bad</tool_call>") == "malformed_json"
