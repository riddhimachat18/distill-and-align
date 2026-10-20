from src.common import format_tool_call
from src.agent import run_agent


def scripted(outputs):
    it = iter(outputs)
    return lambda messages, schemas: next(it)


def test_tool_round_trip():
    gen = scripted([format_tool_call("calculator", {"expression": "2+2"}), "The answer is 4."])
    st = run_agent(gen, "2+2?", ["calculator"])
    assert st["status"] == "ok" and st["final"] == "The answer is 4." and st["tool_log"][0]["result"]["value"] == 4.0


def test_repair_once_then_ok():
    gen = scripted([format_tool_call("get_weather", {"city": "Atlantis"}),
                    format_tool_call("get_weather", {"city": "Paris"}), "Paris is cloudy at 18."])
    st = run_agent(gen, "weather?", ["get_weather"])
    assert st["status"] == "ok" and st["retries"] == 1


def test_gives_up_after_retry():
    bad = format_tool_call("nope", {})
    st = run_agent(scripted([bad, bad]), "x", ["calculator"])
    assert st["status"] == "invalid"


def test_max_steps():
    call = format_tool_call("calculator", {"expression": "1+1"})
    st = run_agent(scripted([call] * 10), "x", ["calculator"], max_steps=2)
    assert st["status"] == "max_steps"
