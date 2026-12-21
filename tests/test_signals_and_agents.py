import random
import statistics

from src.agents.llm_agent import LLMAgent, build_user_prompt, parse_response
from src.agents.base import MarketView
from src.llm.cache import ResponseCache
from src.llm.providers import LLMClient, ModelSpec
from src.scenarios import get_scenario
from src.signals import Signal, draw_signals, pooled_posterior
from src.simulate import MarketConfig, run_market


def test_posterior_rule_of_succession():
    assert Signal(10, 3).posterior_mean == 4 / 12
    assert pooled_posterior([Signal(10, 3), Signal(10, 5)]) == 9 / 22


def test_signals_unbiased_on_average():
    r = random.Random(0)
    sig = draw_signals(0.2, 2000, 20, r)
    assert abs(statistics.mean(s.yes_reports / s.n_reports for s in sig) - 0.2) < 0.01


def test_parse_response_handles_fences_and_extra_text():
    assert parse_response('```json\n{"action": "hold"}\n```') == {"action": "hold"}
    assert parse_response('Sure! {"action": "buy_yes", "price_cents": 40} done') == {"action": "buy_yes", "price_cents": 40}
    assert parse_response("not json") is None


def _mock_client(tmp_path):
    return LLMClient(ModelSpec("mock", "mock", "mock"), ResponseCache(tmp_path / "c.sqlite"))


def test_llm_agent_repairs_bad_orders(tmp_path):
    client = _mock_client(tmp_path)
    agent = LLMAgent("a0", client, "t")
    view = MarketView(get_scenario("shipment"), 0, 10, Signal(20, 4), 50, 0, 0, [], [])
    d = agent.decide(view)  # cash is only 50 cents, so quantity must be clamped
    assert d.parse_ok
    if d.order:
        assert d.order.quantity * d.order.price <= 50


def test_negative_frame_flips_reports_but_keeps_information(tmp_path):
    clients = {"mock": _mock_client(tmp_path)}
    base = dict(experiment="t", p_event=0.2, agents=["rational"] * 4, seed=7, n_rounds=3)
    pos = run_market(MarketConfig(frame="positive", **base), clients)
    neg = run_market(MarketConfig(frame="negative", **base), clients)
    for sp, sn in zip(pos["signals"], neg["signals"]):
        assert sp["yes_reports"] + sn["yes_reports"] == sp["n_reports"]
    assert pos["event_happened"] == neg["event_happened"]
    assert abs(pos["pooled_posterior_contract"] + neg["pooled_posterior_contract"] - 1) < 1e-9


def test_rational_market_tracks_posterior(tmp_path):
    """A crowd of rational agents should price near the pooled posterior."""
    clients = {"mock": _mock_client(tmp_path)}
    errors = []
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        for seed in range(5):
            rec = run_market(MarketConfig("t", p, ["rational"] * 6, seed), clients)
            if rec["summary"]["late_vwap"] is not None:
                errors.append(abs(rec["summary"]["late_vwap"] / 100 - rec["pooled_posterior_contract"]))
    assert len(errors) >= 20
    assert statistics.mean(errors) < 0.08


def test_prompt_contains_private_reports():
    view = MarketView(get_scenario("launch", "negative"), 2, 10, Signal(20, 6), 9000, 3, 1, [55, None], [4, 0])
    text = build_user_prompt(view, 20)
    assert "6 of the 20 reports" in text and "fail" in text and "Round 3 of 10" in text


def test_openai_rejected_setting_is_dropped_and_remembered(tmp_path, monkeypatch):
    """If a model refuses e.g. temperature, the call is retried without it."""
    import types

    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if "temperature" in kwargs:
                raise Exception("Unsupported parameter: 'temperature' is not supported with this model.")
            msg = types.SimpleNamespace(content='{"action": "hold"}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class FakeOpenAI:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    spec = ModelSpec("gpt", "openai", "gpt-test", temperature=0.5, reasoning_effort="none")
    client = LLMClient(spec, ResponseCache(tmp_path / "c.sqlite"))
    assert client.complete("sys", "user1") == '{"action": "hold"}'
    assert "temperature" in client.dropped_params
    assert calls[-1]["reasoning_effort"] == "none" and "max_completion_tokens" in calls[-1]
    client.complete("sys", "user2")
    assert "temperature" not in calls[-1]  # remembered, not retried


def test_anthropic_call_matches_installed_sdk(tmp_path, monkeypatch):
    """Every argument we send must exist in the installed Anthropic library."""
    import inspect
    import types

    import anthropic
    from anthropic.resources.messages import Messages

    accepted = set(inspect.signature(Messages.create).parameters)
    seen = {}

    class FakeMessages:
        def create(self, **kwargs):
            unknown = set(kwargs) - accepted
            if unknown:
                raise TypeError(f"Messages.create() got an unexpected keyword argument '{unknown.pop()}'")
            seen.update(kwargs)
            block = types.SimpleNamespace(type="text", text='{"action": "hold"}')
            return types.SimpleNamespace(content=[block])

    class FakeAnthropic:
        def __init__(self, **kw):
            self.messages = FakeMessages()

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    client = LLMClient(ModelSpec("claude", "anthropic", "claude-test", json_mode=False), ResponseCache(tmp_path / "c.sqlite"))
    assert client.complete("sys", "user") == '{"action": "hold"}'
    assert seen["system"] == "sys" and "temperature" not in seen


def test_sdk_client_is_created_once_and_reused(tmp_path, monkeypatch):
    """Regression test: a new client per call leaked connections and broke DNS after ~550 calls."""
    import types

    created = []

    class FakeOpenAI:
        def __init__(self, **kw):
            created.append(1)
            msg = types.SimpleNamespace(content='{"action": "hold"}')
            resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **k: resp))

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    client = LLMClient(ModelSpec("gpt", "openai", "gpt-test"), ResponseCache(tmp_path / "c.sqlite"))
    for i in range(20):
        client.complete("sys", f"user {i}")
    assert len(created) == 1
