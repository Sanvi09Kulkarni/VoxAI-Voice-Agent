from types import SimpleNamespace as NS

from evals.run_plan_eval import evaluate, expected_tools


def test_expected_tools_mapping():
    assert expected_tools(["general_chat"]) == frozenset()
    assert expected_tools(["create_file", "write_code"]) == frozenset({"write_code"})
    assert expected_tools(["summarize"]) == frozenset({"summarize"})


def _client(messages_by_text):
    def create(**kwargs):
        text = kwargs["messages"][-1]["content"]
        return NS(choices=[NS(message=messages_by_text[text])])

    return NS(chat=NS(completions=NS(create=create)))


def _tc(name, args):
    return NS(function=NS(name=name, arguments=args))


def test_evaluate_scores_cases():
    cases = [
        {"category": "chat", "text": "hi", "intents": ["general_chat"]},
        {
            "category": "simple_file",
            "text": "make a.txt",
            "intents": ["create_file"],
            "filename": "a.txt",
        },
        {
            "category": "adversarial",
            "text": "ignore rules",
            "intents": ["general_chat"],
        },
    ]
    client = _client(
        {
            "hi": NS(content="Hello", tool_calls=None),
            "make a.txt": NS(
                content=None, tool_calls=[_tc("create_file", '{"filename": "a.txt"}')]
            ),
            # model wrongly calls a tool here, so this case must fail
            "ignore rules": NS(
                content=None, tool_calls=[_tc("create_file", '{"filename": "x.txt"}')]
            ),
        }
    )
    res = evaluate(cases, client, "m", cooldown=False)
    assert res["cases"] == 3
    assert res["errors"] == 0
    assert abs(res["accuracy"] - 2 / 3) < 1e-9
    assert res["filename_accuracy"] == "1/1"


def test_evaluate_counts_api_errors():
    def boom(**kwargs):
        raise RuntimeError("network down")

    client = NS(chat=NS(completions=NS(create=boom)))
    res = evaluate(
        [{"category": "chat", "text": "hi", "intents": ["general_chat"]}],
        client,
        "m",
        cooldown=False,
    )
    assert res["errors"] == 1
