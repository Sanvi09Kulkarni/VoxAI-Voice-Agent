"""
Fake LLM client for load tests: same interface as the Groq client, fixed latency,
no API calls. Enable with VOX_MOCK_LLM=1 (see api/main.py).
"""

import json
import time
from types import SimpleNamespace as NS


def make_mock_client(latency_secs: float = 0.6):
    def create(**kwargs):
        time.sleep(latency_secs)
        text = kwargs["messages"][-1]["content"].lower()
        if "file" in text:
            call = NS(
                function=NS(
                    name="create_file",
                    arguments=json.dumps({"filename": "load_test.txt"}),
                )
            )
            return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))])
        return NS(
            choices=[
                NS(message=NS(content="Hello from the mock model.", tool_calls=None))
            ]
        )

    return NS(chat=NS(completions=NS(create=create)))
