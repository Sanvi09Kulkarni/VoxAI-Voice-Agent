from typing import Optional
from pydantic import BaseModel, Field

NAME_PATTERN = r"^[\w\-. ]{1,64}$"


class CreateFileArgs(BaseModel):
    filename: str = Field(
        pattern=NAME_PATTERN, description="File name only, no folders"
    )


class WriteCodeArgs(BaseModel):
    description: str = Field(min_length=3, max_length=500)
    language: str = Field(default="python", max_length=20)
    filename: Optional[str] = Field(default=None, pattern=NAME_PATTERN)


class SummarizeArgs(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class Tool:
    def __init__(self, name, description, args_model, risky, uses_llm=False):
        self.name = name
        self.description = description
        self.args_model = args_model
        self.risky = risky
        self.uses_llm = uses_llm  # True = the tool itself makes another LLM call


TOOLS = {
    "create_file": Tool(
        "create_file", "Create an empty file in the output folder", CreateFileArgs, True
    ),
    "write_code": Tool(
        "write_code",
        "Write code and save it to a file in the output folder",
        WriteCodeArgs,
        True,
        uses_llm=True,
    ),
    "summarize": Tool(
        "summarize",
        "Summarize a piece of text in a few bullet points",
        SummarizeArgs,
        False,
        uses_llm=True,
    ),
}


def tool_specs():
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.args_model.model_json_schema(),
            },
        }
        for t in TOOLS.values()
    ]


def validate_call(name, raw_args):
    tool = TOOLS.get(name)
    if tool is None:
        raise ValueError(f"Unknown tool: {name}")
    return tool, tool.args_model(**raw_args)
