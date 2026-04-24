import re
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Literal, Type

from pydantic import BaseModel


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(
        self, prompt: str, schema: Type[BaseModel]
    ) -> BaseModel | Literal[False]:
        """
        Generate a structured response from the LLM and validate it against `schema`.

        Returns a populated `schema` instance on success. Returns `False` if the
        backend exhausted its retries or the response could not be parsed/validated;
        callers (e.g. LLMFundamentalAgent.decide) treat that as an abstention rather
        than a placed order.
        """
        ...

    @staticmethod
    def _extract_json(text: str) -> str:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return match.group(0)
        raise ValueError("No JSON found")

    @staticmethod
    @lru_cache()
    def _get_schema_as_string(schema: Type[BaseModel]) -> str:
        res = []
        for field, info in schema.model_json_schema()["properties"].items():
            if "enum" in info:
                literal_values = " | ".join(f'"{v}"' for v in info["enum"])
                res.append(f'"{field}": {literal_values}')
            elif "const" in info:
                res.append(f'"{field}": "{info["const"]}"')
            elif "anyOf" in info:
                types = [f'"{v["type"]}"' for v in info["anyOf"]]
                res.append(f'"{field}": {" | ".join(types)}')
            else:
                res.append(f'"{field}": "{info["type"]}"')
        return "{ " + ", ".join(res) + " }"
