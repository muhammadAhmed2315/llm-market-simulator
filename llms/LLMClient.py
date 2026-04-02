import re
from functools import lru_cache
from typing import Literal, Type

import ollama
from pydantic import BaseModel, ValidationError


class LLMClient:
    def __init__(self, model: str = "qwen3.5:2b", max_retries: int = 3):
        self.model = model
        self.max_retries = max_retries
        # Comment the next line out in the future
        # self._client = ollama.Client(host="http://localhost:11430")

    def generate(self, prompt: str, schema: Type[BaseModel]) -> Type[BaseModel] | bool:
        # Append JSON format instructions to the prompt
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        for i in range(self.max_retries):
            if i > 0:
                print("Retrying")
            # Send the prompt to the local Ollama model
            response = ollama.chat(
                # response = self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema(),
                think=False,
                options={"temperature": 0.8},  # VERY IMPORTANT
            )

            # Extract the raw JSON object from the response text
            try:
                clean = self._extract_json(response.message.content)
            except ValueError:
                continue

            # Try to parse the JSON into the target Pydantic model
            try:
                return schema.model_validate_json(clean)
            except ValidationError:
                continue

        print(response.message.content)

        return False

    @staticmethod
    def _extract_json(text: str) -> str:
        # Use regex to find the first JSON object in the text (handles markdown code blocks etc.)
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
                # Literal with multiple values -> enum list
                literal_values = " | ".join(f'"{v}"' for v in info["enum"])
                res.append(f'"{field}": {literal_values}')
            elif "const" in info:
                # Literal with a single value -> const
                res.append(f'"{field}": "{info["const"]}"')
            elif "anyOf" in info:
                types = [f'"{v["type"]}"' for v in info["anyOf"]]
                res.append(f'"{field}": {" | ".join(types)}')
            else:
                res.append(f'"{field}": "{info["type"]}"')
        return "{ " + ", ".join(res) + " }"
