import re
from functools import lru_cache
from typing import Type

import ollama
from pydantic import BaseModel, ValidationError


class LLMClient:
    def __init__(self, model: str = "qwen3.5:0.8b", max_retries: int = 3):
        self.model = model
        self.max_retries = max_retries

    def generate(self, prompt: str, schema: Type[BaseModel]) -> Type[BaseModel] | bool:
        # Append JSON format instructions to the prompt
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        for _ in range(self.max_retries):
            # Send the prompt to the local Ollama model
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema(),
                think=False,
                options={"temperature": 0},
            )

            # Extract the raw JSON object from the response text
            try:
                clean = self._extract_json(response.message.content)
            except ValueError:
                print("Retrying due to A")
                continue

            # Try to parse the JSON into the target Pydantic model
            try:
                return schema.model_validate_json(clean)
            except ValidationError:
                print("Retrying due to B")
                continue

        return False

    @staticmethod
    def _extract_json(text: str) -> str:
        # Use regex to find the first JSON object in the text (handles markdown code blocks etc.)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return match.group(0)
        raise ValueError("No JSON found")

    @staticmethod
    @lru_cache()  # TODO: Potentially remove?
    def _get_schema_as_string(schema: Type[BaseModel]) -> str:
        # Build a human-readable field:type string from the schema to include in the prompt
        res = []
        for field, info in schema.model_json_schema()["properties"].items():
            res.append(f'"{field}": "{info["type"]}"')
        return "{ " + ", ".join(res) + " }"
