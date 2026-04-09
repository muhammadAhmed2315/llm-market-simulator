from typing import Type

import ollama
from pydantic import BaseModel, ValidationError

from llms.BaseLLMClient import BaseLLMClient


class OllamaLLMClient(BaseLLMClient):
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
                print(f"Retrying {i}/{self.max_retries}")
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

        return False
