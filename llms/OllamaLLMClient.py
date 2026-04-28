import logging
from typing import Literal, Type

import ollama
from pydantic import BaseModel, ValidationError

from llms.BaseLLMClient import BaseLLMClient

logger = logging.getLogger(__name__)


class OllamaLLMClient(BaseLLMClient):
    def __init__(
        self, model: str = "qwen3.5:2b", max_retries: int = 3, timeout: float = 300.0
    ):
        self.model = model
        self.max_retries = max_retries
        # Seconds to wait for one reply. Generous because the first call also loads
        # the model into memory, but finite so a stuck server can't hang the run.
        self._client = ollama.Client(timeout=timeout)

    def generate(
        self, prompt: str, schema: Type[BaseModel]
    ) -> BaseModel | Literal[False]:
        """
        Query the local Ollama model and validate its JSON reply against `schema`.

        Malformed or invalid replies are retried up to `max_retries` times before
        returning False. Connection errors and timeouts propagate so an Ollama
        outage fails the run rather than being mistaken for an abstention.
        """
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        for i in range(self.max_retries):
            if i > 0:
                logger.warning("Retrying (%d/%d)", i, self.max_retries)
            response = self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema(),
                think=False,
                # Match GeminiLLMClient's sampling temperature; changing this alters outputs.
                options={"temperature": 0.8},
            )

            # Empty content is treated as missing JSON and retried.
            try:
                clean = self._extract_json(response.message.content or "")
            except ValueError:
                continue

            try:
                return schema.model_validate_json(clean)
            except ValidationError:
                continue

        return False
