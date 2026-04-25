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
        Bad replies (empty, no JSON, or JSON that fails `schema`) are retried up to
        `max_retries` times, then reported as False. Connection errors and timeouts are
        not caught: they propagate and fail the run, so an Ollama outage can't be
        mistaken for the model choosing to abstain.
        """
        # Append JSON format instructions to the prompt
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        for i in range(self.max_retries):
            if i > 0:
                logger.warning("Retrying (%d/%d)", i, self.max_retries)
            # Send the prompt to the local Ollama model
            response = self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema(),
                think=False,
                options={"temperature": 0.8},  # VERY IMPORTANT
            )

            # Extract the raw JSON object from the response text (an empty reply has
            # no content, which is treated like a reply with no JSON in it)
            try:
                clean = self._extract_json(response.message.content or "")
            except ValueError:
                continue

            # Try to parse the JSON into the target Pydantic model
            try:
                return schema.model_validate_json(clean)
            except ValidationError:
                continue

        return False
