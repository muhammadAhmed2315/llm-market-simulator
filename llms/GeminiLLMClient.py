import logging
import os
import random
import time
import threading
from typing import Literal, Type

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from llms.BaseLLMClient import BaseLLMClient

load_dotenv()

logger = logging.getLogger(__name__)

# One genai.Client per worker thread to avoid sharing client state across threads.
thread_local = threading.local()

# Seconds to wait for one API reply before the attempt counts as failed and is retried.
REQUEST_TIMEOUT_SECONDS = 60

# Retry jitter uses its own generator so a failed API call doesn't consume numbers
# from the simulation's seeded `random` stream.
_jitter_rng = random.Random()


class GeminiLLMClient(BaseLLMClient):
    def __init__(
        self,
        model: str = "gemini-3.1-flash-lite-preview",
        max_retries: int = 5,
    ):
        self.model = model
        self.max_retries = max_retries
        # Fail when the client is built, with a clear message, rather than with a
        # KeyError inside the first API call mid-run.
        self._project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not self._project:
            raise RuntimeError(
                "GOOGLE_CLOUD_PROJECT is not set. Copy .env.example to .env and set it, "
                "or export it in the environment."
            )
        self._location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

    def _get_client(self) -> genai.Client:
        # Check if the current thread already has an initialised client
        if not hasattr(thread_local, "client"):
            thread_local.client = genai.Client(
                vertexai=True,
                project=self._project,
                location=self._location,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
            )
        return thread_local.client

    def generate(
        self, prompt: str, schema: Type[BaseModel]
    ) -> BaseModel | Literal[False]:
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        # Get the dedicated client for this specific thread
        client = self._get_client()

        response = None
        for i in range(self.max_retries):
            if i > 0:
                logger.warning("Retrying (%d/%d)", i, self.max_retries)

            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.8,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )

                break

            except Exception as e:
                logger.warning("API request failed: %s", e)
                # Back off before the next attempt (not after the last one). The jitter
                # stops the agent threads retrying in lockstep.
                if i < self.max_retries - 1:
                    time.sleep((2**i) + _jitter_rng.uniform(0, 1))
                continue

        if response is None:
            return False

        # Empty text is treated as missing JSON and reported as False.
        try:
            clean = self._extract_json(response.text or "")
        except ValueError:
            logger.warning("Failed to extract JSON. Raw text: %r", response.text)
            return False

        try:
            return schema.model_validate_json(clean)
        except ValidationError as e:
            logger.warning("Reply failed schema validation: %s", e)
            return False
