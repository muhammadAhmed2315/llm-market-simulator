import os
import random
import time
import threading  # Added threading
from typing import Type

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from llms.BaseLLMClient import BaseLLMClient

load_dotenv()

# Create a thread-local storage object.
# Variables stored here are isolated to the specific thread accessing them.
thread_local = threading.local()


class GeminiLLMClient(BaseLLMClient):
    def __init__(
        self,
        model: str = "gemini-3.1-flash-lite-preview",
        max_retries: int = 5,
    ):
        self.model = model
        self.max_retries = max_retries

    def _get_client(self) -> genai.Client:
        # Check if the current thread already has an initialized client
        if not hasattr(thread_local, "client"):
            # Initialize exactly ONCE per thread
            thread_local.client = genai.Client(
                vertexai=True,
                project=os.environ["GOOGLE_CLOUD_PROJECT"],
                location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
            )
        return thread_local.client

    def generate(self, prompt: str, schema: Type[BaseModel]) -> Type[BaseModel] | bool:
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        # Get the dedicated client for this specific thread
        client = self._get_client()

        response = None
        for i in range(self.max_retries):
            if i > 0:
                print(f"Retrying ({i}/{self.max_retries})")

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

                # If successful, break out of the retry loop
                break

            except Exception as e:
                print(f"API request failed: {e}")
                # Keep the jitter, it prevents the 4 threads from syncing up
                time.sleep((2**i) + random.uniform(0, 1))
                continue

        # If we exhausted retries and still have no response
        if response is None:
            return False

        # Extract the raw JSON object from the response text
        try:
            clean = self._extract_json(response.text)
        except (ValueError, AttributeError):
            if response is not None:
                print(f"Failed to extract JSON. Raw text: {response.text}")
            return False

        # Try to parse the JSON into the target Pydantic model
        try:
            return schema.model_validate_json(clean)
        except ValidationError as e:
            print(f"Validation Error: {e}")
            return False
