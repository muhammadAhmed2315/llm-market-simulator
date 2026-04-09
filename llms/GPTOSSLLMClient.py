import os
import time
from typing import Type

import google.auth
import google.auth.transport.requests
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from llms.BaseLLMClient import BaseLLMClient

load_dotenv()


class GPTOSSLLMClient(BaseLLMClient):
    def __init__(
        self,
        model: str = "openai/gpt-oss-20b-maas",
        max_retries: int = 5,
    ):
        self.model = model
        self.max_retries = max_retries
        self._project_id = os.environ["GOOGLE_CLOUD_PROJECT"]
        self._endpoint = "https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi/chat/completions"
        self._credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        self._auth_request = google.auth.transport.requests.Request()
        self._http_client = requests.Session()
        adapter = requests.adapters.HTTPAdapter(max_retries=self.max_retries)
        self._http_client.mount("https://", adapter)

    def _get_access_token(self) -> str:
        self._credentials.refresh(self._auth_request)
        return self._credentials.token

    def generate(self, prompt: str, schema: Type[BaseModel]) -> Type[BaseModel] | bool:
        prompt += f" Return ONLY a valid JSON in the format: {self._get_schema_as_string(schema)}"

        url = self._endpoint.format(project=self._project_id)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8,
        }

        response = None
        for i in range(self.max_retries):
            if i > 0:
                print("Retrying")

            try:
                token = self._get_access_token()
                response = self._http_client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=60.0,
                )
                response.raise_for_status()
                response_text = response.json()["choices"][0]["message"]["content"]
            except Exception as e:
                print(f"API request failed: {e}")
                time.sleep(4 ** (i + 1))
                continue

            try:
                clean = self._extract_json(response_text)
            except (ValueError, AttributeError):
                continue

            try:
                return schema.model_validate_json(clean)
            except ValidationError:
                continue

        if response is not None:
            try:
                print(response.json()["choices"][0]["message"]["content"])
            except Exception:
                print(response.text)

        return False
