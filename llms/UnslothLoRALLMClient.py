import copy
import json
import logging
import re
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Type

from pydantic import BaseModel, ValidationError

from llms.BaseLLMClient import BaseLLMClient

logger = logging.getLogger(__name__)


warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"transformers\.modeling_attn_mask_utils",
)


@dataclass
class _BatchRequest:
    prompt: str
    schema: Type[BaseModel]
    event: threading.Event
    result: BaseModel | bool | None = None


class UnslothLoRALLMClient(BaseLLMClient):
    """
    Local Unsloth-backed LoRA adapter client for the live LoRA pilot.

    `app.py` creates one client per `LLMFundamentalAgent`, so this class keeps the
    loaded model/tokenizer in a process-local class cache. Calls are dynamically
    batched across concurrent agent threads to avoid thousands of tiny GPU calls.
    """

    _cache_lock = threading.Lock()
    _generation_lock = threading.Lock()
    _cache: dict[str, tuple[Any, Any, str]] = {}
    _queue_lock = threading.Lock()
    _pending: list[_BatchRequest] = []
    _processor_scheduled = False

    # Generation and batching settings. One processor thread serves every client's
    # requests, so these are shared by all agents rather than set per client.
    MAX_NEW_TOKENS = 32
    MAX_SEQ_LENGTH = 1024
    MAX_BATCH_SIZE = 16
    BATCH_WAIT_SECONDS = 0.01

    def __init__(
        self, model: str = "lora/adapters/llama3_2_3b_exp1_rule_sft_1epoch"
    ):
        self.model = model

    @staticmethod
    def _resolve_model_path(model: str) -> str:
        path = Path(model)
        if path.exists():
            return str(path)
        project_path = Path(__file__).resolve().parents[1] / model
        if project_path.exists():
            return str(project_path)
        return model

    @classmethod
    def _load_model(cls, model: str, max_seq_length: int) -> tuple[Any, Any, str]:
        resolved_model = cls._resolve_model_path(model)
        cache_key = f"{resolved_model}|{max_seq_length}"

        with cls._cache_lock:
            if cache_key in cls._cache:
                return cls._cache[cache_key]

            # Import Unsloth before Transformers so its runtime patches apply.
            from unsloth import FastLanguageModel

            import torch

            loaded_model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=resolved_model,
                max_seq_length=max_seq_length,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(loaded_model)

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"

            device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._cache[cache_key] = (loaded_model, tokenizer, device)
            return cls._cache[cache_key]

    @staticmethod
    def _parse_action(text: str) -> str | None:
        cleaned = text.strip()
        if not cleaned:
            return None

        match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                payload = {}
            action = str(payload.get("action", "")).strip()
            if action:
                return action

        action_match = re.search(
            r"\b(MARKET_BUY|MARKET_SELL|LIMIT_BUY|LIMIT_SELL|ABSTAIN)\b",
            cleaned,
        )
        if action_match:
            return action_match.group(1)

        return None

    @classmethod
    def _validate_response(
        cls,
        schema: Type[BaseModel],
        response_text: str,
    ) -> BaseModel | Literal[False]:
        action = cls._parse_action(response_text)
        if action is None:
            logger.warning("Unsloth LoRA returned no action. Raw response: %r", response_text)
            return False

        try:
            return schema.model_validate({"action": action})
        except ValidationError as exc:
            logger.warning(
                "Unsloth LoRA returned invalid action %r. Raw response: %r. Error: %s",
                action,
                response_text,
                exc,
            )
            return False

    @classmethod
    def _process_batch(
        cls,
        requests: list[_BatchRequest],
        *,
        model_name: str,
    ) -> None:
        model, tokenizer, device = cls._load_model(model_name, cls.MAX_SEQ_LENGTH)

        chat_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": request.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for request in requests
        ]
        inputs = tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cls.MAX_SEQ_LENGTH,
            add_special_tokens=False,
        ).to(device)

        input_width = inputs["input_ids"].shape[1]

        import torch

        generation_config = copy.deepcopy(model.generation_config)
        # Transformers warns when both `max_new_tokens` and the model's
        # baked-in `max_length` are set. Use `max_length` directly here:
        # it is defined as prompt length + generated tokens.
        generation_config.max_length = input_width + cls.MAX_NEW_TOKENS
        generation_config.max_new_tokens = None
        generation_config.do_sample = False
        generation_config.pad_token_id = tokenizer.pad_token_id
        generation_config.eos_token_id = tokenizer.eos_token_id

        with cls._generation_lock, torch.inference_mode():
            generated = model.generate(
                **inputs,
                generation_config=generation_config,
            )

        response_texts = tokenizer.batch_decode(
            generated[:, input_width:],
            skip_special_tokens=True,
        )

        for request, response_text in zip(requests, response_texts):
            request.result = cls._validate_response(
                request.schema,
                response_text.strip(),
            )
            request.event.set()

    @classmethod
    def _batch_processor(
        cls,
        *,
        model_name: str,
    ) -> None:
        time.sleep(cls.BATCH_WAIT_SECONDS)

        while True:
            with cls._queue_lock:
                requests = cls._pending[: cls.MAX_BATCH_SIZE]
                del cls._pending[: cls.MAX_BATCH_SIZE]

                if not requests:
                    cls._processor_scheduled = False
                    return

            try:
                cls._process_batch(requests, model_name=model_name)
            except Exception as exc:
                logger.warning("Unsloth LoRA batch processing failed: %s", exc)
                for request in requests:
                    request.result = False
                    request.event.set()

    def generate(
        self, prompt: str, schema: Type[BaseModel]
    ) -> BaseModel | Literal[False]:
        cls = type(self)
        request = _BatchRequest(
            prompt=prompt,
            schema=schema,
            event=threading.Event(),
        )

        with cls._queue_lock:
            cls._pending.append(request)
            if not cls._processor_scheduled:
                cls._processor_scheduled = True
                processor = threading.Thread(
                    target=cls._batch_processor,
                    kwargs={"model_name": self.model},
                    daemon=True,
                )
                processor.start()

        request.event.wait()
        return request.result if request.result is not None else False
