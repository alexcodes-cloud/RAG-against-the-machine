import torch
from typing import Any
from pathlib import Path


class Generator:
    """Wrapper around Qwen3-0.6B for answer generation
    """
    def __init__(self) -> None:
        """Initilise some empty values and the model name
        """
        self.tokenizer: Any = None
        self.model: Any = None
        self.MODEL_NAME = "Qwen/Qwen3-0.6B"

    def load(self) -> None:
        """Load the tokenizer and model weights if not already loaded
        """
        if self.model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print(f"Loading model {self.MODEL_NAME} ...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_NAME)
            print("Model loaded")

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 500) -> Any:
        """Generate a response to the prompt using the model
        """
        if not prompt or not prompt.strip():
            return ""

        self.load()

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer using ONLY "
                    "the provided context. IMPORTANT: If the answer is not "
                    "explicitly in the context, respond with: "
                    "'The context does not contain enough information "
                    "to answer this question.' "
                    "Do NOT use prior knowledge. Do NOT make up information."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        )

        input_len = inputs["input_ids"].shape[-1]
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        new_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        ).strip()


def load_source_content(source: dict) -> str:
    """Read the original text slice for a source using its character indices.
    """
    try:
        path = Path(source["file_path"])
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[
            source["first_character_index"]:source["last_character_index"]
        ]
    except (OSError, KeyError):
        return ""


def build_prompt(query: str, sources: list[dict]) -> str:
    """Creating a prompt that has the retrieved sources with the query
    """
    prompt = ""

    for i, source in enumerate(sources, start=1):
        file_path: str = source.get("file_path", "unknown")
        content: str = source.get("content", "").strip()
        prompt += f"[SOURCE {i}] {file_path}\n"
        if content:
            prompt += content + "\n\n"

    prompt += f"Question: {query}\nAnswer:"
    return prompt
