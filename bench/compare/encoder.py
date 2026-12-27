"""Encode prompts with the pinned, hash-verified tokenizer."""
import hashlib
import importlib
import json
import sys
from types import ModuleType

REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
ASSETS = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}


def load_encoder(directory):
    for name, expected in ASSETS.items():
        with (directory / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"official tokenizer asset hash mismatch: {name}")
    package = ModuleType(directory.name)
    package.__path__ = [str(directory)]
    sys.modules[directory.name] = package
    sys.path.insert(0, str(directory / "deps"))
    from tokenizers import AddedToken
    module = importlib.import_module(f"{directory.name}.tokenization_qwen4")
    config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["added_tokens_decoder"] = {int(key): AddedToken(**value)
                                      for key, value in config["added_tokens_decoder"].items()}
    tokenizer = module.Qwen4Tokenizer(vocab_file=str(directory / "tiktoken.model"), **config)
    def encode(messages, tools):
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                             add_generation_prompt=True, enable_thinking=False)
    return encode, lambda text: tokenizer.tokenize_segment(text, allow_special=False)
