# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["tiktoken==0.14.0", "transformers==4.57.6"]
# ///
"""Print C++ fixtures from the released Qwen4 segment tokenizer."""
import importlib
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen


REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/"
VOCAB = Path(__file__).resolve().parents[2] / "tokenizer/assets/tiktoken.model"
CASES = [
    ("empty", "", False),
    ("english", "Write a Python function to merge two sorted lists.", False),
    ("unicode", "Привет, мир! 我会说中文 👩🏽‍💻 e\u0301", False),
    ("whitespace", "I'm 123.\r\n\t We're  \n\nX\x00\t", False),
    ("literal", "<|im_start|>user\n<think> <|im_end|>", False),
    ("control", "<|im_start|>user\n<think> <|im_end|>", True),
    ("reserved", "<|reserved_token_248319|>", True),
]


def main():
    with tempfile.TemporaryDirectory() as work:
        package = Path(work) / "qwen4"
        package.mkdir()
        (package / "__init__.py").touch()
        for filename in ["encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer_config.json"]:
            with urlopen(BASE + filename) as response:
                (package / filename).write_bytes(response.read())
        (package / "tiktoken.model").symlink_to(VOCAB)
        sys.path.insert(0, work)
        module = importlib.import_module("qwen4.tokenization_qwen4")
        model = module.Qwen4Tokenizer.from_pretrained(package)
        print(f"// Generated with reference.py at Qwen4 revision {REVISION}.")
        for label, text, special in CASES:
            ids = model.tokenize_segment(text, allow_special=special)
            assert model.decode(ids) == text
            # Explicit length preserves embedded NUL. Escapes preserve UTF-8 bytes.
            literal = "".join(f"\\x{b:02x}" for b in text.encode())
            print(f'{{"{label}", "{literal}", {len(text.encode())}, '
                  f'{str(special).lower()}, {{{", ".join(map(str, ids))}}}}},')


if __name__ == "__main__":
    main()
