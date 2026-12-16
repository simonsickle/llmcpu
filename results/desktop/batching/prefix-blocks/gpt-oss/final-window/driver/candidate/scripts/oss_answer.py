"""Validate a GPT-OSS Harmony assistant-final continuation for the single-slot CLI."""
import local

# b13171 common/parsers/gpt-oss.cpp appends this empty analysis block and
# a final role when continuing assistant content. local.chat_template seeds
# one space in that role. It belongs to the input, never to the answer.
TAIL = ("<|start|>assistant<|channel|>analysis<|message|><|end|>"
        "<|start|>assistant<|channel|>final<|message|> ")
MARKERS = ("<|return|>", "<|call|>", "<|start|>", "<|channel|>",
           "<|message|>", "<|end|>", "<|constrain|>", "<|endoftext|>")


def token(t):
    return type(t) is int and 0 <= t < 201088


class FinalAnswerError(RuntimeError):
    """Static diagnostics that never contain a model response."""


class FinalAnswer:
    def __init__(self, client):
        self.client = client
        items = client.json("/tokenize", dict(content="".join(MARKERS), add_special=False,
                                               parse_special=True, with_pieces=True))["tokens"]
        if (tuple(t.get("piece") for t in items) != MARKERS or not all(token(t.get("id")) for t in items)
                or len({t["id"] for t in items}) != len(MARKERS)):
            raise FinalAnswerError("Expected the GPT-OSS Harmony tokenizer.")
        self.markers = {t["id"]: t["piece"] for t in items}
        self.terminal = items[0]["id"]
        self.tail = client.json("/tokenize", dict(content=TAIL, add_special=False, parse_special=True))["tokens"]
        found = [self.markers[t] for t in self.tail if t in self.markers]
        expected = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>",
                    "<|start|>", "<|channel|>", "<|message|>"]
        if found != expected or not all(map(token, self.tail)):
            raise FinalAnswerError("Expected the GPT-OSS assistant-final token sequence.")

    def prompt(self, text):
        body = local.chat_template(self.client, local.user_turn([], text), True)
        rendered = self.client.json("/apply-template", body)["prompt"]
        if not isinstance(rendered, str) or not rendered.endswith(TAIL):
            raise FinalAnswerError("The server did not render a GPT-OSS assistant-final continuation.")
        ids = self.client.json("/tokenize", dict(content=rendered, add_special=True, parse_special=True))["tokens"]
        if not all(map(token, ids)) or ids[-len(self.tail):] != self.tail:
            raise FinalAnswerError("The encoded prompt did not end in the GPT-OSS final channel.")
        return ids

    def extract(self, result):
        ids = result.get("tokens")
        if (not isinstance(ids, list) or len(ids) != result["tokens_predicted"] or not ids or
                not all(map(token, ids))):
            raise FinalAnswerError("The server returned inconsistent GPT-OSS token counts.")
        if result["stop_type"] == "limit":
            return None, "limit"
        if result["stop_type"] != "eos" or ids[-1] != self.terminal:
            return None, "unexpected_stop"
        if any(t in self.markers for t in ids[:-1]):
            return None, "unexpected_channel"
        if len(ids) == 1:
            return None, "empty"
        # The text field may suppress control tokens. Check the original
        # ID sequence as well, excluding only the terminal return token.
        text = self.client.json("/detokenize", dict(tokens=ids[:-1]))["content"]
        if not isinstance(text, str) or text != result["content"]:
            raise FinalAnswerError("The server returned inconsistent GPT-OSS final text.")
        if "<|" in text or "|>" in text:
            return None, "unexpected_channel"
        if not text.strip():
            return None, "empty"
        return text, "complete"
