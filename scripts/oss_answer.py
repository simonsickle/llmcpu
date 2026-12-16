"""Return only a complete GPT-OSS Harmony final answer for the single-slot CLI."""
import local

# b13171 common/parsers/gpt-oss.cpp appends this empty analysis block and
# a final role when continuing assistant content. local.chat_template seeds
# one space in that role. It belongs to the input, never to the answer.
ROLE = "<|start|>assistant"
FINAL = "<|channel|>final<|message|>"
TAIL = ROLE + "<|channel|>analysis<|message|><|end|>" + ROLE + FINAL + " "
MARKERS = ("<|return|>", "<|call|>", "<|start|>", "<|channel|>",
           "<|message|>", "<|end|>", "<|constrain|>", "<|endoftext|>")


def token(t):
    return type(t) is int and 0 <= t < 201088


class FinalAnswerError(RuntimeError):
    """Static diagnostics that never contain a model response."""


class FinalAnswer:
    def __init__(self, client, *, answer_only=True):
        self.client = client
        self.answer_only = answer_only
        items = client.json("/tokenize", dict(content="".join(MARKERS), add_special=False,
                                               parse_special=True, with_pieces=True))["tokens"]
        if (tuple(t.get("piece") for t in items) != MARKERS or not all(token(t.get("id")) for t in items)
                or len({t["id"] for t in items}) != len(MARKERS)):
            raise FinalAnswerError("Expected the GPT-OSS Harmony tokenizer.")
        self.markers = {t["id"]: t["piece"] for t in items}
        self.terminal = items[0]["id"]
        request = dict(content=TAIL, add_special=False, parse_special=True)
        if answer_only:
            self.tail = client.json("/tokenize", request)["tokens"]
        else:
            # The ordinary prompt stops after the role. Derive the control
            # sequences from the actual model without feeding it a final tag.
            parts = client.json("/tokenize", dict(request, with_pieces=True))["tokens"]
            pieces = ("<|start|>", "assistant", "<|channel|>", "analysis", "<|message|>", "<|end|>",
                      "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", " ")
            if tuple(p.get("piece") for p in parts) != pieces:
                raise FinalAnswerError("Unexpected GPT-OSS channel tokenizer.")
            self.tail = [p.get("id") for p in parts]
            if self.tail[:2] != self.tail[6:8] or self.tail[3] == self.tail[9]:
                raise FinalAnswerError("Inconsistent GPT-OSS channel IDs.")
        if not isinstance(self.tail, list) or not all(map(token, self.tail)):
            raise FinalAnswerError("Expected GPT-OSS assistant token IDs.")
        found = [self.markers[t] for t in self.tail if t in self.markers]
        expected = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>",
                    "<|start|>", "<|channel|>", "<|message|>"]
        if found != expected:
            raise FinalAnswerError("Expected the GPT-OSS assistant-final token sequence.")

    def prompt(self, text):
        body = local.chat_template(self.client, local.user_turn([], text), self.answer_only)
        rendered = self.client.json("/apply-template", body)["prompt"]
        suffix = TAIL if self.answer_only else ROLE
        expected = self.tail if self.answer_only else self.tail[:2]
        if not isinstance(rendered, str) or not rendered.endswith(suffix):
            raise FinalAnswerError("The server did not render the expected GPT-OSS assistant prompt.")
        ids = self.client.json("/tokenize", dict(content=rendered, add_special=True, parse_special=True))["tokens"]
        if not all(map(token, ids)) or ids[-len(expected):] != expected:
            raise FinalAnswerError("The encoded GPT-OSS prompt did not match the requested channel.")
        return ids

    def control(self, t):
        # o200k_harmony reserves the vocabulary tail for control tokens.
        return t in self.markers or t >= 199998

    def extract(self, result):
        ids = result.get("tokens")
        if (not isinstance(ids, list) or len(ids) != result["tokens_predicted"] or not ids or
                not all(map(token, ids))):
            raise FinalAnswerError("The server returned inconsistent GPT-OSS token counts.")
        if result["stop_type"] == "limit":
            return None, "limit"
        if result["stop_type"] != "eos" or ids[-1] != self.terminal:
            return None, "unexpected_stop"
        body = ids[:-1]
        if not self.answer_only:
            # Allow a direct final frame or one complete analysis frame
            # followed by a new assistant role. Never search text for tags.
            analysis, restart, final = self.tail[2:5], self.tail[5:8], self.tail[8:11]
            if body[:3] == analysis:
                end = next((i for i in range(3, len(body)) if self.control(body[i])), len(body))
                if body[end:end+3] != restart:
                    return None, "unexpected_channel"
                body = body[end+3:]
            if body[:3] != final:
                return None, "unexpected_channel"
            body = body[3:]
        if any(map(self.control, body)):
            return None, "unexpected_channel"
        if not body:
            return None, "empty"
        # Only decode the validated answer IDs. b13171 may preserve
        # channel markers in the response, including non-final content.
        text = self.client.json("/detokenize", dict(tokens=body))["content"]
        content = result["content"]
        if not isinstance(text, str) or not isinstance(content, str) or (
                text != content and (self.answer_only or not content.endswith(FINAL + text))):
            raise FinalAnswerError("The server returned inconsistent GPT-OSS final text.")
        if "<|" in text or "|>" in text:
            return None, "unexpected_channel"
        if not text.strip():
            return None, "empty"
        return text, "complete"
