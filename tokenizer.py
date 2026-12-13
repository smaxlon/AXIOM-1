"""A fixed character vocabulary for decimal addition."""

class Tokenizer:
    tokens = ("<pad>", "<bos>", "<eos>", *"0123456789+=")
    pad_id, bos_id, eos_id = range(3)
    token_to_id = {token: index for index, token in enumerate(tokens)}

    def encode(self, text: str, *, end: bool = True) -> list[int]:
        ids = [self.bos_id]
        for char in text:
            if char not in self.token_to_id:
                raise ValueError(f"Unknown character: {char!r}")
            ids.append(self.token_to_id[char])
        if end:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        if len(ids) < 2 or ids[0] != self.bos_id or ids[-1] != self.eos_id:
            raise ValueError("Expected a complete sequence with BOS and EOS")
        if any(not 3 <= index < len(self.tokens) for index in ids[1:-1]):
            raise ValueError("Invalid token inside sequence")
        return "".join(self.tokens[index] for index in ids[1:-1])
