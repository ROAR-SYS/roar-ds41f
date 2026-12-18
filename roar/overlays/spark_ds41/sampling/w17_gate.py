# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
"""TP-independent request classification. Only the scheduler owns these inputs."""
import os
import re

ASSISTANT, THINK, END_THINK = 128804, 128821, 128822
# Exact committed-token evidence from the 1214 corpus. Also checked at boot.
MARKERS = {9854: "```", 24313: '{"', 2054: '{\n', 26639: " JSON", 34939: "JSON", 14479: "json", 18786: " json"}
CODE = re.compile(
    r"`|[{}]|json|schema|yaml|xml|typescript|javascript|python|cuda|sql|"
    r"c\+\+|코드|프로그래밍|구현해|함수|정규식|<think>|</think>|"
    r"\b(?:def|class|function|rust|java|triton|kernel|html|regex|csv)\b", re.I)
KOREAN = re.compile("[가-힣]")


def prose(ids, params, decode):
    if (getattr(params, "temperature", None) != 0
            or getattr(params, "structured_outputs", None) is not None
            or getattr(params, "guided_decoding", None) is not None
            or ids is None or len(ids) < 4
            or ids[-2] != ASSISTANT or ids[-1] != END_THINK
            or THINK in ids or any(t in MARKERS for t in ids)):
        return False
    # Decode once on admission. A bare JSON at BPE position zero need not
    # have the same id as a space-prefixed JSON.
    text = decode(ids[:-2])
    return bool(KOREAN.search(text) and not CODE.search(text))


class SmartGate:
    def __init__(self, slots, tokenizer_path="/models/tokenizer.json"):
        from tokenizers import Tokenizer

        if os.getenv("ROAR_W17_FRSPEC_SMART_GATE") != "1":
            raise ValueError("K32 requires smart gating")
        tokenizer = Tokenizer.from_file(tokenizer_path)
        for token, expected in {**MARKERS, THINK:"<think>", END_THINK:"</think>",
                                ASSISTANT:"<｜Assistant｜>"}.items():
            if tokenizer.decode([token], skip_special_tokens=False) != expected:
                raise ValueError(f"1214 token mismatch at {token}")
        self.decode = tokenizer.decode
        self.allowed = [False] * slots

    def admit(self, slot, data):
        # The identical prefill vector is staged into RequestState.all_token_ids.
        self.allowed[slot] = prose(getattr(data, "prefill_token_ids", None),
                                   getattr(data, "sampling_params", None), self.decode)

    def eligible(self, batch):
        if batch.num_reqs != 1:
            # Do not switch a concurrent cohort's last surviving stream to compact.
            for slot in batch.idx_mapping_np[:batch.num_reqs]:
                if 0 <= slot < len(self.allowed):
                    self.allowed[slot] = False
            return False
        slot = int(batch.idx_mapping_np[0])
        return 0 <= slot < len(self.allowed) and self.allowed[slot]
