"""d1's System One API on MLX: named questions over a state, answered in one
forward pass per group of questions, read at their answer slots.

    model, processor = mlx_vlm.load(path)
    model.system_one(state, {name: question}, media=None)

`pack_set`, `state_length` and `group_size` are adapted from the system_one code
shipped with the LiquidAI d1 checkpoints (LFM Open License v1.0; see LICENSE in
this folder); the forward pass and readout are written for MLX.
"""

import os
from io import BytesIO
from pathlib import Path

import mlx.core as mx
import numpy as np
import requests

from ..cache import create_causal_mask
from ..lfm3_vl.lfm3_vl import Model as Lfm3VlModel
from .api import SCORE_READOUT, SystemOneApi
from .calibration import Calibration
from .media import Reader, media_list
from .pointer import SPAN_CAPS, position_logits, spans, state_positions
from .prompt import (
    DEFAULT_STATE_STYLE,
    DEFAULT_SYSTEM,
    QUESTION_TYPES,
    Box,
    Boxes,
    Choice,
    Read,
    prefix_text,
    probabilities,
    question_header,
    question_slots,
    readout_table,
    suffix_layout,
    typed,
)

LEAD = "<think></think>"  # LFM3's template closes the reasoning block before a non-thinking answer
REFUSAL = (
    "LiquidAI d1 checkpoints are decision models and do not generate text: ask "
    "them with model.system_one(state, questions) or "
    "`python -m mlx_vlm.decide --model PATH --state ... --questions ...`."
)


def group_size(n):
    """A group size (`set_size`): a whole number from 1 (each question alone), or None for the engine's own."""
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"set_size must be a whole number, not {n!r}")
    if n < 1:
        raise ValueError(f"set_size must be at least 1, not {n}")
    return n


def state_length(tokenizer, ids, suffix):
    """A prompt's tokens before its question: the suffix opens on a token boundary, so its own tokens are the
    prompt's last ones."""
    return len(ids) - len(tokenizer.encode(suffix, add_special_tokens=False))


def pack_set(tokenizer, prefix, suffixes, header, slot_offsets, first_ids):
    """`set`'s row for one state: `prefix` and the first question tokenized as one string, each further question its
    own group, `header` then its suffix. Returns the ids, the state's length, each token's question (1..N, -1 on the
    state) and each question's answer positions (`slot_offsets` count back from its suffix's last token).
    """
    if not suffixes:
        raise ValueError("a question set cannot be empty")
    if len(slot_offsets) != len(suffixes):
        raise ValueError("one slot layout is required per question")

    def positions(k, length, end):
        own = slot_offsets[k]
        if (
            not own
            or own != sorted(set(own))
            or own[-1] != 0
            or any(not -length < o <= 0 for o in own)
        ):
            raise ValueError(
                "slots must be increasing positions inside their question, ending at its last token"
            )
        return [end + o for o in own]

    ids = list(first_ids)
    state = state_length(tokenizer, ids, suffixes[0])
    question = [-1] * state + [1] * (len(ids) - state)
    ends = [positions(0, len(ids) - state, len(ids) - 1)]
    for k, suffix in enumerate(suffixes[1:], 2):
        own = tokenizer.encode(header + suffix, add_special_tokens=False)
        ids, question = ids + own, question + [k] * len(own)
        ends.append(positions(k - 1, len(own), len(ids) - 1))
    return ids, state, question, ends


def set_masks(length, state_len, question, window):
    """Each layer type's mask over one packed row: full attention reads the state
    and its own question both ways, sliding attention stays causal in its window,
    the convolutions causal over the row."""
    pos = mx.arange(length)
    group = mx.array(question)
    full = (
        (pos[:, None] < state_len)
        | (pos[None] < state_len)
        | (group[:, None] == group[None])
    )
    sliding = (
        "causal" if length <= window else create_causal_mask(length, window_size=window)
    )
    return {"full_attention": full, "sliding_attention": sliding, "conv": None}


def _chunked_sliding_plan(length, window, chunk_size=1024):
    """Precompute sliding-window query chunks and masks once for all sliding layers."""
    plan = []
    for s in range(0, length, chunk_size):
        e = min(s + chunk_size, length)
        ks = max(0, s - window + 1)
        q_pos = mx.arange(s, e)[:, None]
        k_pos = mx.arange(ks, e)[None, :]
        diff = q_pos - k_pos
        plan.append((s, e, ks, (diff >= 0) & (diff < window)))
    return plan


def _chunked_sliding_attention(attn, x, plan):
    """Exact causal sliding-window attention without materializing an L x L mask."""
    batch, length, _ = x.shape
    q = attn.q_norm(attn.q_proj(x).reshape(batch, length, attn.n_heads, attn.head_dim))
    k = attn.k_norm(
        attn.k_proj(x).reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    )
    v = (
        attn.v_proj(x)
        .reshape(batch, length, attn.n_kv_heads, attn.head_dim)
        .transpose(0, 2, 1, 3)
    )
    q = attn.rope(q.transpose(0, 2, 1, 3), 0, None)
    k = attn.rope(k.transpose(0, 2, 1, 3), 0, None)
    chunks = [
        mx.fast.scaled_dot_product_attention(
            q[:, :, s:e, :],
            k[:, :, ks:e, :],
            v[:, :, ks:e, :],
            scale=attn.scale,
            mask=mask_c,
        )
        for s, e, ks, mask_c in plan
    ]
    out = mx.concatenate(chunks, axis=2) if len(chunks) > 1 else chunks[0]
    out = out.transpose(0, 2, 1, 3)
    out = out * mx.sigmoid(attn.gate_proj(x))[..., None]
    return attn.o_proj(out.reshape(batch, length, -1))


def _run_decoder_layer(layer, x, full_mask, sliding_mask, sliding_plan, conv_mask):
    """Run one LFM3 DecoderLayer using optimized masks or chunked sliding attention."""
    if layer.layer_type == "sliding_attention" and sliding_plan is not None:
        h = layer.operator_norm(x)
        h = _chunked_sliding_attention(layer.self_attn, h, sliding_plan)
        x = x + (layer.post_operator_norm(h) if layer.use_sandwich_norm else h)
        h = layer.feed_forward(layer.ffn_norm(x))
        return x + (layer.post_ffn_norm(h) if layer.use_sandwich_norm else h)
    mask = (
        full_mask
        if layer.layer_type == "full_attention"
        else sliding_mask if layer.layer_type == "sliding_attention" else conv_mask
    )
    return layer(x, mask, None)


class SystemOne(SystemOneApi):
    """The reference engine's `run` over an MLX d1 model: packs up to `set_size`
    questions per state and batches packed rows on GPU in `run`."""

    def __init__(self, model, processor, calibration=None, max_batch_size=64):
        config = model.config
        self.model, self.processor, self.calibration = model, processor, calibration
        self.tokenizer = tokenizer = processor.tokenizer
        # the prompt code reads the checkpoint's choices off the tokenizer
        tokenizer.d1_codes = config.d1_codes
        tokenizer.d1_numbers = config.d1_numbers
        tokenizer.d1_box_edges = config.d1_box_edges
        tokenizer.d1_prompt = config.d1_prompt
        pixels = os.environ.get("D1_VISION_MAX_PIXELS")
        self.media = Reader(
            processor, int(pixels) if pixels else config.d1_vision_max_pixels
        )
        self.set_size = config.d1_set_size
        self.max_batch_size = max(1, int(max_batch_size))
        bos = getattr(tokenizer, "bos_token", None)
        self.bos = bos if isinstance(bos, str) else ""
        self.state_style, self.system, self.lead = (
            DEFAULT_STATE_STYLE,
            DEFAULT_SYSTEM,
            LEAD,
        )

    def run(self, requests, set_size=None):
        size = group_size(set_size) or self.set_size
        if not requests:
            return []
        if len(requests) == 1:
            state, qs, media = requests[0]
            if len(qs) <= size:
                return [self._request(state, qs, media_list(media), size)]

        packed = []
        results = [([None] * len(qs), 0) for _, qs, _ in requests]
        req_probs = [r[0] for r in results]
        req_tokens = [0] * len(requests)

        for req_idx, (state, qs, media) in enumerate(requests):
            rows, read = self._pack_request(state, qs, media_list(media), size)
            req_tokens[req_idx] = read
            for row in rows:
                row["req_idx"] = req_idx
                packed.append(row)

        order = sorted(
            range(len(packed)),
            key=lambda i: (bool(packed[i]["media"]), len(packed[i]["ids"])),
        )
        for start in range(0, len(order), self.max_batch_size):
            batch_rows = [packed[i] for i in order[start : start + self.max_batch_size]]
            hidden_b = self.model.d1_hidden_batch(
                [
                    (r["ids"], r["state_len"], r["question"], r["media"])
                    for r in batch_rows
                ]
            )
            self._read_batch(batch_rows, hidden_b, req_probs)

        return [(req_probs[i], req_tokens[i]) for i in range(len(requests))]

    def _pack_request(self, state, qs, media, size):
        if (
            any(isinstance(q, (Box, Boxes)) for q in qs)
            and (n := sum(m.type == "image" for m in media)) != 1
        ):
            raise ValueError(
                f"a box or boxes question reads exactly one picture in `media`; this request has {n}"
            )
        tokenizer = self.tokenizer
        markup, parts = self.media.encode(media) if media else ("", [])
        prefix = prefix_text(
            tokenizer, state, self.bos, self.state_style, self.system, markup
        )
        layouts = [suffix_layout(tokenizer, q, self.lead) for q in qs]
        placed = [self.media.place(text, q) for (text, _), q in zip(layouts, qs)]
        # the towers never see the text: one encoding serves every row
        state_media = [self.model.d1_features(p) for p in parts]
        voices = [[self.model.d1_features(p) for p in own] for _, own in placed]
        if state_media or any(voices):
            mx.eval(state_media, voices)
        header = question_header(tokenizer, state)
        rows, read = [], 0
        for k in range(0, len(qs), size):
            group = qs[k : k + size]
            suffixes = [text for text, _ in placed[k : k + size]]
            text = prefix + suffixes[0]
            reads = any(isinstance(q, Read) for q in group)
            encoded = (
                tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                if reads
                else None
            )
            ids = (
                encoded["input_ids"]
                if reads
                else tokenizer.encode(text, add_special_tokens=False)
            )
            ids, state_len, question, ends = pack_set(
                tokenizer,
                prefix,
                suffixes,
                header,
                [offsets for _, offsets in layouts[k : k + size]],
                ids,
            )
            read += len(ids)
            row_media = state_media + [f for own in voices[k : k + size] for f in own]
            positions = (
                state_positions(
                    tokenizer, state, prefix, text, self.state_style, encoded=encoded
                )
                if reads
                else None
            )
            rows.append(
                {
                    "q_offset": k,
                    "group": group,
                    "ends": ends,
                    "ids": ids,
                    "state_len": state_len,
                    "question": question,
                    "media": row_media,
                    "positions": positions,
                }
            )
        return rows, read

    def _request(self, state, qs, media, size):
        rows, read = self._pack_request(state, qs, media, size)
        probs = [None] * len(qs)
        for row in rows:
            hidden = self.model.d1_hidden(
                row["ids"], row["state_len"], row["question"], row["media"]
            )
            for j, p in enumerate(
                self._read(row["group"], row["ends"], hidden, row["positions"])
            ):
                probs[row["q_offset"] + j] = p
        return probs, read

    def _read_batch(self, batch_rows, hidden_b, req_probs):
        """Read all slot logits for a GPU batch in one matmul per shared table."""
        codes = []
        for b, r in enumerate(batch_rows):
            for j, (q, slots) in enumerate(zip(r["group"], r["ends"])):
                if isinstance(q, Read):
                    req_probs[r["req_idx"]][r["q_offset"] + j] = self._pointer(
                        q, hidden_b[b, : len(r["ids"])], slots, r["positions"]
                    )
                else:
                    for rq, at in zip(question_slots(q, self.tokenizer), slots):
                        codes.append((b, j, rq, at, not typed(q)))
        tables = {}
        for i, (_, _, rq, _, _) in enumerate(codes):
            table = readout_table(self.tokenizer, rq)
            tables.setdefault(id(table), (table, []))[1].append(i)
        embed = self.model.language_model.model.embed_tokens
        scores = []
        for (tokens, forms, _), c_rows in tables.values():
            b_idx = mx.array([codes[i][0] for i in c_rows])
            t_idx = mx.array([codes[i][3] for i in c_rows])
            logits = hidden_b[b_idx, t_idx] @ embed(mx.array(tokens)).T
            scores.append((c_rows, forms, logits.astype(mx.float32)))
        if scores:
            mx.eval([logits for _, _, logits in scores])
        slot_probs = [None] * len(codes)
        for c_rows, forms, logits in scores:
            best = np.array(logits)[:, forms].max(-1)
            for i, values in zip(c_rows, best.tolist()):
                _, _, rq, _, tempered = codes[i]
                slot_probs[i] = probabilities(
                    rq, values, self.calibration if tempered else None
                )
        per_bj = {}
        for i, (b, j, _, _, _) in enumerate(codes):
            per_bj.setdefault((b, j), []).append(slot_probs[i])
        for b, r in enumerate(batch_rows):
            for j, q in enumerate(r["group"]):
                if isinstance(q, Read):
                    continue
                own = per_bj[(b, j)]
                if isinstance(q, Choice) and q.multiple:
                    val = [p[0] for p in own]
                elif isinstance(q, (Box, Boxes)):
                    val = own
                else:
                    val = own[0]
                req_probs[r["req_idx"]][r["q_offset"] + j] = val

    def _read(self, group, ends, hidden, positions):
        """Each question's probabilities at its slots: option codes through the
        tied head (only the option rows), reads through the pointer."""
        codes, out = [], [None] * len(group)
        for j, (q, slots) in enumerate(zip(group, ends)):
            if isinstance(q, Read):
                out[j] = self._pointer(q, hidden, slots, positions)
            else:
                for r, at in zip(question_slots(q, self.tokenizer), slots):
                    codes.append((j, r, at, not typed(q)))
        tables = {}  # slots sharing a readout table (a box's edges) read in one matmul
        for i, (_, r, _, _) in enumerate(codes):
            table = readout_table(self.tokenizer, r)
            tables.setdefault(id(table), (table, []))[1].append(i)
        embed = self.model.language_model.model.embed_tokens
        scores = []
        for (tokens, forms, _), rows in tables.values():
            at = mx.array([codes[i][2] for i in rows])
            logits = hidden[at] @ embed(mx.array(tokens)).T
            scores.append((rows, forms, logits.astype(mx.float32)))
        mx.eval([logits for _, _, logits in scores])
        slot_probs = [None] * len(codes)
        for rows, forms, logits in scores:
            best = np.array(logits)[:, forms].max(-1)
            for i, values in zip(rows, best.tolist()):
                _, r, _, tempered = codes[i]
                slot_probs[i] = probabilities(
                    r, values, self.calibration if tempered else None
                )
        for j, q in enumerate(group):
            if isinstance(q, Read):
                continue
            own = [p for c, p in zip(codes, slot_probs) if c[0] == j]
            if isinstance(q, Choice) and q.multiple:
                out[j] = [p[0] for p in own]
            elif isinstance(q, (Box, Boxes)):
                out[j] = own
            else:
                out[j] = own[0]
        return out

    def _pointer(self, q, hidden, slots, positions):
        valid = np.asarray(positions.pointer_mask)
        both = np.array(
            mx.concatenate([hidden[mx.array(slots)], hidden[: len(valid)]]).astype(
                mx.float32
            )
        )
        logits = position_logits(both[:2], both[2:], valid)
        cap = SPAN_CAPS[q.type]
        at, found = spans(logits[None], max_tokens=cap)
        return {
            **positions.read(*at[0].tolist(), max_tokens=cap),
            "found": float(found[0]),
        }


def decision_question(question):
    """A question of the shared decision API as `system_one` reads it: `bool` is a
    noul, and a choice's list of labels names options without descriptions."""
    kind, criteria = question.get("type"), question.get("criteria")
    if kind == "bool":
        return {**question, "type": "noul"}
    if kind == "choice" and isinstance(criteria, list):
        return {**question, "criteria": dict.fromkeys(criteria)}
    return question


def decision_audio(audio):
    """A clip of the shared decision API as `system_one` reads it, decoded at its own
    rate: only the Reader's resampler matches the checkpoints' code. Bare samples are
    16 kHz, as in d1-omni."""
    if isinstance(audio, np.ndarray):
        return {"type": "audio", "audio": audio, "sampling_rate": 16000}
    from mlx_audio.audio_io import read

    if isinstance(audio, str) and audio.startswith(("http://", "https://")):
        try:
            response = requests.get(audio, timeout=10)
            response.raise_for_status()
        except requests.RequestException as error:
            raise ValueError(f"Failed to load audio from {audio}: {error}") from error
        audio = BytesIO(response.content)
    wave, rate = read(audio, dtype="float32")
    return {"type": "audio", "audio": wave, "sampling_rate": rate}


def decision_answer(answer):
    """A `system_one` answer in the shared decision API's fields. Multiple choice
    and the typed answers have no shared fields and stay as they are."""
    kind = answer["type"]
    if kind == "noul":
        probability = round(answer["noul"], 4)
        return {"type": "bool", "value": probability >= 0.5, "probability": probability}
    if kind not in ("choice", "score") or "choices" in answer:
        return answer
    metadata = {"confidence": round(answer["confidence"], 4)}
    if kind == "score":
        metadata["legend"] = answer["legend"]
    return {
        "type": kind,
        "value": answer[kind] if kind == "choice" else round(answer[kind], 4),
        "probabilities": {k: round(p, 4) for k, p in answer["probabilities"].items()},
        "metadata": metadata,
    }


class D1:
    """What a d1 checkpoint adds to its LFM3 backbone: `system_one` over set
    attention, and no text generation."""

    decision_types = (*QUESTION_TYPES, "bool")
    decision_media = ("images",)

    def __call__(self, *args, **kwargs):
        raise ValueError(REFUSAL)

    # generation prefills through it; system_one embeds in d1_hidden
    get_input_embeddings = __call__

    def attach_processor(self, processor, calibration=None):
        """The checkpoint's processor and calibration (`calibration.json` next to
        its weights, else temperature 1 and no tables) for `system_one`."""
        path = getattr(self, "model_path", None)
        if calibration is None and path is not None:
            file = Path(path) / "calibration.json"
            calibration = Calibration.load(file) if file.is_file() else None
        object.__setattr__(self, "_engine", SystemOne(self, processor, calibration))

    @property
    def engine(self):
        """The System One engine; it also takes `abstain_below` on `system_one`."""
        if getattr(self, "_engine", None) is None:
            from ...utils import load_processor

            self.attach_processor(load_processor(self.model_path, False))
        return self._engine

    def system_one(
        self,
        state,
        questions,
        media=None,
        score_readout=SCORE_READOUT,
        set_size=None,
    ):
        """Named questions over a state (text, JSON, or None with media alone) and
        its media (pictures, audio clips, videos): `{"answers": {name: answer},
        "usage": {"input_tokens": n, "output_tokens": 0}}`."""
        return self.engine.system_one(
            state, questions, media, score_readout, set_size=set_size
        )

    def system_one_batch(self, requests, score_readout=SCORE_READOUT, set_size=None):
        """`(state, questions)` or `(state, questions, media)` requests, one response each."""
        return self.engine.system_one_batch(requests, score_readout, set_size=set_size)

    def predict(self, processor, state, questions, images=None, audio=None):
        """`system_one` behind the shared decision API (`mlx_vlm.predict`,
        `/v1/decisions`), with a score's value the expected level as in d1-3B."""
        from ...utils import load_image

        media = [load_image(image) for image in images or ()]
        if audio is not None:
            media.append(decision_audio(audio))
        result = self.system_one(
            state,
            {name: decision_question(q) for name, q in questions.items()},
            media or None,
            score_readout="mean",
        )
        return {
            "model": str(getattr(self, "model_path", "d1")),
            "answers": {n: decision_answer(a) for n, a in result["answers"].items()},
            "usage": result["usage"],
        }

    def d1_features(self, part):
        """One media item's encoder features and the placeholder token they fill."""
        config = self.config
        if part["type"] == "image":
            return config.image_token_id, self.encode_images(
                part["pixel_values"], image_grid_thw=part["image_grid_thw"]
            )
        if part["type"] == "video":
            return config.video_token_id, self.encode_images(
                part["pixel_values_videos"], image_grid_thw=part["video_grid_thw"]
            )
        lengths = mx.array(part["feature_attention_mask"]).sum(-1)
        audio = self.audio_tower(part["input_features"], lengths)
        return config.audio_token_id, self.audio_projector(audio)

    def d1_hidden(self, ids, state_len, question, media=()):
        """The final hidden states [T, D] of one packed row under set attention,
        `media` (token, features) pairs scattered at their placeholders in order."""
        return self.d1_hidden_batch([(ids, state_len, question, media)])[0]

    def d1_hidden_batch(self, rows):
        """The final hidden states [B, L, D] of one or more packed rows under set
        attention. Right-pads batched rows to a multiple of 8, skips dense full
        masks for single-question batches, and chunks long sliding-window layers."""
        backbone = self.language_model.model
        window = int(self.config.text_config.sliding_window)
        pad_id = int(getattr(self.config, "pad_token_id", 0) or 0)

        bsz = len(rows)
        lengths = [len(ids) for ids, _, _, _ in rows]
        max_len = max(lengths)
        pad_len = ((max_len + 7) // 8) * 8 if bsz > 1 and max_len % 8 != 0 else max_len

        tok_np = np.full((bsz, pad_len), pad_id, dtype=np.int32)
        for b, (ids, _, _, _) in enumerate(rows):
            tok_np[b, : lengths[b]] = ids
        h = backbone.embed_tokens(mx.array(tok_np))

        if any(media for _, _, _, media in rows):
            scattered = []
            for b, (_, _, _, media) in enumerate(rows):
                hb = h[b]
                if media:
                    row_tokens = tok_np[b]
                    for token in dict.fromkeys(t for t, _ in media):
                        at = np.flatnonzero(row_tokens == token)
                        features = mx.concatenate([f for t, f in media if t == token])
                        if len(at) != features.shape[0]:
                            raise ValueError(
                                f"placeholders {token} ({len(at)}) and features ({features.shape[0]}) do not match"
                            )
                        hb[mx.array(at)] = features.astype(hb.dtype)
                scattered.append(hb)
            h = mx.stack(scattered, axis=0)

        all_single_q = all((max(q) <= 1 if q else True) for _, _, q, _ in rows)
        all_same_len = all(length == pad_len for length in lengths)

        if all_single_q and all_same_len:
            full_mask = None
        elif all_single_q:
            valid_np = np.zeros((bsz, pad_len), dtype=bool)
            for b, length in enumerate(lengths):
                valid_np[b, :length] = True
            full_mask = mx.array(valid_np)[:, None, None, :]
        else:
            pos = np.arange(pad_len)
            full_np = np.zeros((bsz, pad_len, pad_len), dtype=bool)
            for b, (_, state_len, question, _) in enumerate(rows):
                length = lengths[b]
                grp = np.zeros(pad_len, dtype=np.int32)
                grp[:length] = question
                key_valid = pos[None, :] < length
                q_in_state = pos[:, None] < state_len
                k_in_state = pos[None, :] < state_len
                same_q = (grp[:, None] == grp[None, :]) & (grp[:, None] > 0)
                full_np[b] = key_valid & (q_in_state | k_in_state | same_q)
            full_mask = mx.array(full_np)[:, None, :, :]

        sliding_plan = None
        if pad_len > max(window, 512):
            sliding_mask = None
            sliding_plan = _chunked_sliding_plan(pad_len, window)
        elif pad_len <= window:
            sliding_mask = "causal"
        else:
            sliding_mask = create_causal_mask(pad_len, window_size=window)

        if all_same_len:
            conv_mask = None
        else:
            valid_np = np.zeros((bsz, pad_len), dtype=bool)
            for b, length in enumerate(lengths):
                valid_np[b, :length] = True
            conv_mask = mx.array(valid_np)

        for layer in backbone.layers:
            h = _run_decoder_layer(
                layer, h, full_mask, sliding_mask, sliding_plan, conv_mask
            )
        return backbone.embedding_norm(h)


class Model(D1, Lfm3VlModel):
    pass
