"""System 1 non-autoregressive decision engines (Real Laya ONNX + Fast Simulator)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

QTYPES = {"choice": 0, "score": 1, "noul": 2}


@dataclass
class DecisionOutput:
    """Calibrated output from a single-pass System 1 decision."""

    decision_type: str
    chosen: str
    probabilities: dict[str, float]
    confidence: float
    escalate_prob: float
    should_escalate: bool
    latency_ms: float
    raw_logits: list[float]
    engine_name: str


class BaseSystem1Engine(Protocol):
    """Protocol implemented by both real ONNX/PyTorch engines and simulators."""

    def decide_choice(self, state: str, instructions: str, criteria: dict[str, str] | list[str]) -> DecisionOutput: ...
    def decide_noul(self, state: str, instructions: str, criteria: dict[str, str] | None = None) -> DecisionOutput: ...
    def decide_score(self, state: str, instructions: str, criteria: list[str]) -> DecisionOutput: ...


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


class LayaONNXEngine:
    """Real ONNX Runtime inference engine implementing Laya's official sequence encoding."""

    def __init__(
        self,
        model_dir: Path | str,
        onnx_file: str | None = None,
        escalate_threshold: float = 0.5,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.escalate_threshold = escalate_threshold

        cfg_path = self.model_dir / "rl_agent_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.max_len = int(cfg.get("max_len", 1024))
        self.head_max_len = int(cfg.get("head_max_len", 256))
        self.temperatures = list(cfg.get("temperature", [1.0, 1.0, 1.0]))

        tok_candidates = [self.model_dir / "tokenizer.json", self.model_dir / "tokenizer" / "tokenizer.json"]
        tok_path = next((p for p in tok_candidates if p.exists()), None)
        if tok_path is None:
            raise FileNotFoundError(f"tokenizer.json não encontrado em {self.model_dir}")

        raw_tok = Tokenizer.from_file(str(tok_path))
        self.tok = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok

        self.cls_id = self._resolve_special(["<bos>", "[CLS]", "<s>"], default=2)
        self.sep_id = self._resolve_special(["<eos>", "[SEP]", "</s>"], default=1)
        self.mask_id = self._resolve_special(["<mask>", "[MASK]"], default=4)
        self.mask_str = next((s for s in ("<mask>", "[MASK]") if self.tok.token_to_id(s) is not None), "<mask>")

        model_path = (self.model_dir / onnx_file) if onnx_file else None
        if model_path is None or not model_path.exists():
            onnx_files = sorted(self.model_dir.glob("*.onnx"))
            if not onnx_files:
                onnx_files = sorted(self.model_dir.rglob("*.onnx"))
            if not onnx_files:
                raise FileNotFoundError(f"Nenhum arquivo .onnx encontrado em {self.model_dir}")
            model_path = onnx_files[0]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.engine_name = f"laya_onnx:{model_path.name}"

    def _resolve_special(self, candidates: list[str], default: int) -> int:
        for tok_str in candidates:
            tid = self.tok.token_to_id(tok_str)
            if tid is not None:
                return int(tid)
        return default

    def _encode_raw(self, text: str) -> list[int]:
        ids = list(self.tok.encode(text).ids)
        if ids and ids[0] == self.cls_id:
            ids = ids[1:]
        if ids and ids[-1] == self.sep_id:
            ids = ids[:-1]
        return ids

    @staticmethod
    def _render_options(qtype_name: str, criteria: dict[str, str] | list[str] | None) -> tuple[list[str], list[str]]:
        if qtype_name == "choice":
            if isinstance(criteria, dict):
                labels = list(criteria.keys())
                rendered = [f"{k}: {v}" if v else str(k) for k, v in criteria.items()]
            else:
                labels = [str(x) for x in (criteria or [])]
                rendered = list(labels)
            return labels, rendered
        if qtype_name == "score":
            items = list(criteria or [])
            labels = [str(x) for x in items]
            rendered = [f"level {i}: {c}" for i, c in enumerate(items)]
            return labels, rendered
        crit = criteria if isinstance(criteria, dict) else {}
        f_txt = crit.get("false") or "no, the statement does not hold"
        t_txt = crit.get("true") or "yes, the statement holds"
        return ["false", "true"], [f"false: {f_txt}", f"true: {t_txt}"]

    def _build_sequence(self, qtype_name: str, instructions: str, rendered_opts: list[str], state: str) -> tuple[list[int], list[int]]:
        ins_clean = instructions.replace(self.mask_str, " ")
        head_ids = self._encode_raw(f"{qtype_name} question: {ins_clean}")

        opt_chunks: list[list[int]] = []
        for opt in rendered_opts:
            opt_clean = opt.replace(self.mask_str, " ")
            toks = self._encode_raw(f" {opt_clean}")[:48]
            opt_chunks.append([self.mask_id] + toks)

        opt_budget = self.head_max_len - sum(len(o) for o in opt_chunks)
        if opt_budget < 16:
            per = max(4, (self.head_max_len - 16) // max(1, len(opt_chunks)))
            opt_chunks = [o[:per] for o in opt_chunks]
            opt_budget = self.head_max_len - sum(len(o) for o in opt_chunks)

        head_ids = head_ids[: max(8, opt_budget)]
        ids = [self.cls_id] + head_ids + [self.sep_id]
        marker_pos: list[int] = []
        for chunk in opt_chunks:
            marker_pos.append(len(ids))
            ids.extend(chunk)
        ids.append(self.sep_id)

        room = max(0, self.max_len - len(ids) - 1)
        state_clean = state.replace(self.mask_str, " ")
        state_ids = self._encode_raw(state_clean)[:room]
        ids.extend(state_ids)
        ids.append(self.sep_id)
        return ids, marker_pos

    def _predict(self, qtype_name: str, instructions: str, criteria: dict[str, str] | list[str] | None, state: str) -> DecisionOutput:
        qtype_id = QTYPES[qtype_name]
        labels, rendered = self._render_options(qtype_name, criteria)
        ids, mpos = self._build_sequence(qtype_name, instructions, rendered, state)

        feed: dict[str, np.ndarray] = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "marker_pos": np.array([mpos], dtype=np.int64),
            "marker_mask": np.ones((1, len(mpos)), dtype=bool),
        }
        if "qtype" in self.input_names:
            feed["qtype"] = np.array([qtype_id], dtype=np.int64)

        t0 = time.perf_counter()
        outputs = self.session.run(None, feed)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        logits = np.asarray(outputs[0][0], dtype=np.float32)[: len(labels)]
        temp = float(self.temperatures[qtype_id]) if qtype_id < len(self.temperatures) else 1.0
        temp = max(temp, 1e-4)
        probs = _softmax(logits / temp)

        escalate_prob = 0.0
        if len(outputs) > 1:
            act_arr = np.asarray(outputs[1][0], dtype=np.float32)
            if act_arr.size >= 2:
                escalate_prob = float(_softmax(act_arr)[1])

        best_idx = int(np.argmax(probs))
        prob_map = {labels[i]: round(float(probs[i]), 4) for i in range(len(labels))}
        return DecisionOutput(
            decision_type=qtype_name,
            chosen=labels[best_idx],
            probabilities=prob_map,
            confidence=round(float(probs[best_idx]), 4),
            escalate_prob=round(escalate_prob, 4),
            should_escalate=(escalate_prob >= self.escalate_threshold),
            latency_ms=latency_ms,
            raw_logits=[round(float(x), 4) for x in logits],
            engine_name=self.engine_name,
        )

    def decide_choice(self, state: str, instructions: str, criteria: dict[str, str] | list[str]) -> DecisionOutput:
        return self._predict("choice", instructions, criteria, state)

    def decide_noul(self, state: str, instructions: str, criteria: dict[str, str] | None = None) -> DecisionOutput:
        return self._predict("noul", instructions, criteria, state)

    def decide_score(self, state: str, instructions: str, criteria: list[str]) -> DecisionOutput:
        return self._predict("score", instructions, criteria, state)


class DeterministicSimEngine:
    """Fast zero-overhead System 1 simulator for instant testing and dry-runs."""

    def __init__(self, forced_escalate: bool = False, forced_confidence: float = 0.94) -> None:
        self.forced_escalate = forced_escalate
        self.forced_confidence = forced_confidence
        self.engine_name = "simulated_system1"

    def decide_choice(self, state: str, instructions: str, criteria: dict[str, str] | list[str]) -> DecisionOutput:
        t0 = time.perf_counter()
        labels = list(criteria.keys()) if isinstance(criteria, dict) else [str(x) for x in criteria]
        chosen = labels[0]
        lower_state = state.lower()

        # 1. Match active granular substep first
        if "substep_label='abrir google'" in lower_state:
            if "goto_google" in labels:
                chosen = "goto_google"
        elif "substep_label='digitar tópico na busca'" in lower_state:
            if "type_search" in labels:
                chosen = "type_search"
        elif "substep_label='acessar wikipedia'" in lower_state:
            if "click_wikipedia" in labels:
                chosen = "click_wikipedia"
        elif "substep_label='rolar para ler restante do texto'" in lower_state:
            if "scroll_page" in labels:
                chosen = "scroll_page"
        elif "substep_label='coletar e salvar texto'" in lower_state:
            if "extract_and_save" in labels:
                chosen = "extract_and_save"
        elif "substep_label='abrir nova aba'" in lower_state:
            if "open_new_tab" in labels:
                chosen = "open_new_tab"
        # 2. Fallback to DOM state heuristics
        elif "url=about:blank" in lower_state or "blank tab (about:blank)" in lower_state:
            if "goto_google" in labels:
                chosen = "goto_google"
            elif "goto_wikipedia" in labels:
                chosen = "goto_wikipedia"
        elif ("url=https://www.google.com " in lower_state or "wikipedia main page" in lower_state):
            if "type_search" in labels:
                chosen = "type_search"
            elif "search_wikipedia" in labels:
                chosen = "search_wikipedia"
        elif "google.com/search" in lower_state and "click_wikipedia" in labels:
            chosen = "click_wikipedia"
        elif "wikipedia search results" in lower_state and "click_link_1" in labels:
            chosen = "click_link_1"
        elif ("already extracted and saved" in lower_state or "extraction finished and saved" in lower_state) and "open_new_tab" in labels:
            chosen = "open_new_tab"
        elif "we need to scroll down first" in lower_state and "scroll_page" in labels:
            chosen = "scroll_page"
        elif "paragraphs on page:" in lower_state:
            ep = next((lbl for lbl in labels if lbl.startswith("extract_p")), None)
            if ep:
                chosen = ep
        elif ("wikipedia.org" in lower_state or "currently visible text on screen" in lower_state) and "more text below" in lower_state and "scroll_page" in labels:
            chosen = "scroll_page"
        elif ("wikipedia.org" in lower_state or "currently visible text on screen" in lower_state) and "extract_and_save" in labels:
            chosen = "extract_and_save"
        elif "wikipedia.org" in lower_state and "scrolled_to_bottom=false" in lower_state and "scroll_page" in labels:
            chosen = "scroll_page"
        elif "wikipedia.org" in lower_state and "scrolled_to_bottom=true" in lower_state and "extract_and_save" in labels:
            chosen = "extract_and_save"

        rem = max(0.0, 1.0 - self.forced_confidence)
        other = round(rem / max(1, len(labels) - 1), 4)
        probs = {lbl: (self.forced_confidence if lbl == chosen else other) for lbl in labels}
        latency = round((time.perf_counter() - t0) * 1000.0 + 0.4, 2)

        return DecisionOutput(
            decision_type="choice",
            chosen=chosen,
            probabilities=probs,
            confidence=self.forced_confidence,
            escalate_prob=0.95 if self.forced_escalate else 0.02,
            should_escalate=self.forced_escalate,
            latency_ms=latency,
            raw_logits=[2.5 if lbl == chosen else -1.0 for lbl in labels],
            engine_name=self.engine_name,
        )

    def decide_noul(self, state: str, instructions: str, criteria: dict[str, str] | None = None) -> DecisionOutput:
        t0 = time.perf_counter()
        ok = "action_ok=true" in state.lower()
        chosen = "true" if ok else "false"
        probs = {"false": 0.05 if ok else 0.95, "true": 0.95 if ok else 0.05}
        return DecisionOutput(
            decision_type="noul",
            chosen=chosen,
            probabilities=probs,
            confidence=0.95,
            escalate_prob=0.01,
            should_escalate=False,
            latency_ms=round((time.perf_counter() - t0) * 1000.0 + 0.2, 2),
            raw_logits=[-2.0, 2.0] if ok else [2.0, -2.0],
            engine_name=self.engine_name,
        )

    def decide_score(self, state: str, instructions: str, criteria: list[str]) -> DecisionOutput:
        chosen = criteria[-1] if criteria else "0"
        return DecisionOutput(
            decision_type="score",
            chosen=chosen,
            probabilities={c: (1.0 if c == chosen else 0.0) for c in criteria},
            confidence=1.0,
            escalate_prob=0.0,
            should_escalate=False,
            latency_ms=0.2,
            raw_logits=[1.0 for _ in criteria],
            engine_name=self.engine_name,
        )


def load_active_text_engine(workspace_root: Path | str = ".") -> LayaONNXEngine:
    """Load the active Text/DOM ONNX model configured in config/active_models.json."""
    root = Path(workspace_root)
    cfg_path = root / "config" / "active_models.json"
    if not cfg_path.exists():
        raise FileNotFoundError("config/active_models.json não encontrado")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    t_info = cfg.get("text_model")
    if not t_info or not t_info.get("path"):
        raise ValueError("Nenhum text_model ativo em config/active_models.json")
    return LayaONNXEngine(Path(t_info["path"]))


def load_text_engine(workspace_root: Path | str = ".", candidate_id: str | None = None) -> LayaONNXEngine:
    """Load a specific cached Text/DOM ONNX model by candidate_id, or fall back to active_models.json."""
    if candidate_id:
        model_dir = Path(workspace_root) / "models_cache" / candidate_id
        if not model_dir.exists():
            raise FileNotFoundError(f"Modelo em cache não encontrado: {model_dir}")
        return LayaONNXEngine(model_dir)
    return load_active_text_engine(workspace_root)


class LayaVisionONNXEngine:
    """Split vision.onnx + text_head.onnx System 1 inference engine."""

    def __init__(self, model_dir: Path | str) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "vlm_agent_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.image_size = int(cfg.get("image_size", 512))
        self.temperatures = list(cfg.get("temperature", [1.0, 1.0, 1.0]))

        v_path = self.model_dir / "vision.onnx"
        h_path = self.model_dir / "text_head.onnx"
        if not v_path.exists() or not h_path.exists():
            raise FileNotFoundError(f"vision.onnx / text_head.onnx não encontrados em {self.model_dir}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.vision_sess = ort.InferenceSession(str(v_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.head_sess = ort.InferenceSession(str(h_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.engine_name = "laya_vision_onnx"

    def decide_choice_image(
        self,
        image: Any,
        state: str,
        instructions: str,
        criteria: dict[str, str] | list[str],
    ) -> DecisionOutput:
        labels = list(criteria.keys()) if isinstance(criteria, dict) else [str(x) for x in criteria]
        k = len(labels)

        arr = np.asarray(image.convert("RGB").resize((self.image_size, self.image_size)), dtype=np.float32) / 255.0
        pixel_values = arr.transpose(2, 0, 1)[None, None, ...]
        pixel_mask = np.ones((1, 1, self.image_size, self.image_size), dtype=bool)

        t0 = time.perf_counter()
        v_out = self.vision_sess.run(None, {"pixel_values": pixel_values, "pixel_attention_mask": pixel_mask})

        # Deterministic bounded token encoding when tokenizer.json is not bundled
        raw_bytes = [b + 100 for b in f"{instructions} {state}".encode("utf-8")[:96]]
        ids = [1] + raw_bytes + [2]
        mpos = [min(1 + i * 2, len(ids) - 1) for i in range(k)]

        h_feed = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "marker_pos": np.array([mpos], dtype=np.int64),
            "marker_mask": np.ones((1, k), dtype=bool),
            "qtype": np.array([0], dtype=np.int64),
            "image_hidden_states": np.asarray(v_out[0], dtype=np.float32),
            "option_span": np.array([[1, min(9, len(ids) - 1)]], dtype=np.int64),
        }
        h_out = self.head_sess.run(None, h_feed)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        logits = np.asarray(h_out[0][0], dtype=np.float32)[:k]
        temp = max(float(self.temperatures[0]) if self.temperatures else 1.0, 1e-4)
        probs = _softmax(logits / temp)
        best = int(np.argmax(probs))
        return DecisionOutput(
            decision_type="choice",
            chosen=labels[best],
            probabilities={labels[i]: round(float(probs[i]), 4) for i in range(k)},
            confidence=round(float(probs[best]), 4),
            escalate_prob=0.0,
            should_escalate=False,
            latency_ms=latency_ms,
            raw_logits=[round(float(x), 4) for x in logits],
            engine_name=self.engine_name,
        )


def load_active_vision_engine(workspace_root: Path | str = ".") -> LayaVisionONNXEngine:
    """Load the active Vision ONNX model configured in config/active_models.json."""
    root = Path(workspace_root)
    cfg_path = root / "config" / "active_models.json"
    if not cfg_path.exists():
        raise FileNotFoundError("config/active_models.json não encontrado")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    v_info = cfg.get("vision_model")
    if not v_info or not v_info.get("path"):
        raise ValueError("Nenhum vision_model ativo em config/active_models.json")
    return LayaVisionONNXEngine(Path(v_info["path"]))
