import json
import math

from .metrics import iou
from .schema import normalize_xyxy, unique_object


MODEL_IDS = {"dino": "IDEA-Research/grounding-dino-tiny", "owlv2": "google/owlv2-base-patch16-ensemble", "qwen": "Qwen/Qwen3-VL-2B-Instruct"}
MLX_QWEN_ID = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
PROMPTS = {"dino": "a butterfly. a moth.", "owlv2": "a photo of a butterfly|a photo of a moth", "qwen": "Locate every adult butterfly and adult moth visible in this image. Treat butterflies and moths as a single class. Exclude caterpillars, pupae, eggs, and other insects. Draw one tight bounding box around the full visible body, wings, antennae and legs of each individual, including partially visible individuals. Return ONLY a JSON array. Each object must have exactly a bbox_2d key with [xmin, ymin, xmax, ymax] integers from 0 to 1000 relative to image width and height. Return [] if no target exists. Do not include prose or markdown."}


def nms(boxes, scores, threshold):
    order = sorted(range(len(boxes)), key=lambda index: (-scores[index], index))
    kept = []
    for index in order:
        if all(iou(boxes[index], boxes[other]) <= threshold for other in kept):
            kept.append(index)
    return kept


def parse_qwen(text):
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = stripped.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    values = json.loads(stripped, object_pairs_hook=unique_object)
    if not isinstance(values, list):
        raise ValueError("Qwen response must be a JSON array")
    boxes = []
    for value in values:
        if not isinstance(value, dict) or "bbox_2d" not in value or set(value) - {"bbox_2d", "label"}:
            raise ValueError("Qwen object must contain bbox_2d and an optional label")
        if "label" in value and not isinstance(value["label"], str):
            raise ValueError("Qwen label must be a string when present")
        xyxy = value["bbox_2d"]
        if not isinstance(xyxy, list) or len(xyxy) != 4:
            raise ValueError("Qwen bbox_2d must have four coordinates")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1000 for v in xyxy):
            raise ValueError("Qwen coordinates must be finite numbers in [0, 1000]")
        boxes.append(normalize_xyxy(xyxy, 1000, 1000))
    return boxes


class MLXRunner:
    def __init__(self, config):
        from pathlib import Path
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import prepare_inputs

        self.config = config
        self.mx = mx
        self.generate = generate
        self.prepare_inputs = prepare_inputs
        mx.random.seed(config["seed"])
        mx.set_memory_limit(6 * 1024 ** 3)
        mx.set_cache_limit(512 * 1024 ** 2)
        path = Path(snapshot_download(config["model_id"], revision=config["revision"], cache_dir=config["cache_dir"], local_files_only=config["offline"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"], max_workers=2))
        self.commit = path.name
        self.model, self.processor = load(str(path), trust_remote_code=False)
        model_config = json.loads((path / "config.json").read_text())
        self.prompt = apply_chat_template(self.processor, model_config, config["prompt"], num_images=1)

    def synchronize(self):
        self.mx.synchronize()

    def predict(self, image):
        inputs = self.prepare_inputs(self.processor, images=[image], prompts=self.prompt, image_token_index=getattr(self.model.config, "image_token_index", None), add_special_tokens=True)
        raw = {"input_shapes": {key: list(value.shape) for key, value in inputs.items() if hasattr(value, "shape")}}
        if "image_grid_thw" in inputs:
            raw["image_grid_thw"] = inputs["image_grid_thw"].tolist()
        values = dict(inputs)
        if "attention_mask" in values:
            values["mask"] = values.pop("attention_mask")
        output = self.generate(self.model, self.processor, self.prompt, max_tokens=self.config["max_new_tokens"], temperature=0.0, verbose=False, **values)
        self.synchronize()
        raw.update({"text": output.text, "generated_tokens": output.generation_tokens, "input_tokens": output.prompt_tokens, "last_token_id": output.token, "prompt_tokens_per_second": output.prompt_tps, "generation_tokens_per_second": output.generation_tps, "mlx_peak_memory_bytes": round(output.peak_memory * 1e9)})
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        if output.generation_tokens >= self.config["max_new_tokens"] and not tokenizer.stopping_criteria(output.token):
            return None, raw, "Qwen generation reached max_new_tokens without EOS"
        try:
            return parse_qwen(output.text), raw, None
        except (ValueError, TypeError, KeyError) as error:
            return None, raw, f"Invalid Qwen output: {error}"


class ModelRunner:
    def __init__(self, config):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Owlv2ForObjectDetection, Qwen3VLForConditionalGeneration

        self.config = config
        self.torch = torch
        self.kind = config["model"]
        self.device = config["device"]
        self.dtype = getattr(torch, config["dtype"])
        options = {"revision": config["revision"], "cache_dir": config["cache_dir"], "local_files_only": config["offline"]}
        model_id = config["model_id"]
        self.processor = AutoProcessor.from_pretrained(model_id, **options)
        load_options = {**options, "dtype": self.dtype, "low_cpu_mem_usage": True}
        if self.kind == "dino":
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, disable_custom_kernels=True, **load_options)
        elif self.kind == "owlv2":
            self.model = Owlv2ForObjectDetection.from_pretrained(model_id, **load_options)
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, attn_implementation="sdpa", device_map={"": self.device}, **load_options)
        self.model.to(self.device).eval()
        self.commit = getattr(self.model.config, "_commit_hash", None)

    def synchronize(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def predict(self, image):
        prompt = self.config["prompt"]
        if self.kind == "qwen":
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", max_pixels=self.config["max_side"] ** 2, min_pixels=4096).to(self.device)
            for key, value in inputs.items():
                if hasattr(value, "is_floating_point") and value.is_floating_point():
                    inputs[key] = value.to(self.dtype)
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, max_new_tokens=self.config["max_new_tokens"], do_sample=False, use_cache=True)
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            text = self.processor.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            raw = {"text": text, "generated_tokens": int(tokens.numel()), "input_tokens": int(inputs["input_ids"].shape[1]), "image_grid_thw": inputs["image_grid_thw"].cpu().tolist()}
            eos_ids = self.model.generation_config.eos_token_id
            eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
            if tokens.numel() >= self.config["max_new_tokens"] and int(tokens[-1]) not in eos_ids:
                return None, raw, "Qwen generation reached max_new_tokens without EOS"
            try:
                boxes = parse_qwen(text)
            except (ValueError, TypeError, KeyError) as error:
                return None, raw, f"Invalid Qwen output: {error}"
            return boxes, raw, None
        if self.kind == "dino":
            inputs = self.processor(images=image, text=prompt, return_tensors="pt", size={"shortest_edge": min(800, self.config["max_side"]), "longest_edge": self.config["max_side"]}).to(self.device)
        else:
            inputs = self.processor(images=image, text=[prompt.split("|")], return_tensors="pt").to(self.device)
        for key, value in inputs.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                inputs[key] = value.to(self.dtype)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        logits_valid = not self.torch.isnan(outputs.logits).any() and not self.torch.isposinf(outputs.logits).any() if self.kind == "dino" else self.torch.isfinite(outputs.logits).all()
        if not logits_valid or not self.torch.isfinite(outputs.pred_boxes).all():
            raise ValueError("Model produced nonfinite logits or boxes")
        if self.kind == "dino":
            result = self.processor.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=self.config["threshold"], text_threshold=self.config["text_threshold"], target_sizes=[(image.height, image.width)])[0]
            raw = {"pred_boxes_cxcywh": outputs.pred_boxes[0].float().cpu().tolist(), "max_token_scores": outputs.logits[0].sigmoid().max(dim=-1).values.float().cpu().tolist()}
        else:
            result = self.processor.post_process_object_detection(outputs=outputs, target_sizes=self.torch.tensor([(image.height, image.width)], device=self.device), threshold=self.config["threshold"])[0]
            raw = {"pred_boxes_cxcywh": outputs.pred_boxes[0].float().cpu().tolist(), "class_logits": outputs.logits[0].float().cpu().tolist(), "objectness_logits": outputs.objectness_logits[0].float().cpu().tolist()}
        raw["pixel_values_shape"] = list(inputs["pixel_values"].shape)
        raw["selected_boxes_xyxy"] = result["boxes"].float().cpu().tolist()
        raw["selected_scores"] = result["scores"].float().cpu().tolist()
        labels = result.get("text_labels", result.get("labels"))
        raw["selected_labels"] = labels.cpu().tolist() if hasattr(labels, "cpu") else labels
        boxes, scores, discarded = [], [], []
        for index, (xyxy, score) in enumerate(zip(raw["selected_boxes_xyxy"], raw["selected_scores"])):
            try:
                boxes.append(normalize_xyxy(xyxy, image.width, image.height))
                scores.append(score)
            except ValueError as error:
                discarded.append({"index": index, "reason": str(error)})
        kept = nms(boxes, scores, self.config["nms_threshold"])
        raw["discarded_degenerate_boxes"] = discarded
        raw["nms_kept_indices"] = kept
        return [boxes[index] for index in kept], raw, None
