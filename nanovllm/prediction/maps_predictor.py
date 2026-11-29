"""MAPS SP + one-sided conformal UAC; no GPU imports until model loading.

The prompt below is an implementation template, not a verbatim paper prompt.
Prediction always concerns TOTAL output tokens, never remaining tokens.
"""
from collections import deque
from dataclasses import dataclass
import math
import re


def prediction_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be nonempty text')
    return (f'Input request:\n{prompt}\n\n'
            'Estimate the maximum number of output tokens that the target language '
            'models would generate in response to the input request. '
            'Do not answer the request. Return only a nonnegative decimal integer.\n'
            'Output token count: ')


def token_count(value):
    if type(value) is not int or value < 0:
        raise ValueError('token counts must be nonnegative integers')
    return value


def parse_prediction(text):
    if not re.fullmatch(r'[0-9]{1,9}', text.strip()):
        raise ValueError('predictor must return only a decimal token count')
    return int(text.strip())


def training_target(observations):
    """Require uncensored, unique model/temperature observations for one prompt."""
    if not observations:
        raise ValueError('at least one observation is required')
    seen, lengths = set(), []
    for item in observations:
        key = (item['model'], item['temperature'])
        if not isinstance(key[0], str) or not key[0]:
            raise ValueError('model identity is required')
        if isinstance(key[1], bool) or not isinstance(key[1], (int, float)) or not math.isfinite(key[1]) or key[1] < 0:
            raise ValueError('invalid temperature')
        if key in seen:
            raise ValueError('duplicate model/temperature observation')
        seen.add(key)
        if item.get('finish_reason') not in ('eos', 'stop'):
            raise ValueError('truncated or unknown-length generations cannot be exact labels')
        lengths.append(token_count(item['output_tokens']))
    return max(lengths)


def training_example(tokenizer, prompt, target, max_length):
    """Only supervise the numeric answer and EOS; never silently truncate prompts."""
    prefix = tokenizer.encode(prediction_prompt(prompt), add_special_tokens=True)
    answer = tokenizer.encode(str(token_count(target)), add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError('predictor tokenizer requires EOS')
    answer.append(tokenizer.eos_token_id)
    if len(prefix) + len(answer) > max_length:
        raise ValueError('training example exceeds max_length')
    return dict(input_ids=prefix + answer, attention_mask=[1] * (len(prefix) + len(answer)),
                labels=[-100] * len(prefix) + answer)


class UpperBoundCalibrator:
    """Recent completed requests; finite-sample rank, not interpolated percentile.

Insufficient samples produce infinity. A caller can use a known enforced output
cap as cold-start fallback. Coverage under distribution drift is not guaranteed.
"""
    def __init__(self, alpha=0.1, window_size=500):
        if not 0 < alpha < 1 or type(window_size) is not int or window_size < 1:
            raise ValueError('invalid calibration configuration')
        self.alpha = alpha
        self.scores = deque(maxlen=window_size)

    def observe(self, predicted, actual):
        self.scores.append(max(0, token_count(actual) - token_count(predicted)))

    def correction(self):
        n = len(self.scores)
        rank = math.ceil((n + 1) * (1 - self.alpha))
        return math.inf if rank > n else sorted(self.scores)[rank - 1]

    def upper(self, predicted):
        return token_count(predicted) + self.correction()


@dataclass(frozen=True)
class LengthEstimate:
    predicted: int
    upper: int
    calibration_samples: int
    cold_start: bool


class MapsPredictor:
    """Backend callable: prediction instruction -> numeric response text.

Use estimate(prompt, output_cap=...) from PD; pass an explicitly enforced NEW
token cap, avoiding the different max_tokens conventions in existing paths.
predict(seq) is compatible with the existing LengthPredictor protocol and
returns a raw point estimate. Online calibration feedback remains explicit.
"""
    def __init__(self, backend, *, calibrator=None, serving_tokenizer=None):
        self.backend = backend
        self.calibrator = calibrator or UpperBoundCalibrator()
        self.serving_tokenizer = serving_tokenizer

    def point(self, prompt):
        return parse_prediction(self.backend(prediction_prompt(prompt)))

    def predict(self, seq):
        if self.serving_tokenizer is None:
            raise ValueError('Sequence adapter requires the serving model tokenizer')
        prompt = self.serving_tokenizer.decode(seq.token_ids[:seq.num_prompt_tokens],
                                               skip_special_tokens=False)
        return self.point(prompt)

    def estimate(self, prompt, *, output_cap):
        token_count(output_cap)
        predicted = self.point(prompt)
        upper = self.calibrator.upper(predicted)
        return LengthEstimate(predicted, min(output_cap, upper), len(self.calibrator.scores),
                              math.isinf(upper))

    def observe_completion(self, estimate, actual_output_tokens):
        # Keep the original, unclipped point prediction as the residual reference.
        self.calibrator.observe(estimate.predicted, actual_output_tokens)


class HFNumericBackend:
    """Explicit local trained LoRA adapter; no implicit model download or fallback."""
    def __init__(self, base_model, adapter, *, device='cpu', max_input_tokens=4096,
                 max_new_tokens=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        if max_input_tokens < 1 or max_new_tokens < 1:
            raise ValueError('token limits must be positive')
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=True)
        self.model = PeftModel.from_pretrained(model, adapter, local_files_only=True).to(device).eval()
        self.max_input_tokens, self.max_new_tokens = max_input_tokens, max_new_tokens

    def __call__(self, text):
        inputs = self.tokenizer(text, return_tensors='pt')
        length = inputs.input_ids.shape[1]
        context = getattr(self.model.config, 'max_position_embeddings', None)
        if length > self.max_input_tokens or (context and length + self.max_new_tokens > context):
            raise ValueError('prediction input exceeds context budget')
        inputs = inputs.to(next(self.model.parameters()).device)
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                         max_new_tokens=self.max_new_tokens,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(result[0, length:], skip_special_tokens=True)
