"""Streaming full-prompt entropy pooling, including across prefill chunks."""
import torch


class EntropyPool:
    def __init__(self):
        self.maximum = self.mass = self.weighted = None
        self.tokens = 0

    @torch.inference_mode()
    def update(self, hidden, lm_head, batch_tokens=64):
        if hidden.ndim != 2 or not len(hidden) or batch_tokens < 1:
            raise ValueError('Expected nonempty token hidden states and positive chunk size')
        for chunk in hidden.split(batch_tokens):
            lp = torch.log_softmax(lm_head(chunk).float(), dim=-1)
            entropy = -(lp.exp() * lp).sum(-1)
            if not torch.isfinite(entropy).all():
                raise ValueError('Nonfinite token entropy')
            maximum = entropy.max()
            weight = (entropy - maximum).exp()
            mass = weight.sum()
            weighted = (chunk.float() * weight[:, None]).sum(0)
            if self.maximum is None:
                self.maximum, self.mass, self.weighted = maximum, mass, weighted
            else:
                new_max = torch.maximum(self.maximum, maximum)
                old_scale = (self.maximum - new_max).exp()
                new_scale = (maximum - new_max).exp()
                self.mass = self.mass * old_scale + mass * new_scale
                self.weighted = self.weighted * old_scale + weighted * new_scale
                self.maximum = new_max
            self.tokens += len(chunk)

    def feature(self):
        if not self.tokens:
            raise ValueError('No prompt features collected')
        return self.weighted / self.mass


class TrainedEntropyPredictor:
    """Load the supplied artifact without modifying it or importing its pipeline."""
    def __init__(self, model_directory, device='cpu'):
        from pathlib import Path
        import importlib.util
        directory = Path(model_directory)
        spec = importlib.util.spec_from_file_location('_pd_egtp_head', directory / 'head.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        checkpoint = torch.load(directory / 'mlp_head.pt', map_location='cpu', weights_only=True)
        self.input_dim = checkpoint['input_dim']
        self.head = module.EGTPHead(self.input_dim, checkpoint['config']['bins'],
                                   tuple(checkpoint['target_range']))
        self.head.load_state_dict(checkpoint['state_dict'], strict=True)
        self.head = self.head.to(device).eval()

    @torch.inference_mode()
    def predict(self, feature):
        if feature.ndim != 1 or feature.numel() != self.input_dim:
            raise ValueError('Prediction feature dimension does not match trained artifact')
        device = next(self.head.parameters()).device
        value = self.head(feature.to(device=device, dtype=torch.float32).unsqueeze(0))[1]
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite length prediction')
        return max(0, int(torch.ceil(value).item()))
