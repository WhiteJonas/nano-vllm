"""Load the trained head; inputs are full-prompt entropy-pooled features."""
from pathlib import Path
import torch
from head import EGTPHead

def load_predictor(device="cpu"):
    checkpoint = torch.load(Path(__file__).with_name("mlp_head.pt"), map_location="cpu", weights_only=True)
    head = EGTPHead(checkpoint["input_dim"], checkpoint["config"]["bins"], tuple(checkpoint["target_range"]))
    head.load_state_dict(checkpoint["state_dict"])
    return head.to(device).eval()

@torch.inference_mode()
def predict_lengths(head, features):
    device = next(head.parameters()).device
    if features.ndim == 1:
        features = features.unsqueeze(0)
    return head(features.to(device=device, dtype=torch.float32))[1]
