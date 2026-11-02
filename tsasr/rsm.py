import torch
import torch.nn.functional as F


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(y_t | y_<t, x, r) for each position; positions with target -100 get 0."""
    logp = F.log_softmax(logits.float(), dim=-1)
    safe = targets.clamp(min=0)
    return logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * (targets != -100)


def transcript_score(logits: torch.Tensor, targets: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
    """q_theta(y | x, r): mean per-token log-prob over text tokens only. Returns shape (B,)."""
    lp = token_logprobs(logits, targets) * text_mask
    return lp.sum(-1) / text_mask.sum(-1).clamp(min=1)


def rsm_loss(q_target: torch.Tensor, q_interf: torch.Tensor, margin: float, valid: torch.Tensor) -> torch.Tensor:
    """mean over valid items of max(0, m - q_i + q_j). `valid` is False where y_i == y_j."""
    hinge = F.relu(margin - q_target + q_interf) * valid
    return hinge.sum() / valid.sum().clamp(min=1)
