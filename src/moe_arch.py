import json
import os
import gc
import platform
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

EXPERT_NAMES = [
    "E0: Language & Planning",
    "E1: Shell Cmdlets & Flags",
    "E2: Paths, Pipes & Wildcards",
    "E3: Terminal Stdout/Stderr",
]
HF_WEIGHTS_REPO = "AmbarishP24/Agentic-Micro-MoE"

def get_os_shell_tag() -> str:
    return "windows_powershell" if platform.system() == "Windows" else "linux_bash"


def build_system_prompt(os_tag: str = None) -> str:
    shell_env = os_tag or get_os_shell_tag()
    return (
        f"You are Micro-MoE, an autonomous local terminal agent running on <os>{shell_env}</os>. "
        "To inspect files, search, copy, move, duplicate, delete, organize folders, launch apps, "
        "or check PC hardware stats, generate a single native terminal command inside XML tags:\n"
        "<terminal>command_here</terminal>\n"
        "Default working directory for file tasks is 'demo_workspace'. "
        "Wait for <output>...</output> from the terminal before deciding the next command or giving a concise final summary. "
        "For general conceptual questions that do not require terminal execution, reply directly without tags."
    )


class MoERoutingContext:
    def __init__(self):
        self.reset()

    def reset(self):
        self.role_targets = None
        self.use_sequential = False
        self.record_telemetry = False
        self.aux_losses = []
        self.z_losses = []
        self.role_losses = []
        self.layer_counts = []
        self.telemetry = {}


class ExpertSwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoEMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_experts=4, top_k=2, layer_idx=0, ctx=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.layer_idx = layer_idx
        self.ctx = ctx

        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList([
            ExpertSwiGLU(hidden_size, intermediate_size) for _ in range(num_experts)
        ])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, H = hidden_states.shape
        N = B * T
        x_flat = hidden_states.reshape(N, H)

        router_logits = self.router(x_flat).float()
        router_probs = F.softmax(router_logits, dim=-1)

        top_k_weights, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        if self.ctx is not None and (self.training or self.ctx.record_telemetry):
            expert_mask = F.one_hot(top_k_indices, num_classes=self.num_experts).float()
            tokens_per_expert = expert_mask.sum(dim=1).mean(dim=0)
            router_prob_per_expert = router_probs.mean(dim=0)
            aux_loss = self.num_experts * torch.sum(tokens_per_expert * router_prob_per_expert)
            z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()

            if self.training:
                self.ctx.aux_losses.append(aux_loss)
                self.ctx.z_losses.append(z_loss)
                self.ctx.layer_counts.append(tokens_per_expert.detach())
                if self.ctx.role_targets is not None:
                    flat_targets = self.ctx.role_targets.reshape(-1)
                    if flat_targets.shape[0] == N:
                        role_loss = F.cross_entropy(router_logits, flat_targets, ignore_index=-100)
                        self.ctx.role_losses.append(role_loss)

            if self.ctx.record_telemetry:
                self.ctx.telemetry[self.layer_idx] = {
                    "top1": top_k_indices[:, 0].view(B, T).detach().cpu(),
                    "top2": top_k_indices[:, 1].view(B, T).detach().cpu(),
                    "weights": top_k_weights.view(B, T, self.top_k).detach().cpu(),
                    "expert_counts": tokens_per_expert.detach().cpu(),
                }

        out_flat = torch.zeros_like(x_flat)
        if self.ctx is not None and self.ctx.use_sequential:
            for idx in range(N):
                for k in range(self.top_k):
                    exp_id = int(top_k_indices[idx, k].item())
                    w = top_k_weights[idx, k].to(x_flat.dtype)
                    out_flat[idx] = out_flat[idx] + w * self.experts[exp_id](x_flat[idx : idx + 1]).squeeze(0)
        else:
            flat_expert_ids = top_k_indices.reshape(-1)
            flat_weights = top_k_weights.reshape(-1, 1).to(x_flat.dtype)
            token_ids = torch.arange(N, device=x_flat.device).repeat_interleave(self.top_k)

            sorted_expert_ids, perm = torch.sort(flat_expert_ids)
            sorted_token_ids = token_ids[perm]
            sorted_weights = flat_weights[perm]

            gathered_x = x_flat[sorted_token_ids]
            expert_outputs = torch.empty_like(gathered_x)

            counts = torch.bincount(sorted_expert_ids, minlength=self.num_experts).tolist()
            offset = 0
            for exp_id, count in enumerate(counts):
                if count > 0:
                    chunk = gathered_x[offset : offset + count]
                    out_chunk = self.experts[exp_id](chunk).to(expert_outputs.dtype)
                    expert_outputs[offset : offset + count] = out_chunk
                    offset += count

            weighted_outputs = (expert_outputs * sorted_weights).to(out_flat.dtype)
            out_flat.index_add_(0, sorted_token_ids, weighted_outputs)

        return out_flat.view(B, T, H)


def replace_layers_with_moe(
    model,
    moe_layer_indices: list,
    num_experts: int = 4,
    top_k: int = 2,
    copy_pretrained_weights: bool = False,
    noise_std: float = 0.002,
) -> MoERoutingContext:
    ctx = MoERoutingContext()
    cfg = model.config

    for idx in moe_layer_indices:
        dense_mlp = model.model.layers[idx].mlp
        moe_mlp = SparseMoEMLP(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            layer_idx=idx,
            ctx=ctx,
        )
        nn.init.normal_(moe_mlp.router.weight, mean=0.0, std=0.02)

        if copy_pretrained_weights:
            with torch.no_grad():
                for e_idx, expert in enumerate(moe_mlp.experts):
                    expert.gate_proj.weight.copy_(dense_mlp.gate_proj.weight)
                    expert.up_proj.weight.copy_(dense_mlp.up_proj.weight)
                    expert.down_proj.weight.copy_(dense_mlp.down_proj.weight)
                    if e_idx > 0 and noise_std > 0:
                        expert.gate_proj.weight.add_(torch.randn_like(expert.gate_proj.weight) * noise_std)
                        expert.up_proj.weight.add_(torch.randn_like(expert.up_proj.weight) * noise_std)

        model.model.layers[idx].mlp = moe_mlp

    return ctx


def count_moe_parameters(model, moe_layer_indices: list, num_experts: int = 4, top_k: int = 2):
    total_params = sum(p.numel() for p in model.parameters())
    sample_expert = model.model.layers[moe_layer_indices[0]].mlp.experts[0]
    params_per_expert = sum(p.numel() for p in sample_expert.parameters())
    inactive_params = len(moe_layer_indices) * (num_experts - top_k) * params_per_expert
    active_params = total_params - inactive_params
    return total_params, active_params


def get_best_device():
    if torch.cuda.is_available():
        try:
            major, _ = torch.cuda.get_device_capability(0)
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if major >= 6 and total_vram_gb >= 2.2:
                a = torch.randn((16, 16), device="cuda", dtype=torch.float16)
                _ = (a @ a).cpu()
                name = torch.cuda.get_device_name(0)
                return torch.device("cuda"), torch.float16, f"CUDA GPU ({name}, {total_vram_gb:.1f} GB VRAM)"
            name = torch.cuda.get_device_name(0)
            return torch.device("cpu"), torch.float32, f"CPU (Auto-fallback from {name} {total_vram_gb:.1f}GB)"
        except Exception as exc:
            return torch.device("cpu"), torch.float32, f"CPU (CUDA fallback: {exc})"
    return torch.device("cpu"), torch.float32, "CPU (Multi-threaded FP32)"

HF_WEIGHTS_REPO = "AmbarishP24/Agentic-Micro-MoE"
def load_micro_moe(weights_dir: str):
    moe_cfg_path = os.path.join(weights_dir, "moe_config.json")
    weights_path = os.path.join(weights_dir, "model_fp16.pt")

    if not os.path.exists(moe_cfg_path):
        raise FileNotFoundError(f"Missing moe_config.json in '{weights_dir}'.")

    # Auto-fetch model_fp16.pt from Hugging Face Hub on fresh machines
    if not os.path.exists(weights_path):
        print(f"Downloading trained Micro-MoE weights from Hugging Face ({HF_WEIGHTS_REPO})...")
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id=HF_WEIGHTS_REPO,
            filename="model_fp16.pt",
            local_dir=weights_dir,
        )

    # Sanitize transformers 5.x -> 4.x tokenizer_config.json compatibility
    tok_cfg_path = os.path.join(weights_dir, "tokenizer_config.json")
    if os.path.exists(tok_cfg_path):
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)
        if isinstance(tok_cfg.get("extra_special_tokens"), list):
            tok_cfg.pop("extra_special_tokens")
            with open(tok_cfg_path, "w", encoding="utf-8") as f:
                json.dump(tok_cfg, f, indent=2)

    with open(moe_cfg_path, "r", encoding="utf-8") as f:
        moe_cfg = json.load(f)

    device, dtype, device_label = get_best_device()
    tokenizer = AutoTokenizer.from_pretrained(weights_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(weights_dir, local_files_only=True)

    model = AutoModelForCausalLM.from_config(config)
    ctx = replace_layers_with_moe(
        model,
        moe_layer_indices=moe_cfg["moe_layer_indices"],
        num_experts=moe_cfg["num_experts"],
        top_k=moe_cfg["top_k"],
        copy_pretrained_weights=False,
    )

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    gc.collect()

    # Compute exact MoE active/total params BEFORE dynamic INT8 packs nn.Linear weights
    total_p, active_p = count_moe_parameters(
        model, moe_cfg["moe_layer_indices"], moe_cfg["num_experts"], moe_cfg["top_k"]
    )
    moe_cfg["total_params"] = total_p
    moe_cfg["active_params"] = active_p

    model.to(device=device, dtype=dtype)
    model.eval()

    if device.type == "cpu":
        torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
        gc.collect()
        device_label = "CPU (Dynamic INT8 In-Place)"

    return model, tokenizer, ctx, moe_cfg, device, dtype, device_label