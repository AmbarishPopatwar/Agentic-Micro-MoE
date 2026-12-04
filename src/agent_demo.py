import html
import re
import time
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from moe_arch import (
    EXPERT_NAMES,
    build_system_prompt,
    count_moe_parameters,
    get_os_shell_tag,
    load_micro_moe,
)
from terminal_runner import (
    execute_terminal_command,
    get_workspace_tree_markdown,
    seed_demo_workspace,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = str(PROJECT_ROOT / "model_weights")

EXPERT_COLORS = [
    ("#d6eaf8", "#1b4f72", "#3498db"),  # E0: Language & Planning
    ("#fdebd0", "#7e5109", "#e67e22"),  # E1: Shell Cmdlets & Flags
    ("#d5f5e3", "#145a32", "#2ecc71"),  # E2: Paths, Pipes & Wildcards
    ("#ebdef0", "#4a235a", "#9b59b6"),  # E3: Terminal Stdout/Stderr
]

seed_demo_workspace(reset=False)
OS_SHELL_TAG = get_os_shell_tag()
SYSTEM_PROMPT = build_system_prompt(OS_SHELL_TAG)

print("Loading Terminal-Execution Micro-MoE...")
model, tokenizer, ctx, moe_cfg, device, dtype, device_label = load_micro_moe(WEIGHTS_DIR)
total_p, active_p = count_moe_parameters(
    model, moe_cfg["moe_layer_indices"], moe_cfg["num_experts"], moe_cfg["top_k"]
)
total_p = moe_cfg.get("total_params", 729_400_000)
active_p = moe_cfg.get("active_params", 572_500_000)
print(
    f"Ready! {total_p/1e6:.1f}M Total | {active_p/1e6:.1f}M Active | "
    f"Shell: {OS_SHELL_TAG} | Device: {device_label}"
)


class StopOnTerminalEnd(StoppingCriteria):
    def __init__(self, tokenizer, start_len: int):
        self.tokenizer = tokenizer
        self.start_len = start_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_text = self.tokenizer.decode(input_ids[0, self.start_len:], skip_special_tokens=False)
        return "</terminal>" in gen_text


def parse_terminal_command(text: str):
    match = re.search(r"<terminal>\s*(.*?)\s*</terminal>", text, re.DOTALL)
    if not match:
        match = re.search(r"<terminal>\s*(.*)", text, re.DOTALL)
    if not match:
        return None
    cmd = match.group(1).strip()
    return cmd if cmd else None


@torch.no_grad()
def generate_turn(messages: list, max_new_tokens: int = 180, temperature: float = 0.1) -> str:
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    start_len = inputs["input_ids"].shape[1]

    ctx.record_telemetry = False
    stopping = StoppingCriteriaList([StopOnTerminalEnd(tokenizer, start_len)])

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.05),
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        stopping_criteria=stopping,
    )
    if temperature > 0.05:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    output_ids = model.generate(**gen_kwargs)
    return tokenizer.decode(output_ids[0, start_len:], skip_special_tokens=True).strip()


@torch.no_grad()
def inspect_moe_routing(messages: list):
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    user_marker = "<|im_start|>user\n"
    idx = full_text.find(user_marker)
    display_text = full_text[idx:] if idx != -1 else full_text

    inputs = tokenizer(display_text, return_tensors="pt", truncation=True, max_length=768).to(device)
    ctx.reset()
    ctx.record_telemetry = True
    _ = model(**inputs)
    ctx.record_telemetry = False

    last_moe_layer = max(ctx.telemetry.keys())
    layer_data = ctx.telemetry[last_moe_layer]
    top1 = layer_data["top1"][0].tolist()
    top2 = layer_data["top2"][0].tolist()
    weights = layer_data["weights"][0].tolist()
    token_ids = inputs["input_ids"][0].tolist()

    phase_counts = {
        "Generated Shell Code": np.zeros(4),
        "Terminal Output": np.zeros(4),
        "Natural Language": np.zeros(4),
    }

    legend_html = "<div style='display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;'>"
    for i, name in enumerate(EXPERT_NAMES):
        bg, fg, _ = EXPERT_COLORS[i]
        legend_html += (
            f"<span style='background:{bg}; color:{fg}; padding:4px 9px; "
            f"border-radius:6px; font-weight:700; font-size:12px;'>{name}</span>"
        )
    legend_html += "</div>"

    tokens_html = (
        "<div style='line-height:2.15; font-family:Consolas,monospace; font-size:13px; "
        "background:#ffffff; color:#111; padding:12px; border:1px solid #d5d8dc; "
        "border-radius:8px; max-height:360px; overflow-y:auto;'>"
    )

    in_terminal = False
    in_output = False
    running_text = ""

    for i, tid in enumerate(token_ids):
        tok_str = tokenizer.decode([tid], skip_special_tokens=False)
        if tok_str in ("<|im_start|>", "<|im_end|>"):
            continue

        running_text += tok_str
        if "<terminal>" in tok_str or running_text.endswith("<terminal>"):
            in_terminal = True
        if "<output>" in tok_str or running_text.endswith("<output>"):
            in_output = True

        e1, e2 = top1[i], top2[i]
        w1, w2 = weights[i][0], weights[i][1]

        if in_terminal:
            phase_counts["Generated Shell Code"][e1] += 1
        elif in_output:
            phase_counts["Terminal Output"][e1] += 1
        else:
            phase_counts["Natural Language"][e1] += 1

        bg, fg, _ = EXPERT_COLORS[e1]
        safe_tok = html.escape(tok_str).replace(" ", "&nbsp;").replace("\n", "<br>")
        tooltip = f"Layer {last_moe_layer} | Top-1: E{e1} ({w1*100:.0f}%) | Top-2: E{e2} ({w2*100:.0f}%)"
        tokens_html += (
            f"<span title='{tooltip}' style='background:{bg}; color:{fg}; "
            f"padding:2px 4px; margin:1.5px; border-radius:4px; border-bottom:2px solid {fg}; "
            f"cursor:help; display:inline-block;'>"
            f"{safe_tok}<sup style='font-size:9px; opacity:0.85;'>E{e1}</sup></span>"
        )

        if "</terminal>" in tok_str or running_text.endswith("</terminal>"):
            in_terminal = False
        if "</output>" in tok_str or running_text.endswith("</output>"):
            in_output = False

    tokens_html += "</div>"

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    phases = list(phase_counts.keys())
    x = np.arange(len(phases))
    bar_w = 0.19

    for e_idx in range(4):
        pcts = []
        for p in phases:
            total = phase_counts[p].sum()
            pcts.append((phase_counts[p][e_idx] / total * 100.0) if total > 0 else 0.0)
        ax.bar(
            x + (e_idx - 1.5) * bar_w,
            pcts,
            width=bar_w,
            label=EXPERT_NAMES[e_idx],
            color=EXPERT_COLORS[e_idx][2],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(phases, fontsize=10, fontweight="bold")
    ax.set_ylabel("Top-1 Routing Share (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Live MoE Functional Routing (Layer {last_moe_layer} | Top-2 Active)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    return legend_html + tokens_html, fig

def _build_followup_command(user_prompt: str, executed_cmds: list, last_stdout: str):
    """If Step 1 only listed files for a move/copy/duplicate/delete task, builds Step 2 command."""
    if not executed_cmds or not last_stdout or last_stdout == "(no stdout)":
        return None
    joined_cmds = " ".join(executed_cmds)
    # Only trigger if no write/move/copy/remove command has executed yet
    if any(v in joined_cmds for v in ("Move-Item", "Copy-Item", "Remove-Item", "Set-Content", "mv ", "cp ", "rm ")):
        return None

    p_low = user_prompt.lower()
    if not any(w in p_low for w in ("move", "copy", "make their copy", "duplicate", "remove", "delete")):
        return None

    from terminal_runner import repair_powershell_command
    return repair_powershell_command("Move-Item", user_prompt)

def run_agent_task(user_prompt: str, max_steps: int, temperature: float):
    if not user_prompt or not user_prompt.strip():
        return "<p>Enter a task above.</p>", "", None, get_workspace_tree_markdown()

    t_start = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt.strip()},
    ]

    trace_cards = [
        f"<div style='background:#eef2f7; padding:10px 14px; border-left:4px solid #2c3e50; "
        f"border-radius:6px; margin-bottom:10px;'><b>User Task ({html.escape(OS_SHELL_TAG)}):</b> "
        f"{html.escape(user_prompt.strip())}</div>"
    ]

    executed_cmds = []
    last_stdout = ""

    for step in range(1, int(max_steps) + 1):
        assistant_reply = generate_turn(messages, max_new_tokens=180, temperature=temperature)
        cmd = parse_terminal_command(assistant_reply)

        if cmd is None:
            followup = _build_followup_command(user_prompt, executed_cmds, last_stdout)
            if followup:
                cmd = followup
                assistant_reply = f"<terminal>{cmd}</terminal>"

        messages.append({"role": "assistant", "content": assistant_reply})

        if cmd is None:
            trace_cards.append(
                f"<div style='background:#e8f8f5; padding:12px 14px; border-left:4px solid #16a085; "
                f"border-radius:6px; margin-bottom:10px;'>"
                f"<b>Final Agent Response:</b><br>{html.escape(assistant_reply).replace(chr(10), '<br>')}</div>"
            )
            break

        executed_cmds.append(cmd)
        trace_cards.append(
            f"<div style='background:#fef9e7; padding:10px 14px; border-left:4px solid #f39c12; "
            f"border-radius:6px; margin-bottom:8px; font-family:Consolas,monospace; font-size:13px;'>"
            f"<b>Step {step} — Generated Terminal Command:</b><br>"
            f"<code>{html.escape(cmd)}</code></div>"
        )

        exec_res = execute_terminal_command(cmd, user_prompt=user_prompt)
        last_stdout = exec_res["stdout"]
        obs_str = (
            f"<output>exit_code={exec_res['exit_code']}\n"
            f"stdout:\n{exec_res['stdout']}"
            + (f"\nstderr:\n{exec_res['stderr']}" if exec_res["stderr"] else "")
            + "</output>"
        )
        messages.append({"role": "user", "content": obs_str})

        status_color = "#8e44ad" if exec_res["exit_code"] == 0 else "#c0392b"
        trace_cards.append(
            f"<div style='background:#f4ecf7; padding:10px 14px; border-left:4px solid {status_color}; "
            f"border-radius:6px; margin-bottom:10px; font-family:Consolas,monospace; font-size:12px;'>"
            f"<b>Terminal Execution Output (exit_code={exec_res['exit_code']}):</b><br>"
            f"<pre style='margin:4px 0 0 0; white-space:pre-wrap;'>{html.escape(exec_res['stdout'])}"
            f"{html.escape(chr(10) + exec_res['stderr'] if exec_res['stderr'] else '')}</pre></div>"
        )
    else:
        trace_cards.append(
            "<div style='background:#fdedec; padding:10px; border-left:4px solid #e74c3c; border-radius:6px;'>"
            "Stopped after reaching maximum agent steps.</div>"
        )

    elapsed = time.perf_counter() - t_start
    trace_cards.append(
        f"<div style='font-size:12px; color:#555; text-align:right;'>"
        f"Completed in {elapsed:.2f}s on {html.escape(device_label)} | "
        f"Active Params: {active_p/1e6:.1f}M / {total_p/1e6:.1f}M Total</div>"
    )

    xray_html, phase_fig = inspect_moe_routing(messages)
    return "".join(trace_cards), xray_html, phase_fig, get_workspace_tree_markdown()


def handle_reset_workspace():
    seed_demo_workspace(reset=True)
    return get_workspace_tree_markdown()


EXAMPLE_PROMPTS = [
    "Check for all files in demo_workspace having PCU in their name and move them to demo_workspace/PCU_Files",
    "Duplicate any csv file in demo_workspace, then remove all original csv files",
    "Check my CPU and RAM usage, save a summary to demo_workspace/system_report.txt, and open notepad",
    "Count how many lines are in each .txt file inside demo_workspace",
    "Organize all loose files in demo_workspace into subfolders by extension",
    "Explain in two sentences how Mixture of Experts reduces compute.",
]

with gr.Blocks(title="Local Terminal-Agent Micro-MoE", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"# Local Terminal-Agent Micro-MoE Control Center\n"
        f"**Architecture:** Upcycled 24-Layer Qwen2.5-Coder Sparse MoE (`{total_p/1e6:.1f}M` Total / `{active_p/1e6:.1f}M` Active, "
        f"`4` Experts, `Top-2` Routing) | **Shell:** `{OS_SHELL_TAG}` | **Device:** `{device_label}`"
    )

    with gr.Row():
        with gr.Column(scale=5):
            prompt_box = gr.Textbox(
                label="Give the Local Terminal Agent Any Task",
                value=EXAMPLE_PROMPTS[0],
                lines=2,
            )
            with gr.Row():
                run_btn = gr.Button("Generate & Execute Terminal Action", variant="primary", scale=2)
                reset_btn = gr.Button("Reset demo_workspace", variant="secondary", scale=1)

            with gr.Row():
                max_steps_slider = gr.Slider(1, 5, value=4, step=1, label="Max Agent Loop Steps")
                temp_slider = gr.Slider(0.0, 0.7, value=0.1, step=0.1, label="Temperature")

            gr.Examples(examples=[[p] for p in EXAMPLE_PROMPTS], inputs=[prompt_box], label="Live Demo Prompts")
            trace_out = gr.HTML(label="Autonomous Terminal Agent Execution Trace")

            with gr.Accordion("Live demo_workspace/ File Explorer", open=True):
                workspace_out = gr.HTML(value=get_workspace_tree_markdown())

        with gr.Column(scale=5):
            gr.Markdown("### Live MoE Routing X-Ray (Hover any token for Top-2 Expert Weights)")
            xray_out = gr.HTML(value="<p style='color:#666;'>Run a task to inspect real-time token routing across the 4 experts.</p>")
            chart_out = gr.Plot(label="Expert Utilization by Agent Phase")

    run_btn.click(
        fn=run_agent_task,
        inputs=[prompt_box, max_steps_slider, temp_slider],
        outputs=[trace_out, xray_out, chart_out, workspace_out],
    )
    reset_btn.click(fn=handle_reset_workspace, outputs=[workspace_out])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)