import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_WORKSPACE = PROJECT_ROOT / "demo_workspace"

DANGEROUS_PATTERNS = [
    r"\bformat\b",
    r"\bshutdown\b",
    r"\brestart-computer\b",
    r"\breg\s+(delete|add)\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"rm\s+-rf\s+/",
    r"del\s+/[sqf]+.*c:\\",
    r"remove-item.*c:\\windows",
    r"c:\\windows",
    r"c:\\program files",
    r"system32",
    r"/etc/",
    r"/usr/",
    r"/bin/",
    r"/sbin/",
]


def seed_demo_workspace(reset: bool = False) -> str:
    if reset and DEMO_WORKSPACE.exists():
        shutil.rmtree(DEMO_WORKSPACE, ignore_errors=True)

    DEMO_WORKSPACE.mkdir(parents=True, exist_ok=True)
    if any(DEMO_WORKSPACE.iterdir()) and not reset:
        return str(DEMO_WORKSPACE)

    sample_files = {
        "PCU_project_notes.txt": (
            "PCU Major Project Notes:\n"
            "- Micro-MoE uses 4 functional experts with Top-2 sparse routing.\n"
            "- Executes native terminal commands dynamically.\n"
        ),
        "PCU_final_report.md": "# PCU Micro-MoE Report\nStatus: Ready for evaluation.\n",
        "PCU_budget_2026.csv": "Item,Cost_INR\nCloud_Compute,0\nPrinting,250\nBinding,150\n",
        "expenses.csv": "Category,Amount\nFood,350\nBus,60\n",
        "project_notes.txt": (
            "Micro-MoE Demo Checklist:\n"
            "1. Show scatter-gather dispatch speedup.\n"
            "2. Run dynamic terminal command generation.\n"
            "3. Inspect token-level MoE routing heatmap.\n"
        ),
        "todo_list.txt": "Buy notebooks\nReview viva questions\nTest local terminal agent\n",
        "helper_script.py": "print('Hello from Micro-MoE terminal agent!')\n",
    }
    for fname, content in sample_files.items():
        (DEMO_WORKSPACE / fname).write_text(content, encoding="utf-8")

    return str(DEMO_WORKSPACE)

def repair_powershell_command(cmd: str, user_prompt: str = "") -> str:
    """Repairs common 0.5B PowerShell syntax omissions (missing Get-ChildItem pipe or folder name)."""
    if platform.system() != "Windows" or not user_prompt:
        return cmd

    p_low = user_prompt.lower()
    is_file_transfer = any(w in p_low for w in ("copy", "move", "duplicate", "remove", "delete"))
    has_broken_transfer = (
        ("Move-Item" in cmd or "Copy-Item" in cmd) and "Get-ChildItem" not in cmd
    ) or ("Set-Content -Path \"demo_workspace\"" in cmd)

    if not (is_file_transfer and has_broken_transfer):
        return cmd

    # Extract source folder (defaults to demo_workspace)
    src_match = re.search(r'\b(demo_workspace|Desktop|Downloads|Documents)\b', user_prompt)
    src = src_match.group(1) if src_match else "demo_workspace"

    # Extract destination folder name from quotes or after 'to' / 'folder'
    dst_name = ""
    quoted = re.findall(r'["\']([^"\']+)["\']', user_prompt)
    for q in quoted:
        if q.lower() not in ("pcu", "csv", "txt", "md", "py", "pdf", src.lower()):
            dst_name = q
            break
    if not dst_name:
        to_match = re.search(r'(?:to|folder|into)\s+["\']?([A-Za-z0-9_\-/\\]+)["\']?', user_prompt, re.IGNORECASE)
        if to_match:
            dst_name = to_match.group(1)

    if dst_name and not dst_name.startswith(src) and "/" not in dst_name and "\\" not in dst_name:
        dst = f"{src}/{dst_name}"
    elif dst_name:
        dst = dst_name
    else:
        dst = f"{src}/Output_Files"

    # Extract keyword or extension filter
    ext_match = re.search(r'\b(csv|txt|pdf|md|py|png|jpg)\b', p_low)
    kw_match = re.search(r'(?:having|containing|with|matching|named)\s+["\']?([A-Za-z0-9_\-]+)["\']?', user_prompt, re.IGNORECASE)
    if ext_match:
        filt = f"*.{ext_match.group(1)}"
    elif kw_match:
        filt = f"*{kw_match.group(1)}*"
    else:
        filt = "*"

    verb = "Copy-Item" if ("copy" in p_low or "make their copy" in p_low) else "Move-Item"
    return (
        f'New-Item -ItemType Directory -Force -Path "{dst}" | Out-Null; '
        f'Get-ChildItem "{src}" -File -Filter "{filt}" | '
        f'{verb} -Destination "{dst}" -PassThru | Select-Object -ExpandProperty Name'
    )

    
def check_command_safety(cmd: str) -> tuple[bool, str]:
    c_low = cmd.lower().strip()
    if not c_low:
        return False, "Empty terminal command."
    for pat in DANGEROUS_PATTERNS:
        if re.search(pat, c_low):
            return False, f"Blocked by safety firewall (matched dangerous pattern: '{pat}')."
    return True, "OK"


def execute_terminal_command(cmd: str, user_prompt: str = "", timeout: int = 12) -> dict:
    cmd = repair_powershell_command(cmd, user_prompt)
    is_safe, reason = check_command_safety(cmd)
    if not is_safe:
        return {"exit_code": -1, "stdout": "", "stderr": reason}

    is_windows = platform.system() == "Windows"
    try:
        if is_windows:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        else:
            proc = subprocess.run(
                ["bash", "-c", cmd],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
            )

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if len(stdout) > 1200:
            stdout = stdout[:1200] + "\n...[truncated]"
        if len(stderr) > 600:
            stderr = stderr[:600] + "\n...[truncated]"

        return {
            "exit_code": proc.returncode,
            "stdout": stdout if stdout else "(no stdout)",
            "stderr": stderr,
        }
    except subprocess.TimeoutExpired:
        return {"exit_code": -2, "stdout": "", "stderr": f"Command timed out after {timeout}s."}
    except Exception as exc:
        return {"exit_code": -3, "stdout": "", "stderr": str(exc)}


def get_workspace_tree_markdown() -> str:
    if not DEMO_WORKSPACE.exists():
        return "_demo_workspace is empty_"
    lines = ["**demo_workspace/**"]
    for root, dirs, files in os.walk(DEMO_WORKSPACE):
        rel = Path(root).relative_to(DEMO_WORKSPACE)
        depth = 0 if str(rel) == "." else len(rel.parts)
        indent = "&nbsp;" * (depth * 4)
        if depth > 0:
            lines.append(f"{indent}📁 **{rel.name}/**")
        for fname in sorted(files):
            f_indent = "&nbsp;" * ((depth + 1) * 4)
            lines.append(f"{f_indent}📄 `{fname}`")
    return "<br>".join(lines)