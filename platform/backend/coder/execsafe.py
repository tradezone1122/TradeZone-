"""Safety layers for the agent's shell commands.

1. Dangerous-command detection: commands that can destroy data outside the task, escalate privileges or publish
   something always need the user's explicit approval, in every permission mode, and are never "always allowed".
2. Resource limits for local execution (CPU seconds, largest file written, optional address-space cap).
3. An optional Docker backend: each command runs in a throwaway container with the project mounted at /workspace,
   no network by default, all capabilities dropped, no privilege escalation, and memory/CPU/process limits.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

_DANGER = [
    (r"(^|[;&|`(]\s*)sudo\b|\bdoas\b|\bsu\s+-?\s*$|\bsu\s+root\b", "يطلب صلاحيات المدير (sudo/su)"),
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(--no-preserve-root\s+)?(/|~|\$HOME|\.\.)(/\*?)?(\s|$)", "يحذف مجلد النظام أو مجلد المستخدم أو ما فوق المشروع"),
    (r"\brm\s+(-[a-zA-Z]*\s+)*/(bin|boot|dev|etc|lib|lib64|opt|proc|root|sbin|srv|sys|usr|var|home|mnt|media)(/|\s|$)", "يحذف ملفات من مجلدات النظام"),
    (r"\bmkfs(\.\w+)?\b|\bfdisk\b|\bparted\b|\bwipefs\b", "يهيّئ أقراص"),
    (r"\bdd\b[^|;&]*\bof=/dev/", "يكتب مباشرة على جهاز تخزين"),
    (r">\s*/dev/(sd|nvme|hd|disk)", "يكتب مباشرة على جهاز تخزين"),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "fork bomb"),
    (r"\b(shutdown|reboot|halt|poweroff)\b|\binit\s+[06]\b|\bsystemctl\s+(stop|disable|mask|poweroff|reboot)\b", "يوقف النظام أو خدماته"),
    (r"\b(curl|wget)\b[^|;&]*\|\s*(sudo\s+)?(ba|z|da)?sh\b", "يشغّل سكربت من الإنترنت مباشرة"),
    (r"\bchmod\s+(-R\s+)?[0-7]*777\s+/(\s|$)|\bchown\s+-R\s+\S+\s+/(\s|$)", "يغيّر صلاحيات النظام كله"),
    (r"\bgit\s+push\b", "ينشر تغييرات على مستودع بعيد (git push)"),
    (r"\bgit\s+(reset\s+--hard|clean\s+-[a-zA-Z]*f|checkout\s+--\s+\.|restore\s+(--staged\s+)?\.)", "يمسح تغييرات git غير المحفوظة"),
    (r"\b(npm|pnpm|yarn)\s+publish\b|\btwine\s+upload\b|\bcargo\s+publish\b|\bgem\s+push\b", "ينشر حزمة على الإنترنت"),
    (r"\bdocker\s+(run|exec)\b[^;&|]*--privileged|\bdocker\s+system\s+prune\b|-v\s+/:/", "يشغّل حاوية بصلاحيات كاملة على الجهاز"),
    (r"\bcrontab\s+-r\b|\b(iptables|ufw)\s", "يغيّر إعدادات النظام"),
    (r"(^|\s)(~|\$HOME)/\.(ssh|aws|gnupg|config/gcloud|kube|docker)\b|/etc/(shadow|sudoers|passwd)\b", "يلمس ملفات مفاتيح أو إعدادات حساسة"),
]
_DANGER_RX = [(re.compile(p, re.I | re.M), why) for p, why in _DANGER]


def danger_reason(command: str) -> str | None:
    """Why this command needs explicit approval, or None when it looks ordinary."""
    for rx, why in _DANGER_RX:
        if rx.search(command or ""):
            return why
    return None


def limits_preexec(cfg: dict, timeout: int):
    """Return a function that applies resource limits in the child process (POSIX only)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    cpu = int(timeout) + 5
    fsize = int(cfg.get("max_file_mb", 1024)) << 20
    mem = int(cfg.get("command_mem_mb", 0)) << 20

    def apply():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
        if fsize > 0:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        if mem > 0:
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def docker_argv(command: str, root: Path, cfg: dict, name: str) -> list[str]:
    d = cfg.get("docker", {}) or {}
    image = d.get("image", "python:3.12-slim")
    network = d.get("network", "none")
    if network not in ("none", "bridge"):
        network = "none"
    mem = int(d.get("memory_mb", 2048))
    uid, gid = (os.getuid(), os.getgid()) if hasattr(os, "getuid") else (1000, 1000)
    return ["docker", "run", "--rm", "-i", "--name", name,
            "--network", network,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(int(d.get("pids", 256))),
            "--memory", f"{mem}m", "--memory-swap", f"{mem}m",
            "--cpus", str(d.get("cpus", 2)),
            "--user", f"{uid}:{gid}",
            "--read-only", "--tmpfs", "/tmp:rw,nosuid,size=512m",
            "-e", "HOME=/tmp", "-e", "CI=1", "-e", "PAGER=cat", "-e", "GIT_TERMINAL_PROMPT=0",
            "-v", f"{Path(root).resolve()}:/workspace:rw", "-w", "/workspace",
            image, "bash", "-c", command]


def describe_backend(cfg: dict) -> str:
    if (cfg.get("sandbox") or "local") == "docker":
        d = cfg.get("docker", {}) or {}
        return f"docker ({d.get('image', 'python:3.12-slim')}, network {d.get('network', 'none')})"
    return "local (resource limits only, not isolated)"


def quote(cmd: str) -> str:
    return shlex.quote(cmd)
