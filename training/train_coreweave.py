#!/usr/bin/env python3
"""Launch microWakeWord v2 training for 'Hey Skydive' on a CoreWeave GPU sandbox.

Credentials are read locally from --env-file (chmod 600, never logged or forwarded
into the sandbox). Follows bounded max_lifetime_seconds and always calls
box.stop(missing_ok=True) in finally.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

from cwsandbox import AuthHeaders, Sandbox, SandboxResourceExhaustedError, SandboxStatus
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
_CONCURRENT = re.compile(
    r"^(?:create sandbox resource exhausted:\s*)?concurrent sandbox quota exceeded(?:[.;:]|$)",
    re.I,
)
_SECRETS: set[str] = set()


def redact(text: str) -> str:
    for s in sorted(_SECRETS, key=len, reverse=True):
        if s:
            text = text.replace(s, "[redacted]")
    return text


@dataclass(frozen=True)
class Account:
    entity: str
    key: str = field(repr=False)

    def resolve_auth(self, *, base_url: str) -> AuthHeaders:
        if self.entity == "coreweave":
            return AuthHeaders({"Authorization": "Bearer " + self.key}, "api_key")
        return AuthHeaders(
            {
                "x-wandb-api-key": self.key,
                "x-wandb-sdk-version": version("wandb"),
                "x-entity-id": self.entity,
            },
            "wandb_api_key",
        )


def load_accounts(env_path: Path) -> tuple[Account, Account | None]:
    if env_path.is_symlink() or not env_path.is_file() or (env_path.stat().st_mode & 0o077):
        raise ValueError(f"{env_path} must be a regular owner-only file (chmod 600).")
    cfg = dotenv_values(env_path, interpolate=False)
    val = lambda k: (cfg.get(k) or "").strip()
    thursdai_key, wandb_key, cw_key = val("THURSDAI_WANDB_API_KEY"), val("WANDB_API_KEY"), val("CWSANDBOX_API_KEY")
    for k in (thursdai_key, wandb_key, cw_key, val("HF_TOKEN")):
        if k:
            _SECRETS.add(k)
    if cw_key:
        return Account("coreweave", cw_key), None
    if thursdai_key:
        fallback = Account("wandb", wandb_key) if wandb_key and val("WANDB_ENTITY") in ("", "wandb") else None
        return Account("thursdai", thursdai_key), fallback
    if wandb_key:
        return Account(val("WANDB_ENTITY") or "wandb", wandb_key), None
    raise ValueError("No sandbox credentials configured in env file.")


def create_sandbox(primary: Account, fallback: Account | None, **opts) -> tuple[Sandbox, str]:
    try:
        return Sandbox.run(auth=primary, **opts), primary.entity
    except SandboxResourceExhaustedError as exc:
        if primary.entity == "thursdai" and fallback is not None and _CONCURRENT.match(str(exc).strip()):
            print("[cw] concurrent quota on thursdai; retrying on wandb fallback", flush=True)
            return Sandbox.run(auth=fallback, **opts), fallback.entity
        raise


def download_file(box: Sandbox, remote: str, local: Path, timeout: int = 300) -> bool:
    chk = box.exec(["test", "-f", remote], timeout_seconds=20).result(timeout=30)
    if chk.returncode != 0:
        return False
    local.parent.mkdir(parents=True, exist_ok=True)
    with open(local, "wb") as f:
        with contextlib.closing(box.read_file_streaming(remote, timeout_seconds=timeout)) as reader:
            for chunk in reader:
                f.write(chunk)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", default=str(ROOT / ".env.local"))
    ap.add_argument("--image", default="ubuntu:24.04")
    ap.add_argument("--cpu", type=int, default=16)
    ap.add_argument("--memory", default="48Gi")
    ap.add_argument("--lifetime", type=int, default=3600)
    ap.add_argument("--wait-timeout", type=int, default=300)
    ap.add_argument("--name", default=f"heyskydive-{time.strftime('%Y%m%d-%H%M%S')}")
    args = ap.parse_args()

    run_dir = ROOT / "training" / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    primary, fallback = load_accounts(Path(args.env_file))
    tag = f"wakedive-{uuid.uuid4().hex[:8]}"
    box: Sandbox | None = None
    t0 = time.monotonic()

    try:
        print(f"[cw] requesting sandbox {tag} image={args.image} cpu={args.cpu} mem={args.memory} gpu=1", flush=True)
        box, entity = create_sandbox(
            primary,
            fallback,
            container_image=args.image,
            placement_mode="serverless",
            tags=[tag, "wake-dive"],
            resources={"cpu": str(args.cpu), "memory": args.memory, "gpu": 1},
            max_lifetime_seconds=args.lifetime,
            create_retry_budget_seconds=30,
        )
        print(f"[cw] accepted id={box.sandbox_id} entity={entity}", flush=True)
        (run_dir / "sandbox.json").write_text(
            json.dumps({"sandbox_id": box.sandbox_id, "entity": entity, "tag": tag}, indent=2)
        )
        box.wait(timeout=args.wait_timeout)
        if box.status != SandboxStatus.RUNNING:
            raise RuntimeError(f"Sandbox entered {box.status}")
        print(f"[cw] ready in {time.monotonic() - t0:.1f}s gpu={box.resource_gpu}", flush=True)

        box.exec(["mkdir", "-p", "/work"], timeout_seconds=30).result(timeout=40)
        script_bytes = (ROOT / "training" / "remote_train.sh").read_bytes()
        box.write_file("/work/remote_train.sh", script_bytes, timeout_seconds=60).result(timeout=70)
        box.exec(["chmod", "+x", "/work/remote_train.sh"], timeout_seconds=20).result(timeout=30)

        # Run in background inside sandbox with log file so transient exec stream timeouts never kill training
        launch = box.exec(
            ["bash", "-c", "nohup /work/remote_train.sh > /work/train.log 2>&1 < /dev/null & echo $! > /work/train.pid; cat /work/train.pid"],
            timeout_seconds=30,
        ).result(timeout=40)
        pid = launch.stdout.strip()
        print(f"[cw] started remote_train.sh pid={pid}", flush=True)

        log_path = run_dir / "train.log"
        offset = 0
        while True:
            time.sleep(15)
            try:
                res = box.exec(
                    [
                        "bash",
                        "-c",
                        f"sz=$(stat -c %s /work/train.log 2>/dev/null || echo 0); "
                        f"alive=0; kill -0 {pid} 2>/dev/null && alive=1; "
                        f"done_ok=0; test -f /work/out/summary.json && done_ok=1; "
                        f"echo \"META $sz $alive $done_ok\"; "
                        f"if [ \"$sz\" -gt {offset} ]; then tail -c +$(( {offset} + 1 )) /work/train.log | head -c 65536; fi",
                    ],
                    timeout_seconds=30,
                ).result(timeout=40)
                out = res.stdout
                first_nl = out.find("\n")
                meta = out[:first_nl] if first_nl != -1 else out
                chunk = out[first_nl + 1 :] if first_nl != -1 else ""
                parts = meta.split()
                if len(parts) == 4 and parts[0] == "META":
                    sz, alive, done_ok = int(parts[1]), int(parts[2]), int(parts[3])
                    if chunk:
                        clean = redact(chunk)
                        with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                            lf.write(clean)
                        offset = min(sz, offset + 65536)
                        # Print concise progress lines
                        for ln in clean.splitlines():
                            if any(k in ln for k in ("===", "[POS", "[NEG", "INFO:absl:", "ROC", "DONE:", "ERROR", "Error", "Traceback", "TF_GPU_OK", "device:", "count:", "CPUs:", "done", "average viable", "smoke:", "Total ", "Cutoff", "Ambient", "Total params")):
                                print(ln[:200], flush=True)
                    if alive == 0:
                        print(f"[cw] remote process exited (done_ok={done_ok}, elapsed={time.monotonic()-t0:.0f}s)", flush=True)
                        # Drain any remaining bytes
                        while offset < sz:
                            dr = box.exec(["bash", "-c", f"tail -c +$(( {offset} + 1 )) /work/train.log | head -c 131072"], timeout_seconds=30).result(timeout=40)
                            if not dr.stdout:
                                break
                            clean = redact(dr.stdout)
                            with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                                lf.write(clean)
                            offset = min(sz, offset + 131072)
                        break
            except Exception as exc:
                print(f"[cw] poll transient error: {redact(str(exc))[:200]}", flush=True)

        # Download outputs
        out_dir = run_dir / "out"
        out_dir.mkdir(exist_ok=True)
        for fname in (
            "hey_skydive.tflite",
            "tflite_streaming_roc.txt",
            "training_parameters.yaml",
            "summary.json",
            "sample_pos_0.wav",
            "sample_pos_1.wav",
            "sample_pos_2.wav",
            "sample_pos_3.wav",
        ):
            ok = download_file(box, f"/work/out/{fname}", out_dir / fname)
            if ok:
                print(f"[cw] downloaded {fname} ({(out_dir / fname).stat().st_size} bytes)", flush=True)

        if not (out_dir / "hey_skydive.tflite").exists():
            print("[cw] ERROR: hey_skydive.tflite missing! Last 60 lines of log:", flush=True)
            if log_path.exists():
                print("\n".join(log_path.read_text(errors="replace").splitlines()[-60:]), flush=True)
            return 1
        return 0
    finally:
        if box is not None:
            print(f"[cw] stopping sandbox {box.sandbox_id}", flush=True)
            try:
                box.stop(missing_ok=True).result(timeout=60)
                print(f"[cw] stopped status={getattr(box.status, 'name', box.status)}", flush=True)
            except Exception as exc:
                print(f"[cw] stop error: {redact(str(exc))}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
