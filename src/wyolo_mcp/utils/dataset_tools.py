"""Dataset verification and validation tools using injection-safe Dockerized inspection."""

import json
import shlex
import subprocess
from typing import Any, Dict

from wyolo_mcp.utils.credentials import get_credentials

_EXECUTOR_IMAGE: str = "wisrovi/train_service:worker_executor_v1.0.0"

_CHECK_PATH_SCRIPT: str = """
import json, os
target = os.environ.get("TARGET_DATASET_PATH", "")
if not target or not os.path.exists(target):
    print(json.dumps({"exists": False, "message": "Path does not exist on the CIFS share."}))
elif os.path.isdir(target):
    entries = sorted(os.listdir(target))[:20]
    print(json.dumps({"exists": True, "is_directory": True, "contents": entries, "message": "Path found on CIFS."}))
else:
    print(json.dumps({"exists": True, "is_directory": False, "contents": [], "message": "File found on CIFS."}))
"""

_VALIDATE_DATASET_SCRIPT: str = """
import json, os, yaml
path = os.environ.get("TARGET_DATASET_PATH", "")
raw_task = os.environ.get("TARGET_TASK", "detect").strip().lower()
task = {"detection": "detect", "segmentation": "segment", "classification": "classify"}.get(raw_task, raw_task)
result = {"valid": False, "error": "Unknown"}

if task == "classify":
    if not os.path.isdir(path):
        result["error"] = "For classification, dataset must be a directory"
    else:
        train_dir = os.path.join(path, "train")
        val_dir = os.path.join(path, "val")
        valid_dir = os.path.join(path, "valid")
        resolved_val = val_dir if os.path.isdir(val_dir) else (valid_dir if os.path.isdir(valid_dir) else "")
        if not os.path.isdir(train_dir):
            result["error"] = "Missing 'train' directory"
        elif not resolved_val:
            result["error"] = "Missing 'val' (or 'valid') directory"
        else:
            classes = sorted(d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d)))
            result = {"valid": True, "task": task, "classes": len(classes), "names": classes, "train_path": train_dir, "val_path": resolved_val}
else:
    if not os.path.isfile(path):
        result["error"] = "YAML file not found or is not a file"
    else:
        try:
            with open(path, "r", encoding="utf-8") as f_obj:
                data = yaml.safe_load(f_obj)
            if not isinstance(data, dict):
                result["error"] = "Invalid YAML content: expected a mapping"
            else:
                missing = [k for k in ("train", "val", "names") if k not in data or data[k] is None]
                if missing:
                    result["error"] = f"Missing required fields: {missing}"
                else:
                    yaml_dir = os.path.dirname(os.path.abspath(path))
                    raw_root = data.get("path")
                    base_dir = (
                        (str(raw_root) if os.path.isabs(str(raw_root)) else os.path.normpath(os.path.join(yaml_dir, str(raw_root))))
                        if raw_root else yaml_dir
                    )
                    resolved_splits, split_error = {}, None
                    for split_key in ("train", "val"):
                        raw_split = data[split_key]
                        items = raw_split if isinstance(raw_split, list) else [raw_split]
                        checked = []
                        for entry in items:
                            e_str = str(entry)
                            cand = e_str if os.path.isabs(e_str) else os.path.normpath(os.path.join(base_dir, e_str))
                            if not os.path.exists(cand) and not os.path.isabs(e_str) and base_dir != yaml_dir:
                                alt = os.path.normpath(os.path.join(yaml_dir, e_str))
                                if os.path.exists(alt):
                                    cand = alt
                            if not os.path.exists(cand):
                                split_error = f"{split_key.capitalize()} path does not exist on CIFS: {cand}"
                                break
                            checked.append(cand)
                        if split_error:
                            break
                        resolved_splits[split_key] = checked[0] if len(checked) == 1 else checked
                    if split_error:
                        result["error"] = split_error
                    else:
                        names_val = data["names"]
                        nc_val = data.get("nc", len(names_val) if isinstance(names_val, (list, dict)) else 0)
                        result = {
                            "valid": True,
                            "task": task,
                            "classes": nc_val,
                            "names": names_val,
                            "train_path": resolved_splits["train"],
                            "val_path": resolved_splits["val"],
                        }
        except Exception as exc:
            result["error"] = str(exc)
print(json.dumps(result))
"""


def _extract_last_json_line(stdout: str) -> Dict[str, Any]:
    """Parse the final JSON object emitted on stdout by the container script.

    Args:
        stdout: Raw stdout captured from ``docker run``.

    Returns:
        Dict[str, Any]: Parsed JSON dictionary.
    """
    for line in reversed(stdout.strip().splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    return json.loads(stdout.strip())


def check_dataset_path(path: str) -> Dict[str, Any]:
    """Verify whether a dataset path exists on the remote Samba CIFS share.

    Args:
        path: Absolute dataset path on CIFS share (passed safely via env var).

    Returns:
        Dict[str, Any]: Existence flag, directory status, and contents preview.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": str(exc)}

    cmd = f"/usr/local/bin/mount-cifs.sh >/dev/null 2>&1 && python3 -c {shlex.quote(_CHECK_PATH_SCRIPT)}"
    docker_cmd = [
        "docker", "run", "--rm", "--privileged",
        "-e", f"CONTROL_HOST={creds['control_host']}",
        "-e", f"CIFS_USER={creds['cifs_user']}",
        "-e", f"CIFS_PASS={creds['cifs_pass']}",
        "-e", f"TARGET_DATASET_PATH={path}",
        _EXECUTOR_IMAGE,
        "bash", "-c", cmd,
    ]
    try:
        result = subprocess.run(docker_cmd, capture_output=True, text=True, check=True)
        return _extract_last_json_line(result.stdout)
    except Exception as exc:
        return {"error": f"Failed to execute docker check: {exc}"}


def validate_dataset_advanced(dataset_path: str, task: str = "detect") -> Dict[str, Any]:
    """Validate YOLO dataset structure (including ``path``, ``train``, and ``val`` splits) via Docker.

    Args:
        dataset_path: Absolute dataset YAML or classification directory path on CIFS share.
        task: Target YOLO task (``'detect'``, ``'segment'``, ``'classify'``, ``'obb'``, ``'pose'``).

    Returns:
        Dict[str, Any]: Validation status, class count, class names, and resolved split paths.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": str(exc)}

    cmd = f"/usr/local/bin/mount-cifs.sh >/dev/null 2>&1 && python3 -c {shlex.quote(_VALIDATE_DATASET_SCRIPT)}"
    docker_cmd = [
        "docker", "run", "--rm", "--privileged",
        "-e", f"CONTROL_HOST={creds['control_host']}",
        "-e", f"CIFS_USER={creds['cifs_user']}",
        "-e", f"CIFS_PASS={creds['cifs_pass']}",
        "-e", f"TARGET_DATASET_PATH={dataset_path}",
        "-e", f"TARGET_TASK={task}",
        _EXECUTOR_IMAGE,
        "bash", "-c", cmd,
    ]
    try:
        result = subprocess.run(docker_cmd, capture_output=True, text=True, check=True)
        return _extract_last_json_line(result.stdout)
    except Exception as exc:
        return {"error": f"Failed to execute docker validation: {exc}"}
