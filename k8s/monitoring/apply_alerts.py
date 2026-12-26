"""Install the retail alert group in the existing Minikube Prometheus."""

import json
import subprocess
from pathlib import Path

import yaml


KUBECTL = ["kubectl", "--context", "minikube", "-n", "monitoring"]
RULE_KEY = "alerts"


def main():
    rules_path = Path(__file__).with_name("alerts.yaml")
    retail_groups = yaml.safe_load(rules_path.read_text())["groups"]
    result = subprocess.check_output([*KUBECTL, "get", "configmap", "prometheus-server", "-o", "json"])
    configmap = json.loads(result)
    config = yaml.safe_load(configmap["data"]["prometheus.yml"])
    if f"/etc/config/{RULE_KEY}" not in config["rule_files"]:
        raise SystemExit("Prometheus is not configured to load the expected alerts rule file.")

    existing = yaml.safe_load(configmap["data"].get(RULE_KEY, "{}")) or {}
    names = {group["name"] for group in retail_groups}
    current_groups = existing.get("groups", [])
    other_groups = [group for group in current_groups if group["name"] not in names]
    combined_groups = [*other_groups, *retail_groups]
    if combined_groups == current_groups:
        print("The retail alert rules are already installed.")
        return

    rules = yaml.safe_dump({**existing, "groups": combined_groups}, sort_keys=False)
    subprocess.run(
        [*KUBECTL, "exec", "-i", "deployment/prometheus-server", "-c", "prometheus-server", "--",
         "promtool", "check", "rules", "/dev/stdin"],
        input=rules, text=True, check=True,
    )
    patch = {
        "metadata": {"resourceVersion": configmap["metadata"]["resourceVersion"]},
        "data": {RULE_KEY: rules},
    }
    subprocess.run(
        [*KUBECTL, "patch", "configmap", "prometheus-server", "--type", "merge", "-p", json.dumps(patch)],
        check=True,
    )


if __name__ == "__main__":
    main()
