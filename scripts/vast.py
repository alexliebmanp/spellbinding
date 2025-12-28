import glob
import os
import sys
import time

import requests
import questionary
from dotenv import load_dotenv
from vastai_sdk import VastAI

load_dotenv()

VAST_API_KEY = os.getenv("VAST_API_KEY")
if not VAST_API_KEY:
    raise ValueError("VAST_API_KEY not found in .env")

API_BASE = "https://console.vast.ai/api/v0"
HEADERS = {"Authorization": f"Bearer {VAST_API_KEY}"}

# Initialize Vast SDK (same as SkyPilot uses)
vast_sdk = VastAI()

GPU_CHOICES = [
    "RTX 5090",
    "RTX 5080",
    "RTX 4090",
    "RTX 4080",
    "RTX 3090",
    "RTX 3080",
    "H100 NVL",
    "A100 PCIE",
]
DEFAULT_CLUSTER_NAME = "vastai"

# Common port presets for advanced configuration
PORT_PRESETS = {
    "Ray Dashboard (8265)": 8265,
    "Jupyter (8888)": 8888,
    "TensorBoard (6006)": 6006,
    "Gradio (7860)": 7860,
    "FastAPI/Uvicorn (8000)": 8000,
    "Streamlit (8501)": 8501,
}

# SkyPilot paths
SKYPILOT_KEY_PATTERN = os.path.expanduser("~/.sky/clients/*/ssh/sky-key.pub")
SKYPILOT_CLIENTS_DIR = os.path.expanduser("~/.sky/clients/")


def ask(prompt_func, *args, **kwargs):
    """Wrapper that exits on Escape/Ctrl+C."""
    result = prompt_func(*args, **kwargs).ask()
    if result is None:
        print("\nExiting...")
        sys.exit(0)
    return result


def get_instances() -> list[dict]:
    """Get current user instances."""
    response = requests.get(f"{API_BASE}/instances/", headers=HEADERS)
    response.raise_for_status()
    return response.json().get("instances", [])


def get_instance(instance_id: int) -> dict | None:
    """Get a specific instance by ID."""
    instances = get_instances()
    for inst in instances:
        if inst.get("id") == instance_id:
            return inst
    return None


def wait_for_instance(instance_id: int, timeout: int = 120) -> dict | None:
    """Wait for instance to be running and have SSH details."""
    print("Waiting for instance to be ready", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        inst = get_instance(instance_id)
        if inst and inst.get("actual_status") == "running":
            ssh_host = inst.get("ssh_host")
            ssh_port = inst.get("ssh_port")
            if ssh_host and ssh_port:
                print(" ✅")
                return inst
        print(".", end="", flush=True)
        time.sleep(5)
    print(" ⏱️ timeout")
    return None


def label_instance(instance_id: int, label: str) -> bool:
    """Set the label on an instance (used for SkyPilot integration)."""
    response = requests.put(
        f"{API_BASE}/instances/{instance_id}/",
        headers=HEADERS,
        json={"label": label},
    )
    return response.status_code == 200


def get_vast_ssh_keys() -> str:
    """Get SSH keys registered in Vast.ai account."""
    response = requests.get(f"{API_BASE}/users/current/", headers=HEADERS)
    response.raise_for_status()
    return response.json().get("ssh_key", "") or ""


def add_vast_ssh_key(public_key: str) -> bool:
    """Add an SSH key to the Vast.ai account."""
    current_keys = get_vast_ssh_keys()
    if current_keys:
        new_keys = current_keys.strip() + "\n" + public_key.strip()
    else:
        new_keys = public_key.strip()

    response = requests.put(
        f"{API_BASE}/users/current/",
        headers=HEADERS,
        json={"ssh_key": new_keys},
    )
    return response.status_code == 200


def get_skypilot_pubkey() -> str | None:
    """Find SkyPilot's SSH public key."""
    matches = glob.glob(SKYPILOT_KEY_PATTERN)
    if not matches:
        return None
    with open(matches[0], "r") as f:
        return f.read().strip()


def get_skypilot_user_hash() -> str | None:
    """Get SkyPilot's user hash from ~/.sky/clients/{hash}/."""
    if not os.path.exists(SKYPILOT_CLIENTS_DIR):
        return None
    dirs = os.listdir(SKYPILOT_CLIENTS_DIR)
    if not dirs:
        return None
    return dirs[0]


def make_skypilot_label(cluster_name: str) -> str | None:
    """Create a SkyPilot-compatible label: {cluster_name}-{user_hash}-head."""
    user_hash = get_skypilot_user_hash()
    if not user_hash:
        return None
    return f"{cluster_name}-{user_hash}-head"


def check_skypilot_integration() -> dict:
    """Check if SkyPilot is properly integrated with Vast.ai.

    Returns dict with:
        - installed: bool - SkyPilot SSH key exists locally
        - integrated: bool - SkyPilot key is in Vast.ai account
        - skypilot_key: str | None - The SkyPilot public key
        - vast_keys: list[str] - Keys in Vast.ai account
    """
    skypilot_key = get_skypilot_pubkey()
    vast_keys_str = get_vast_ssh_keys()
    vast_keys = [k.strip() for k in vast_keys_str.split("\n") if k.strip()]

    integrated = False
    if skypilot_key:
        # Check if SkyPilot key is in Vast account
        skypilot_key_content = (
            skypilot_key.split()[1] if len(skypilot_key.split()) >= 2 else ""
        )
        for vk in vast_keys:
            if skypilot_key_content and skypilot_key_content in vk:
                integrated = True
                break

    return {
        "installed": skypilot_key is not None,
        "integrated": integrated,
        "skypilot_key": skypilot_key,
        "vast_keys": vast_keys,
    }


def show_skypilot_status():
    """Display SkyPilot integration status and offer to fix if needed."""
    print("\nChecking SkyPilot integration...\n")

    status = check_skypilot_integration()

    # Check if SkyPilot is installed
    if not status["installed"]:
        print("❌ SkyPilot SSH key not found")
        print("   SkyPilot generates its key at ~/.sky/clients/*/ssh/sky-key")
        print("   Run 'sky check' or 'sky launch' to initialize SkyPilot first.")
        return

    print("✅ SkyPilot SSH key found")

    # Check if key is in Vast account
    if status["integrated"]:
        print("✅ SkyPilot key is registered in Vast.ai account")
        print(
            "\n   Integration complete! Instances rented here will work with SkyPilot."
        )
    else:
        print("❌ SkyPilot key is NOT in Vast.ai account")
        print(
            f"\n   Vast.ai has {len(status['vast_keys'])} SSH key(s), but not SkyPilot's."
        )

        if questionary.confirm("Add SkyPilot's SSH key to Vast.ai?").ask():
            if add_vast_ssh_key(status["skypilot_key"]):
                print("✅ Added SkyPilot SSH key to Vast.ai account")
                print("   New instances will now work with SkyPilot!")
            else:
                print("❌ Failed to add SSH key")

    print()


def search_offers(gpu_name: str, limit: int = 10) -> list[dict]:
    """Search for GPU offers via REST API."""
    response = requests.post(
        f"{API_BASE}/bundles/",
        headers=HEADERS,
        json={
            "limit": limit,
            "type": "on-demand",
            "verified": {"eq": True},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "num_gpus": {"eq": 1},
            "gpu_name": {"eq": gpu_name},
            "order": [["dph_total", "asc"]],
        },
    )
    response.raise_for_status()
    return response.json().get("offers", [])


def create_instance_sdk(
    offer_id: int,
    image: str,
    label: str,
    disk_size: int = 256,
    ports: list[int] | None = None,
    preemptible: bool = False,
    min_bid: float | None = None,
    extra_env: str = "",
    extra_onstart: str = "",
) -> dict:
    """Create instance using Vast SDK (same method as SkyPilot).

    Uses exact same parameters as SkyPilot's utils.launch() for compatibility.

    Args:
        offer_id: The Vast offer ID to rent
        image: Docker image to use
        label: Instance label (used by SkyPilot for cluster identification)
        disk_size: Disk size in GB
        ports: List of ports to expose (e.g., [8265, 8888])
        preemptible: Whether to use spot/bid pricing
        min_bid: Minimum bid price for preemptible instances
        extra_env: Additional environment flags (e.g., "-e MY_VAR=value")
        extra_onstart: Additional onstart commands to append
    """
    # Build port mapping like SkyPilot does
    port_map = " ".join([f"-p {p}:{p}" for p in ports]) if ports else ""

    # Build env string
    env_parts = ["-e __SOURCE=skypilot"]
    if port_map:
        env_parts.append(port_map)
    if extra_env:
        env_parts.append(extra_env)
    env_str = " ".join(env_parts)

    # Build onstart commands
    onstart_parts = [
        "touch ~/.no_auto_tmux",
        f'echo "{vast_sdk.api_key_access}" > ~/.vast_api_key',
    ]
    if extra_onstart:
        onstart_parts.append(extra_onstart)
    onstart_cmd = ";".join(onstart_parts)

    # Match SkyPilot's exact launch parameters from sky/provision/vast/utils.py
    launch_params = {
        "id": offer_id,
        "direct": True,
        "ssh": True,
        "env": env_str,
        "onstart_cmd": onstart_cmd,
        "label": label,
        "image": image,
        "disk": disk_size,
    }

    # Add preemptible/spot pricing if requested
    if preemptible and min_bid is not None:
        launch_params["min_bid"] = min_bid

    # Create instance using SDK (same as SkyPilot)
    new_instance_contract = vast_sdk.create_instance(**launch_params)

    # Get instance details (same as SkyPilot)
    new_instance = vast_sdk.show_instance(id=new_instance_contract["new_contract"])

    return {
        "new_contract": new_instance_contract["new_contract"],
        "instance": new_instance,
    }


def collect_advanced_config(offer: dict) -> dict:
    """Collect advanced configuration options via menu.

    Returns dict with:
        - ports: list[int] - ports to expose
        - preemptible: bool - use spot pricing
        - min_bid: float | None - bid price if preemptible
        - extra_env: str - additional env vars
        - extra_onstart: str - additional onstart commands
    """
    config = {
        "ports": [],
        "preemptible": False,
        "min_bid": None,
        "extra_env": "",
        "extra_onstart": "",
    }

    print("--- Advanced Configuration ---\n")

    while True:
        # Build menu with current values shown
        ports_display = (
            ", ".join(map(str, config["ports"])) if config["ports"] else "none"
        )
        pricing_display = (
            f"${config['min_bid']:.3f}/hr" if config["preemptible"] else "off"
        )
        env_display = "set" if config["extra_env"] else "none"
        startup_display = "set" if config["extra_onstart"] else "none"

        choice = ask(
            questionary.select,
            "Configure (select to edit):",
            choices=[
                questionary.Choice(f"Open ports ({ports_display})", value="ports"),
                questionary.Choice(
                    f"Preemptible/spot pricing ({pricing_display})", value="preemptible"
                ),
                questionary.Choice(
                    f"Environment variables ({env_display})", value="env"
                ),
                questionary.Choice(
                    f"Startup commands ({startup_display})", value="startup"
                ),
                questionary.Choice("← Done", value="done"),
            ],
        )

        if choice == "done":
            break

        elif choice == "ports":
            # Port configuration submenu
            port_action = ask(
                questionary.select,
                "Port configuration:",
                choices=[
                    questionary.Choice("Add common port", value="common"),
                    questionary.Choice("Add custom port", value="custom"),
                    questionary.Choice("Clear all ports", value="clear"),
                    questionary.Choice("← Back", value="back"),
                ],
            )

            if port_action == "common":
                port_choices = [
                    questionary.Choice(
                        title=name,
                        value=port,
                        checked=port in config["ports"],
                    )
                    for name, port in PORT_PRESETS.items()
                ]
                selected = ask(
                    questionary.checkbox,
                    "SPACE=toggle, ENTER=confirm:",
                    choices=port_choices,
                )
                # Replace with new selection
                config["ports"] = [
                    p for p in config["ports"] if p not in PORT_PRESETS.values()
                ]
                config["ports"].extend(selected)

            elif port_action == "custom":
                custom = ask(
                    questionary.text,
                    "Port number(s), comma-separated:",
                    default="",
                )
                for part in custom.split(","):
                    part = part.strip()
                    if part.isdigit():
                        port = int(part)
                        if port not in config["ports"]:
                            config["ports"].append(port)

            elif port_action == "clear":
                config["ports"] = []

        elif choice == "preemptible":
            if config["preemptible"]:
                # Already on, offer to turn off or adjust
                action = ask(
                    questionary.select,
                    "Preemptible pricing:",
                    choices=[
                        questionary.Choice("Adjust bid price", value="adjust"),
                        questionary.Choice("Turn off (use on-demand)", value="off"),
                        questionary.Choice("← Back", value="back"),
                    ],
                )
                if action == "off":
                    config["preemptible"] = False
                    config["min_bid"] = None
                elif action == "adjust":
                    min_bid = offer.get("min_bid", offer.get("dph_total", 0.5))
                    bid_input = ask(
                        questionary.text,
                        f"Bid price per hour (min: ${min_bid:.3f}):",
                        default=f"{config['min_bid']:.3f}",
                    )
                    try:
                        config["min_bid"] = float(bid_input)
                    except ValueError:
                        pass
            else:
                # Turn on
                if ask(
                    questionary.confirm,
                    "Enable preemptible/spot pricing?",
                    default=True,
                ):
                    config["preemptible"] = True
                    min_bid = offer.get("min_bid", offer.get("dph_total", 0.5))
                    bid_input = ask(
                        questionary.text,
                        f"Bid price per hour (min: ${min_bid:.3f}):",
                        default=f"{min_bid:.3f}",
                    )
                    try:
                        config["min_bid"] = float(bid_input)
                    except ValueError:
                        config["min_bid"] = min_bid

        elif choice == "env":
            current = config["extra_env"] or ""
            env_input = ask(
                questionary.text,
                "Environment variables (e.g., -e VAR1=val1 -e VAR2=val2):",
                default=current,
            )
            config["extra_env"] = env_input

        elif choice == "startup":
            current = config["extra_onstart"] or ""
            cmd_input = ask(
                questionary.text,
                "Startup command(s):",
                default=current,
            )
            config["extra_onstart"] = cmd_input

    print()
    return config


def speed_indicator(mbps: float) -> str:
    """Emoji indicator for network speed: 🟢 >= 500, 🟡 100-500, 🔴 < 100 Mbps."""
    if mbps >= 500:
        return "🟢"
    elif mbps >= 100:
        return "🟡"
    else:
        return "🔴"


def format_offer(offer: dict, disk_gb: int = 256) -> str:
    """Format an offer for display in the menu."""
    gpu_cost = offer.get("dph_total", 0)
    # storage_cost is $/GB/month, convert to hourly for requested disk
    storage_cost_monthly = offer.get("storage_cost", 0)
    disk_cost_hr = (storage_cost_monthly / 30 / 24) * disk_gb
    total_cost = gpu_cost + disk_cost_hr
    disk_avail = offer.get("disk_space", 0)
    inet_down = offer.get("inet_down", 0)
    inet_up = offer.get("inet_up", 0)

    down_icon = speed_indicator(inet_down)
    up_icon = speed_indicator(inet_up)

    return (
        f"${total_cost:.2f}/hr (GPU ${gpu_cost:.2f} + {disk_gb}GB ${disk_cost_hr:.2f}) | "
        f"{disk_avail:.0f}GB avail | "
        f"↓{down_icon}{inet_down:.0f} ↑{up_icon}{inet_up:.0f} Mbps | "
        f"{offer.get('reliability', 0) * 100:.0f}% | "
        f"{offer.get('geolocation', '?')}"
    )


def format_instance(inst: dict) -> str:
    """Format an instance for display."""
    status = inst.get("actual_status", "unknown")
    gpu = inst.get("gpu_name", "?")
    cost = inst.get("dph_total", 0)
    return f"[{status}] {gpu} | ${cost:.2f}/hr | ID: {inst.get('id')}"


def show_instances():
    """Display current instances with management options."""
    instances = get_instances()
    if not instances:
        print("No active instances.")
        return

    print(f"\nYou have {len(instances)} instance(s):\n")
    for inst in instances:
        status = inst.get("actual_status", "unknown")
        gpu = inst.get("gpu_name", "?")
        cost = inst.get("dph_total", 0)
        inst_id = inst.get("id")
        label = inst.get("label") or ""
        ssh_host = inst.get("ssh_host") or ""
        ssh_port = inst.get("ssh_port") or ""

        # Check if SkyPilot-compatible (format: {cluster}-{user_hash}-head)
        user_hash = get_skypilot_user_hash()
        skypilot_ready = False
        cluster_name = None
        if user_hash and label.endswith(f"-{user_hash}-head"):
            skypilot_ready = True
            cluster_name = label.rsplit(f"-{user_hash}-head", 1)[0]

        sky_icon = "🚀" if skypilot_ready else "  "
        label_str = f" | label: {label}" if label else " | (no label)"

        print(
            f"  {sky_icon} [{status}] ID: {inst_id} | {gpu} | ${cost:.2f}/hr{label_str}"
        )
        if ssh_host and ssh_port:
            print(f"           ssh -p {ssh_port} root@{ssh_host}")
        if skypilot_ready and cluster_name:
            print(f"           sky launch -c {cluster_name} <task.yaml>")
        print()

    # Offer to label an instance (those without proper SkyPilot label format)
    user_hash = get_skypilot_user_hash()

    def is_skypilot_labeled(inst):
        label = inst.get("label") or ""
        return user_hash and label.endswith(f"-{user_hash}-head")

    unlabeled = [i for i in instances if not is_skypilot_labeled(i)]
    if unlabeled:
        if questionary.confirm("Label an instance for SkyPilot?").ask():
            choices = [
                questionary.Choice(
                    title=f"ID: {i['id']} | {i.get('gpu_name', '?')} | {i.get('label') or '(no label)'}",
                    value=i,
                )
                for i in unlabeled
            ]
            choices.append(questionary.Choice(title="← Cancel", value=None))

            selected = ask(
                questionary.select, "Select instance to label:", choices=choices
            )
            if selected:
                cluster_name = ask(
                    questionary.text,
                    "SkyPilot cluster name:",
                    default=DEFAULT_CLUSTER_NAME,
                )
                label = make_skypilot_label(cluster_name)
                if not label:
                    print("⚠️  SkyPilot not initialized (run 'sky check' first)")
                elif label_instance(selected["id"], label):
                    print(f"✅ Labeled instance {selected['id']} as '{label}'")
                    print(f"   Run: sky launch -c {cluster_name} your_task.yaml")
                else:
                    print(f"⚠️  Failed to label instance")


def main():
    os.system("clear" if os.name != "nt" else "cls")
    print("🖥️  Vast.ai GPU Rental Wizard\n")

    # Check SkyPilot integration on startup
    status = check_skypilot_integration()
    if status["installed"] and not status["integrated"]:
        print("⚠️  SkyPilot SSH key not in Vast.ai account")
        print("   Select 'SkyPilot setup' to fix this.\n")

    while True:
        action = ask(
            questionary.select,
            "What would you like to do?",
            choices=["Rent a GPU", "My instances", "SkyPilot setup", "Exit"],
        )

        if action == "Exit":
            break

        if action == "SkyPilot setup":
            show_skypilot_status()
            continue

        if action == "My instances":
            show_instances()
            continue

        if action == "Rent a GPU":
            # Choose GPU type
            gpu = ask(questionary.select, "Select GPU type:", choices=GPU_CHOICES)

            # Ask for disk size
            disk_choices = ["128 GB", "256 GB", "512 GB", "1 TB", "Custom"]
            disk_choice = ask(questionary.select, "Disk size:", choices=disk_choices)
            if disk_choice == "Custom":
                disk_input = ask(
                    questionary.text, "Enter disk size in GB:", default="256"
                )
                try:
                    disk_gb = int(disk_input)
                except ValueError:
                    print("Invalid number, using 256 GB")
                    disk_gb = 256
            elif disk_choice == "1 TB":
                disk_gb = 1024
            else:
                disk_gb = int(disk_choice.split()[0])

            # Fetch and display offers
            print(f"\nSearching for {gpu} offers...")
            offers = search_offers(gpu)

            if not offers:
                print(f"No {gpu} offers available right now.\n")
                continue

            # Sort by total price (GPU + disk cost)
            def total_cost(o):
                gpu_cost = o.get("dph_total", 0)
                storage_monthly = o.get("storage_cost", 0)
                disk_cost_hr = (storage_monthly / 30 / 24) * disk_gb
                return gpu_cost + disk_cost_hr

            offers_sorted = sorted(offers, key=total_cost)

            print(
                f"Found {len(offers_sorted)} offers (sorted by total with {disk_gb}GB disk):\n"
            )

            # Build choices with offer data
            choices = [
                questionary.Choice(title=format_offer(o, disk_gb=disk_gb), value=o)
                for o in offers_sorted[:10]
            ]
            choices.append(questionary.Choice(title="← Back", value="back"))

            selected = ask(questionary.select, "Select an offer:", choices=choices)

            if selected == "back":
                continue
            image = ask(
                questionary.text,
                "Docker image:",
                default="vastai/pytorch:cuda-12.9.1-auto",
            )

            # Ask for SkyPilot cluster name upfront
            cluster_name = ask(
                questionary.text,
                "SkyPilot cluster name (for 'sky launch -c <name>'):",
                default=DEFAULT_CLUSTER_NAME,
            )
            label = make_skypilot_label(cluster_name)
            if not label:
                print("⚠️  SkyPilot not initialized (run 'sky check' first)")
                print()
                continue

            # Default vs Advanced configuration
            config_mode = ask(
                questionary.select,
                "Configuration mode:",
                choices=[
                    questionary.Choice(
                        title="Default (quick start)",
                        value="default",
                    ),
                    questionary.Choice(
                        title="Advanced (open ports, spot pricing, env vars...)",
                        value="advanced",
                    ),
                ],
            )

            # Collect advanced config if requested
            if config_mode == "advanced":
                advanced_config = collect_advanced_config(selected)
            else:
                advanced_config = {
                    "ports": [],
                    "preemptible": False,
                    "min_bid": None,
                    "extra_env": "",
                    "extra_onstart": "",
                }

            # Calculate total cost with disk
            gpu_cost = selected.get("dph_total", 0)
            storage_cost_monthly = selected.get("storage_cost", 0)
            disk_cost_hr = (storage_cost_monthly / 30 / 24) * disk_gb

            # Use bid price if preemptible, otherwise on-demand
            if advanced_config["preemptible"] and advanced_config["min_bid"]:
                effective_gpu_cost = advanced_config["min_bid"]
                pricing_str = f"bid ${effective_gpu_cost:.2f}"
            else:
                effective_gpu_cost = gpu_cost
                pricing_str = f"GPU ${gpu_cost:.2f}"

            total_cost = effective_gpu_cost + disk_cost_hr

            # Build confirmation message
            confirm_msg = f"Rent offer #{selected['id']} at ${total_cost:.2f}/hr ({pricing_str} + {disk_gb}GB disk ${disk_cost_hr:.2f})"
            if advanced_config["ports"]:
                confirm_msg += (
                    f" [ports: {','.join(map(str, advanced_config['ports']))}]"
                )

            if questionary.confirm(confirm_msg + "?").ask():
                print("\nCreating instance...")
                try:
                    result = create_instance_sdk(
                        selected["id"],
                        image,
                        label=label,
                        disk_size=disk_gb,
                        ports=advanced_config["ports"] or None,
                        preemptible=advanced_config["preemptible"],
                        min_bid=advanced_config["min_bid"],
                        extra_env=advanced_config["extra_env"],
                        extra_onstart=advanced_config["extra_onstart"],
                    )
                    instance_id = result.get("new_contract")
                    inst = result.get("instance", {})
                    print(f"✅ Instance created! ID: {instance_id}")
                    print(f"   Label: {label}")

                    # Wait for instance to be ready
                    inst = wait_for_instance(instance_id)
                    if inst:
                        ssh_host = inst.get("ssh_host")
                        ssh_port = inst.get("ssh_port")
                        print(f"   SSH: ssh -p {ssh_port} root@{ssh_host}")
                        print(f"   Run: sky launch -c {cluster_name} your_task.yaml")
                        print(f"")
                        print(f"   Note: 'sky launch' will prompt \"Launching a new cluster '{cluster_name}'. Proceed?\"")
                        print(f"         Say yes - it will detect this instance and reuse it.")

                        # Show port forwarding info if ports were opened
                        if advanced_config["ports"]:
                            print("\n   Open ports (access via SSH tunnel):")
                            for port in advanced_config["ports"]:
                                print(
                                    f"     ssh -p {ssh_port} -L {port}:localhost:{port} root@{ssh_host}"
                                )
                            print(
                                f"   Or all at once: ssh -p {ssh_port} {' '.join(f'-L {p}:localhost:{p}' for p in advanced_config['ports'])} root@{ssh_host}"
                            )
                except Exception as e:
                    print(f"❌ Failed to create instance: {e}")
            print()


if __name__ == "__main__":
    main()
