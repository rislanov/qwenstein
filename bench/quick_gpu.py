"""Physical GPU selection and private telemetry for Quick's single-GPU probe."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import re
import subprocess
from threading import Event


IDLE_LIMIT = 10
UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
PCI = re.compile(r"\b(?:[0-9a-f]{8}|[0-9a-f]{4}):[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b", re.I)


def query(fields):
    # Query all devices. Neither command lines nor subprocess errors contain the selection.
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.PIPE, timeout=10)
    except subprocess.CalledProcessError as error:
        if "No devices were found" in (error.stdout or "") + (error.stderr or ""):
            return []
        raise ValueError("nvidia-smi GPU query failed") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("nvidia-smi GPU query timed out") from error
    if output.strip() == "No devices were found":
        return []
    rows = [row for row in csv.reader(output.splitlines(), skipinitialspace=True) if row]
    if any(len(row) != fields.count(",") + 1 for row in rows):
        raise ValueError("unexpected nvidia-smi GPU columns")
    return rows


def devices():
    rows = query("uuid,pci.bus_id,name,memory.total,memory.free,driver_version,utilization.gpu")
    result = []
    seen = set()
    for uuid, bus, name, total, free, driver, busy in rows:
        if not UUID.fullmatch(uuid) or uuid.lower() in seen:
            raise ValueError("invalid or duplicate GPU UUID from nvidia-smi")
        if not PCI.fullmatch(bus) or bus.lower().lstrip("0") in seen:
            raise ValueError("invalid or duplicate GPU PCI address from nvidia-smi")
        seen.update((uuid.lower(), bus.lower().lstrip("0")))
        # An unrelated adapter can report N/A for some counters.
        info = dict(uuid=uuid, bus=bus, name=name, driver=driver)
        info["supported"] = "RTX 4070 Ti" in name and total.isdecimal() and abs(int(total) - 12288) <= 256
        if not info["supported"]:
            info["blocker"] = "unsupported GPU (expected a 12 GB RTX 4070 Ti)"
        elif not free.isdecimal() or not busy.isdecimal() or driver in ("", "N/A", "[N/A]"):
            info["blocker"] = "missing GPU telemetry"
        else:
            info.update(total_mib=int(total), free_mib=int(free), busy=int(busy))
            if info["busy"] > IDLE_LIMIT:
                info["blocker"] = "GPU busy before probe"
        result.append(info)
    return result


def select(requested):
    if requested is not None and not UUID.fullmatch(requested):
        raise ValueError("invalid --gpu-uuid (use a full UUID from devices)")
    cards = devices()
    if requested is not None:
        cards = [gpu for gpu in cards if gpu["uuid"].lower() == requested.lower()]
        if not cards:
            raise ValueError("requested GPU UUID not found")
    if not cards:
        raise ValueError("no GPU detected by nvidia-smi")
    eligible = [gpu for gpu in cards if gpu["supported"]]
    if not eligible:
        raise ValueError(", ".join(dict.fromkeys(gpu["blocker"] for gpu in cards)))
    if len(eligible) > 1:
        raise ValueError("multiple eligible GPUs, use devices and select one with --gpu-uuid")
    gpu, = eligible
    if "blocker" in gpu:
        raise ValueError(gpu["blocker"])
    return gpu.pop("uuid"), gpu.pop("bus"), gpu


def redact(text, bus=None):
    # CUDA prints a four-digit domain, nvidia-smi usually prints eight digits.
    def label(match):
        if bus and match[0].lower().lstrip("0") == bus.lower().lstrip("0"):
            return "selected-gpu"
        return "other-gpu"

    return PCI.sub(label, UUID.sub("[GPU UUID]", text))


def check_placement(log):
    # The pinned llama.cpp build logs the physical PCI address of each model device.
    devices = list(re.finditer(r"using device (\S+) \(.*?\) \((.*?)\) -", log))
    if {match.groups() for match in devices} != {("CUDA0", "selected-gpu")}:
        raise ValueError("server GPU placement missing or different from the selected GPU")
    # Fit trials can log buffers before the final model load.
    final_load = log[devices[-1].end():]
    buffers = re.findall(r"\bCUDA(\d+)\s+model buffer size\s*=\s*([\d.]+) MiB", final_load)
    if {index for index, size in buffers if float(size) > 0} != {"0"}:
        raise ValueError("expected a model buffer on CUDA0 only")


def sample(uuid):
    rows = query("uuid,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current")
    matches = [row for row in rows if row[0].lower() == uuid.lower()]
    if len(matches) != 1:
        raise ValueError("selected GPU missing or ambiguous during sampling")
    _, used, busy, gen, width = matches[0]
    if not all(value.isdecimal() for value in (used, busy, gen, width)):
        raise ValueError("missing memory, utilization or PCIe counters on selected GPU")
    return dict(used_mib=int(used), busy=int(busy), pcie_gen=int(gen), pcie_width=int(width))


@contextmanager
def monitor(uuid, row):
    samples = row["gpu_samples"] = []
    stop = Event()

    def collect():
        while not stop.is_set():
            reading = sample(uuid)
            if stop.is_set():
                break
            samples.append(reading)
            stop.wait(0.2)

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(collect)
        try:
            yield
        finally:
            stop.set()
        task.result()


def summary(samples):
    loaded = [row for row in samples if row["busy"] > IDLE_LIMIT]
    if not loaded or any(min(row["used_mib"], row["pcie_gen"], row["pcie_width"]) <= 0 for row in loaded):
        raise ValueError("no valid GPU memory and PCIe samples under load")
    peak = max(loaded, key=lambda row: row["busy"])
    return dict(samples=len(samples), active_samples=len(loaded),
                peak_used_mib=max(row["used_mib"] for row in samples),
                pcie_gen=peak["pcie_gen"], pcie_width=peak["pcie_width"])
