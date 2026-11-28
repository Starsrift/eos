"""Real-time NVIDIA GPU telemetry via NVML with nvidia-smi fallback."""

from __future__ import annotations

import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import psutil

try:
    import pynvml  # provided by nvidia-ml-py
except ImportError:  # pragma: no cover
    pynvml = None


@dataclass
class GpuProcessInfo:
    pid: int
    name: str
    used_memory_mb: float
    process_type: str  # "compute" | "graphics"


@dataclass
class GpuMetric:
    index: int
    name: str
    uuid: str
    driver_version: str
    cuda_version: str
    utilization_gpu_pct: float
    utilization_memory_pct: float
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    memory_used_pct: float
    temperature_c: float | None
    fan_speed_pct: float | None
    power_draw_w: float | None
    power_limit_w: float | None
    clock_graphics_mhz: int | None
    clock_memory_mhz: int | None
    pstate: str | None
    pcie_link: str | None
    status: str  # "healthy" | "warning" | "critical"
    processes: list[GpuProcessInfo] = field(default_factory=list)


@dataclass
class SystemMetric:
    cpu_percent: float
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float
    disk_total_gb: float
    disk_used_gb: float
    disk_percent: float


class GpuMonitor:
    """Collects real-time NVIDIA GPU metrics, processes, and host CPU/RAM telemetry."""

    def __init__(
        self,
        history_max_points: int = 120,
        warning_vram_pct: int = 85,
        critical_vram_pct: int = 95,
        disk_path: str = "e:\\",
    ) -> None:
        self.history_max_points = history_max_points
        self.warning_vram_pct = warning_vram_pct
        self.critical_vram_pct = critical_vram_pct
        self.disk_path = disk_path
        self._nvml_ready = False
        self._backend = "unavailable"
        self._history: deque[dict[str, Any]] = deque(maxlen=history_max_points)

        # Prime psutil cpu_percent so subsequent non-blocking calls return accurate readings
        psutil.cpu_percent(interval=None)
        self._init_nvml()

    def _init_nvml(self) -> None:
        if pynvml is None:
            self._backend = "nvidia-smi"
            return
        try:
            pynvml.nvmlInit()
            self._nvml_ready = True
            self._backend = "nvml"
        except Exception:
            self._nvml_ready = False
            self._backend = "nvidia-smi"

    @property
    def backend(self) -> str:
        return self._backend

    def close(self) -> None:
        if self._nvml_ready and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_ready = False

    def _status_for_gpu(self, mem_pct: float, temp_c: float | None) -> str:
        if mem_pct >= self.critical_vram_pct or (temp_c is not None and temp_c >= 85):
            return "critical"
        if mem_pct >= self.warning_vram_pct or (temp_c is not None and temp_c >= 75):
            return "warning"
        return "healthy"

    @staticmethod
    def _decode(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    @staticmethod
    def _safe_call(fn: Any, *args: Any, default: Any = None) -> Any:
        try:
            return fn(*args)
        except Exception:
            return default

    def _collect_processes_nvml(self, handle: Any) -> list[GpuProcessInfo]:
        seen: dict[int, GpuProcessInfo] = {}
        collectors = [
            ("compute", getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses", None)),
            ("graphics", getattr(pynvml, "nvmlDeviceGetGraphicsRunningProcesses", None)),
        ]
        for proc_type, fn in collectors:
            if fn is None:
                continue
            procs = self._safe_call(fn, handle, default=[]) or []
            for p in procs:
                pid = int(getattr(p, "pid", 0))
                raw_mem = getattr(p, "usedGpuMemory", None)
                used_mb = round(raw_mem / (1024 * 1024), 1) if isinstance(raw_mem, (int, float)) and raw_mem > 0 else 0.0
                try:
                    name = psutil.Process(pid).name()
                except Exception:
                    name = f"PID {pid}"
                if pid in seen:
                    if used_mb > seen[pid].used_memory_mb:
                        seen[pid].used_memory_mb = used_mb
                    if proc_type == "compute":
                        seen[pid].process_type = "compute"
                else:
                    seen[pid] = GpuProcessInfo(
                        pid=pid,
                        name=name,
                        used_memory_mb=used_mb,
                        process_type=proc_type,
                    )
        return sorted(seen.values(), key=lambda x: x.used_memory_mb, reverse=True)

    def _collect_nvml(self) -> list[GpuMetric]:
        assert pynvml is not None
        driver_version = self._decode(
            self._safe_call(pynvml.nvmlSystemGetDriverVersion, default="unknown")
        )
        cuda_int = self._safe_call(pynvml.nvmlSystemGetCudaDriverVersion_v2, default=0)
        cuda_version = f"{cuda_int // 1000}.{(cuda_int % 1000) // 10}" if cuda_int else "unknown"
        device_count = self._safe_call(pynvml.nvmlDeviceGetCount, default=0) or 0

        gpus: list[GpuMetric] = []
        for idx in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = self._decode(self._safe_call(pynvml.nvmlDeviceGetName, handle, default=f"GPU {idx}"))
            uuid = self._decode(self._safe_call(pynvml.nvmlDeviceGetUUID, handle, default=f"gpu-{idx}"))

            util = self._safe_call(pynvml.nvmlDeviceGetUtilizationRates, handle)
            gpu_util = float(util.gpu) if util is not None else 0.0
            mem_util = float(util.memory) if util is not None else 0.0

            mem = self._safe_call(pynvml.nvmlDeviceGetMemoryInfo, handle)
            total_mb = round(mem.total / (1024 * 1024), 1) if mem else 0.0
            used_mb = round(mem.used / (1024 * 1024), 1) if mem else 0.0
            free_mb = round(mem.free / (1024 * 1024), 1) if mem else 0.0
            mem_pct = round((used_mb / total_mb) * 100.0, 1) if total_mb > 0 else 0.0

            temp = self._safe_call(
                pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU
            )
            fan = self._safe_call(pynvml.nvmlDeviceGetFanSpeed, handle)
            power_mw = self._safe_call(pynvml.nvmlDeviceGetPowerUsage, handle)
            power_limit_mw = self._safe_call(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle)
            clock_gfx = self._safe_call(
                pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_GRAPHICS
            )
            clock_mem = self._safe_call(
                pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_MEM
            )
            pstate_raw = self._safe_call(pynvml.nvmlDeviceGetPerformanceState, handle)
            pcie_gen = self._safe_call(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
            pcie_width = self._safe_call(pynvml.nvmlDeviceGetCurrPcieLinkWidth, handle)

            temp_f = float(temp) if temp is not None else None
            gpus.append(
                GpuMetric(
                    index=idx,
                    name=name,
                    uuid=uuid,
                    driver_version=driver_version,
                    cuda_version=cuda_version,
                    utilization_gpu_pct=round(gpu_util, 1),
                    utilization_memory_pct=round(mem_util, 1),
                    memory_total_mb=total_mb,
                    memory_used_mb=used_mb,
                    memory_free_mb=free_mb,
                    memory_used_pct=mem_pct,
                    temperature_c=temp_f,
                    fan_speed_pct=float(fan) if fan is not None else None,
                    power_draw_w=round(power_mw / 1000.0, 1) if power_mw is not None else None,
                    power_limit_w=round(power_limit_mw / 1000.0, 1) if power_limit_mw is not None else None,
                    clock_graphics_mhz=int(clock_gfx) if clock_gfx is not None else None,
                    clock_memory_mhz=int(clock_mem) if clock_mem is not None else None,
                    pstate=f"P{pstate_raw}" if pstate_raw is not None else None,
                    pcie_link=f"Gen{pcie_gen} x{pcie_width}" if pcie_gen and pcie_width else None,
                    status=self._status_for_gpu(mem_pct, temp_f),
                    processes=self._collect_processes_nvml(handle),
                )
            )
        return gpus

    def _collect_nvidia_smi(self) -> list[GpuMetric]:
        query = (
            "index,name,uuid,driver_version,utilization.gpu,utilization.memory,"
            "memory.total,memory.used,memory.free,temperature.gpu,fan.speed,"
            "power.draw,power.limit,clocks.current.graphics,clocks.current.memory,pstate"
        )
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
        except Exception:
            return []

        def parse_float(v: str) -> float | None:
            v = v.strip()
            if not v or "N/A" in v or "Not Supported" in v:
                return None
            try:
                return float(v)
            except ValueError:
                return None

        gpus: list[GpuMetric] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 16:
                continue
            total_mb = parse_float(parts[6]) or 0.0
            used_mb = parse_float(parts[7]) or 0.0
            free_mb = parse_float(parts[8]) or 0.0
            mem_pct = round((used_mb / total_mb) * 100.0, 1) if total_mb > 0 else 0.0
            temp_c = parse_float(parts[9])
            clk_gfx = parse_float(parts[13])
            clk_mem = parse_float(parts[14])
            gpus.append(
                GpuMetric(
                    index=int(parts[0]),
                    name=parts[1],
                    uuid=parts[2],
                    driver_version=parts[3],
                    cuda_version="via-smi",
                    utilization_gpu_pct=parse_float(parts[4]) or 0.0,
                    utilization_memory_pct=parse_float(parts[5]) or 0.0,
                    memory_total_mb=round(total_mb, 1),
                    memory_used_mb=round(used_mb, 1),
                    memory_free_mb=round(free_mb, 1),
                    memory_used_pct=mem_pct,
                    temperature_c=temp_c,
                    fan_speed_pct=parse_float(parts[10]),
                    power_draw_w=parse_float(parts[11]),
                    power_limit_w=parse_float(parts[12]),
                    clock_graphics_mhz=int(clk_gfx) if clk_gfx is not None else None,
                    clock_memory_mhz=int(clk_mem) if clk_mem is not None else None,
                    pstate=parts[15] or None,
                    pcie_link=None,
                    status=self._status_for_gpu(mem_pct, temp_c),
                    processes=[],
                )
            )
        return gpus

    def _collect_system(self) -> SystemMetric:
        vm = psutil.virtual_memory()
        try:
            disk = psutil.disk_usage(self.disk_path)
        except Exception:
            disk = psutil.disk_usage(".")
        return SystemMetric(
            cpu_percent=round(psutil.cpu_percent(interval=None), 1),
            cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
            cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
            ram_total_gb=round(vm.total / (1024**3), 1),
            ram_used_gb=round(vm.used / (1024**3), 1),
            ram_percent=round(vm.percent, 1),
            disk_total_gb=round(disk.total / (1024**3), 1),
            disk_used_gb=round(disk.used / (1024**3), 1),
            disk_percent=round(disk.percent, 1),
        )

    def snapshot(self, record_history: bool = True) -> dict[str, Any]:
        """Take a single real-time GPU + host telemetry snapshot."""
        gpus = self._collect_nvml() if self._nvml_ready else self._collect_nvidia_smi()
        system = self._collect_system()
        now_ts = time.time()
        iso_time = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")

        if record_history and gpus:
            primary = gpus[0]
            self._history.append(
                {
                    "ts": now_ts,
                    "time": iso_time,
                    "gpu_util": primary.utilization_gpu_pct,
                    "vram_pct": primary.memory_used_pct,
                    "vram_used_mb": primary.memory_used_mb,
                    "temp_c": primary.temperature_c,
                    "power_w": primary.power_draw_w,
                    "cpu_pct": system.cpu_percent,
                }
            )

        return {
            "timestamp": now_ts,
            "time_label": iso_time,
            "backend": self._backend,
            "gpu_count": len(gpus),
            "gpus": [asdict(g) for g in gpus],
            "system": asdict(system),
            "history": list(self._history),
        }
