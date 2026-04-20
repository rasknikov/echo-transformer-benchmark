import os
import platform

import torch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory_mb(device):
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def clear_device_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


class PeakMemoryMeter:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cpu_peak_mb = 0.0
        self._psutil = None
        self._resource = None

        if self.device.type != "cuda":
            try:
                import psutil

                self._psutil = psutil
            except Exception:
                try:
                    import resource

                    self._resource = resource
                except Exception:
                    self._resource = None

    def start(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            return

        self.sample_cpu()

    def sample_cpu(self):
        rss_mb = None

        if self._psutil is not None:
            process = self._psutil.Process(os.getpid())
            rss_mb = process.memory_info().rss / (1024**2)
        elif self._resource is not None:
            usage = self._resource.getrusage(self._resource.RUSAGE_SELF)
            rss = usage.ru_maxrss
            if platform.system() == "Darwin":
                rss_mb = rss / (1024**2)
            else:
                rss_mb = rss / 1024

        if rss_mb is not None:
            self.cpu_peak_mb = max(self.cpu_peak_mb, rss_mb)

    def peak_mb(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() / (1024**2)

        self.sample_cpu()
        return self.cpu_peak_mb

    def metric_name(self):
        if self.device.type == "cuda":
            return "torch.cuda.max_memory_allocated_mb"
        return "cpu_peak_rss_mb"
