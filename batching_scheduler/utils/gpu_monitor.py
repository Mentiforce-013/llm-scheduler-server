import logging
from typing import Optional, Dict

import torch

logger = logging.getLogger(__name__)


class GPUMonitor:
    """
    Utility class for monitoring GPU memory usage.
    
    Provides methods to retrieve GPU memory statistics when CUDA is available.
    Falls back gracefully when running on CPU-only systems.
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.cuda_available = torch.cuda.is_available() and device.startswith("cuda")
        
        if not self.cuda_available and device.startswith("cuda"):
            logger.warning(
                f"CUDA device requested ({device}) but CUDA not available. "
                "GPU memory monitoring will be disabled."
            )
    
    def get_memory_stats(self) -> Optional[Dict[str, int]]:
        """
        Returns current GPU memory statistics.
        
        Returns:
            Dictionary with 'allocated', 'reserved', and 'peak' memory in bytes,
            or None if CUDA is not available.
        """
        if not self.cuda_available:
            return None
        
        try:
            device_id = 0
            if ":" in self.device:
                device_id = int(self.device.split(":")[1])
            
            return {
                "allocated": torch.cuda.memory_allocated(device_id),
                "reserved": torch.cuda.memory_reserved(device_id),
                "peak": torch.cuda.max_memory_allocated(device_id),
            }
        except Exception as e:
            logger.error(f"Error retrieving GPU memory stats: {e}")
            return None
    
    def reset_peak_stats(self):
        """Resets peak memory statistics."""
        if self.cuda_available:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception as e:
                logger.error(f"Error resetting GPU memory stats: {e}")
    
    def get_memory_summary(self) -> str:
        """
        Returns a human-readable memory summary.
        
        Returns:
            Formatted string with memory statistics in MB/GB.
        """
        stats = self.get_memory_stats()
        if stats is None:
            return "GPU monitoring not available (CPU mode)"
        
        allocated_mb = stats["allocated"] / (1024 ** 2)
        reserved_mb = stats["reserved"] / (1024 ** 2)
        peak_mb = stats["peak"] / (1024 ** 2)
        
        return (
            f"GPU Memory - Allocated: {allocated_mb:.2f} MB, "
            f"Reserved: {reserved_mb:.2f} MB, "
            f"Peak: {peak_mb:.2f} MB"
        )

