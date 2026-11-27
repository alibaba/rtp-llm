"""Default pip locks and wheel metadata for the CUDA 13 dependency profile."""

CUDA13_X86_WHEEL_REQUIREMENTS = ["nvidia-cutlass-dsl[cu13]==4.8.1"]
CUDA13_ARM_WHEEL_REQUIREMENTS = ["nvidia-cutlass-dsl[cu13]==4.8.1"]

CUDA13_X86_REQUIREMENTS_LOCK = "@rtp_pip_deps//:requirements_lock_torch_gpu_cuda13.txt"
CUDA13_ARM_REQUIREMENTS_LOCK = "@rtp_pip_deps//:requirements_lock_cuda13_arm.txt"
