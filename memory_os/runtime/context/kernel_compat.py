"""Compatibility entrypoint for memory_os.runtime.context_kernel."""

from memory_os.runtime.context_kernel import *  # noqa: F401,F403
# star import 不导出下划线开头的名字，测试与内部调用仍按旧路径取它
from memory_os.runtime.context_kernel import _rewrite_pages  # noqa: F401,E402
