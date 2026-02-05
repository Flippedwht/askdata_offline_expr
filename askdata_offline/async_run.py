
import asyncio


import sys
from typing import Any, Coroutine, TypeVar

def _in_interactive_mode() -> bool:
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            return True
    except Exception:
        pass

    # Detect if stdin is a TTY (interactive console)
    return bool(sys.flags.interactive or hasattr(sys, "ps1"))

T = TypeVar("T")

def run_async_safely(coro: Coroutine[Any, Any, T]) -> T:
    """
    Runs a coroutine safely whether or not an event loop is already running.
    Detects interactive environments (e.g., Jupyter/IPython) and behaves correctly.
    """


    if _in_interactive_mode():
        # Interactive (e.g., Jupyter) → patch and reuse current loop
        try:
            loop = asyncio.get_running_loop()
            import nest_asyncio
            nest_asyncio.apply()
            result = loop.run_until_complete(coro)
            loop.stop()
            return result
        except RuntimeError:
            # Shouldn’t happen, but fallback
            return asyncio.run(coro)
    else:
        # Normal script execution → use clean asyncio.run()
        return asyncio.run(coro)

