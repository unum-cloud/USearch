"""One Proximity Graph for Search & Sparse Products across RAM, VRAM & NVMe.

File: python/usearch/__init__.py
Author: Ash Vardanian
Date: May 10, 2023
"""

from usearch.lib import *  # noqa: F403
from usearch.lib import Status, __getattr__, __version__


async def _settled(call):
    """Answers what `call.wait()` answers, without parking a thread on the call.

    Polls `call.status`, and while it is deferred, re-polls on the next turn of the running loop
    through a future `loop.call_soon` resolves, then calls `wait()`, which no longer blocks.
    """
    import asyncio

    def resolve(turn):
        # A cancelled task leaves its turn done; setting it again logs and keeps the task alive.
        if not turn.done():
            turn.set_result(None)

    loop = asyncio.get_running_loop()
    while call.status == Status.DEFERRED:
        turn = loop.create_future()
        loop.call_soon(resolve, turn)
        await turn
    return call.wait()
