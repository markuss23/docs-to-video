"""Start the app: uv run python main.py"""

import multiprocessing
import os
from pathlib import Path

if __name__ == "__main__":
    # Imported here, because every scene check and render starts a process that loads this file again.
    import uvicorn

    from videomaker.graph import make_llm
    from videomaker.server import create_app

    app = create_app(Path(__file__).parent / "projects", make_llm())
    try:
        uvicorn.run(app, host="127.0.0.1", port=8000)
    except KeyboardInterrupt:
        pass
    # A normal exit would wait minutes for LangGraph's worker threads. Finished steps are already saved.
    for process in multiprocessing.active_children():
        process.kill()
    os._exit(0)
