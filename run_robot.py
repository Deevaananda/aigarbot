from pathlib import Path
import os
import sys

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(ROOT / ".env", override=False)

from garbage_bot.main import main
from garbage_bot.remote_manual import run_manual_remote


if __name__ == "__main__":
    mode = os.getenv("ROBOT_MODE", "auto").strip().lower()
    if mode in {"remote", "manual"}:
        run_manual_remote()
    else:
        main()
