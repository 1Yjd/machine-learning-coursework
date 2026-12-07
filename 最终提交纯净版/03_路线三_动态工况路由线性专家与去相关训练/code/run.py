import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared_benchmark"))
from final_runner import main

if __name__ == "__main__":
    main(default_route="3")
