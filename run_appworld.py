from pathlib import Path

from run_alfworld import main


if __name__ == "__main__":
    main(default_config=Path("configs/experiments/appworld_memorycard_eval.yaml"))
