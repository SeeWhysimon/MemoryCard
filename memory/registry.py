"""One frozen MemoryCard instance per worker. Collection has no context."""
from environment.factory import benchmark_name
from experiment.config import resolve_project_path
from .memorycard.runtime import MemoryCard
from .none import NoMemory


def available_memory_strategies():
    return ("none", "memorycard")


def create_memory(config):
    settings = config["memory"]
    if settings["strategy"] == "none":
        return NoMemory()
    if settings["strategy"] != "memorycard":
        raise ValueError("Unsupported memory strategy")
    memory = MemoryCard(benchmark_name(config), settings["top_k"], settings["max_chars"])
    memory.load_seed(resolve_project_path(settings["seed_file"]))
    return memory


def create_task_memories(config, tasks, store):
    memory = create_memory(config)
    return {task["task_id"]: memory for task in tasks}
