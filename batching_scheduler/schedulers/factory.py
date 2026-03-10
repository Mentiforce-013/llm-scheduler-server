from batching_scheduler.schedulers.base import BaseScheduler
from batching_scheduler.schedulers.naive import NaiveScheduler
from batching_scheduler.schedulers.dynamic import DynamicScheduler
from batching_scheduler.utils.config import ServerConfig

# A mapping of scheduler names to their corresponding classes
_SCHEDULER_REGISTRY = {
    "naive": NaiveScheduler,
    "dynamic": DynamicScheduler,
    # Future schedulers can be added here
    # "priority": PriorityScheduler,
}


class SchedulerFactory:
    """
    A factory class for creating scheduler instances.

    This class provides a centralized way to get a scheduler instance
    based on a string identifier, making the system easily extensible.
    """

    @staticmethod
    def create_scheduler(scheduler_name: str, config: ServerConfig) -> BaseScheduler:
        """
        Creates and returns a scheduler instance based on its name.

        Args:
            scheduler_name: The name of the scheduler to create.
            config: Server configuration used to initialize scheduler policy.

        Returns:
            An instance of the requested scheduler.

        Raises:
            ValueError: If the requested scheduler name is not registered.
        """
        scheduler_class = _SCHEDULER_REGISTRY.get(scheduler_name.lower())
        if not scheduler_class:
            raise ValueError(
                f"Unknown scheduler: '{scheduler_name}'. "
                f"Available schedulers: {list(_SCHEDULER_REGISTRY.keys())}"
            )
        return scheduler_class(config)
