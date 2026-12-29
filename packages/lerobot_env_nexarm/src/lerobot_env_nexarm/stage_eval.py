"""``lerobot-nexarm-eval``: ``lerobot-eval`` that also reports how far NexArm episodes got.

The stack-bowls env latches a flag per stage and reports the flags as LeRobot episode metrics
(``info["metrics"]["stage/<name>"]``), which reach this process from async env workers too. Under this wrapper
the results gain ``pc_<stage>``, the percentage of episodes that reached each stage, next to ``pc_success`` in
``overall``, ``per_group`` and each ``per_task`` entry; ``per_task`` also lists each episode's ``stages``.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from lerobot_robot_nexarm.nexarm_sim.stack_bowls_task import STAGES


def stage_rates(episodes: list[dict[str, bool]]) -> dict[str, float]:
    """Percent of episodes that reached each stage, as ``pc_<stage>``; empty if no stage was logged."""
    names = list(dict.fromkeys(name for episode in episodes for name in episode))
    return {f"pc_{name}": float(np.mean([ep.get(name, False) for ep in episodes]) * 100) for name in names}


def episode_stages(episode: dict[str, Any]) -> dict[str, bool]:
    """The stage flags at the end of one ``per_episode`` entry of LeRobot's ``eval_policy``, in task order."""
    metrics = episode.get("metrics", {})
    return {name: bool(metrics[f"stage/{name}"]) for name in STAGES if f"stage/{name}" in metrics}


def eval_policy_all_with_stages(eval_policy_all: Callable[..., dict], envs: dict, **kwargs: Any) -> dict:
    """Run LeRobot's ``eval_policy_all`` and add the stage rates of every task, group and the overall run."""
    from lerobot.scripts import lerobot_eval

    eval_policy = lerobot_eval.eval_policy
    stages: dict[int, list[dict[str, bool]]] = {}  # by id of the task's vector env

    def eval_policy_keeping_stages(env: Any, *args: Any, **eval_kwargs: Any) -> dict:
        result = eval_policy(env, *args, **eval_kwargs)
        stages[id(env)] = [episode_stages(episode) for episode in result["per_episode"]]
        return result

    # eval_policy reports each episode's metrics, but eval_policy_all drops them from its result.
    setattr(lerobot_eval, "eval_policy", eval_policy_keeping_stages)  # noqa: B010
    try:
        info = eval_policy_all(envs=envs, **kwargs)
    finally:
        setattr(lerobot_eval, "eval_policy", eval_policy)  # noqa: B010

    by_group: dict[str, list[dict[str, bool]]] = {}
    for task in info["per_task"]:
        episodes = stages[id(envs[task["task_group"]][task["task_id"]])]
        if any(episodes):
            task["metrics"]["stages"] = episodes
            task["metrics"].update(stage_rates(episodes))
            by_group.setdefault(task["task_group"], []).extend(episodes)
    for group, episodes in by_group.items():
        info["per_group"][group].update(stage_rates(episodes))
    info["overall"].update(stage_rates([ep for episodes in by_group.values() for ep in episodes]))
    return info


def main() -> None:
    """``lerobot-eval`` with ``pc_<stage>`` rates in its log and ``eval_info.json``."""
    import functools

    from lerobot.scripts import lerobot_eval

    original = lerobot_eval.eval_policy_all
    # eval_main calls eval_policy_all by its module-level name.
    setattr(  # noqa: B010
        lerobot_eval, "eval_policy_all", functools.partial(eval_policy_all_with_stages, original)
    )
    lerobot_eval.main()


if __name__ == "__main__":
    main()
