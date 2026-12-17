"""Console progress reporting for training and evaluation runs."""

from collections import Counter, defaultdict, deque
import logging
import time

import numpy as np


_RECENT_EPISODES = 10
_ENTROPY_WINDOW = 5
_LOW_ENTROPY = 0.5


def console_logger(name="marl.run"):
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "(%(process)d) [%(levelname).1s] - (%(asctime)s) >> %(message)s",
            datefmt="%m/%d %H:%M:%S",
        ))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


class RunLogger:
    """Reports throughput, per-agent losses, recent episodes and action mix."""

    def __init__(self, config, project_name=None, print_train_log=True):
        self.config = config
        self.project_name = project_name
        self.print_train_log = print_train_log
        self._log = console_logger()
        self._actions = Counter()
        self._episode_returns = deque(maxlen=_RECENT_EPISODES)
        self._episode_found = deque(maxlen=_RECENT_EPISODES)
        self._entropies = defaultdict(lambda: deque(maxlen=_ENTROPY_WINDOW))
        self._last_report = (time.time(), 0, 0)

    def info(self, *args, **kwargs):
        self._log.info(*args, **kwargs)

    def debug(self, *args, **kwargs):
        self._log.debug(*args, **kwargs)

    def warning(self, *args, **kwargs):
        self._log.warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        self._log.error(*args, **kwargs)

    def critical(self, *args, **kwargs):
        self._log.critical(*args, **kwargs)

    def update_action_stats(self, step_infos):
        """Count action outcomes from lists of per-environment step infos."""
        for infos in step_infos:
            for info in infos:
                if info.get("is_noop", False):
                    self._actions["noop"] += 1
                elif info.get("is_invalid", False):
                    self._actions["invalid"] += 1
                else:
                    self._actions["valid"] += 1

    def action_summary(self, reset=False):
        total = sum(self._actions.values())
        summary = {
            f"{kind}_pct": 100 * self._actions[kind] / total if total else 0.0
            for kind in ("valid", "invalid", "noop")
        }
        summary["total"] = total
        if reset:
            self._actions.clear()
        return summary

    def log_progress(self, infos, update, step, total_steps, loss_dict=None, label="Train"):
        now = time.time()
        then, last_update, last_step = self._last_report
        elapsed = max(now - then, 1e-6)
        self._last_report = (now, update, step)
        self.info(f"Update {update} | environment steps {step}/{total_steps} "
                  f"({100 * step / total_steps:.2f}%)")
        self.info(f"  {(update - last_update) / elapsed:.1f} updates/s, "
                  f"{(step - last_step) / elapsed:.1f} steps/s")
        if loss_dict is not None:
            self._report_losses(loss_dict)
        if infos:
            self._report_episodes(infos, label)
        actions = self.action_summary(reset=True)
        if actions["total"]:
            self.info(
                f"  Actions: valid {actions['valid_pct']:.1f}% | invalid "
                f"{actions['invalid_pct']:.1f}% | no-op {actions['noop_pct']:.1f}% "
                f"(n={actions['total']})"
            )
        self.info("-" * 43)

    def _report_losses(self, losses):
        agents = sorted(
            int(key[len("agent_"):-len("/entropy")])
            for key in losses if key.startswith("agent_") and key.endswith("/entropy")
        )
        self.info(f"  {'agent':>5} | {'value loss':>12} | {'policy loss':>12} | {'entropy':>10}")
        for agent in agents:
            entropy = losses.get(f"agent_{agent}/entropy", 0.0)
            self._entropies[agent].append(entropy)
            self.info(
                f"  {agent:>5} | {losses.get(f'agent_{agent}/value_loss', 0.0):>12.5f} | "
                f"{losses.get(f'agent_{agent}/actor_loss', 0.0):>12.5f} | {entropy:>10.5f}"
            )
        for agent in agents:
            recent = self._entropies[agent]
            if len(recent) == _ENTROPY_WINDOW and max(recent) < _LOW_ENTROPY:
                self.warning(
                    f"Agent {agent} entropy very low ({recent[-1]:.4f}); policy may be collapsing"
                )

    def _report_episodes(self, infos, label):
        found_now = 0
        for info in infos:
            self._episode_returns.append(float(np.sum(info["episode_reward"])))
            found = info.get("unique_found", 0)
            self._episode_found.append(found)
            found_now += found
        returns = np.array(self._episode_returns)
        tag = "Train" if label == "Train" else "Eval"
        self.info(f"  [{tag}] last {len(returns)} episodes: return {returns.mean():.3f} "
                  f"(std {returns.std() if len(returns) > 1 else 0.0:.3f}), "
                  f"molecules found per episode {np.mean(self._episode_found):.1f}")
        self.info(f"  [{tag}] molecules found in this batch: {found_now}")
