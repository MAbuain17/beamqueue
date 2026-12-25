"""Causal measurement queue and independent, full-information scoring."""
from dataclasses import dataclass

import numpy as np

from .policies import features, priority


@dataclass(frozen=True)
class Channel:
    delay: int = 1
    loss: float = .10
    k: int = 1

    def __post_init__(self):
        if type(self.delay) is not int or type(self.k) is not int:
            raise ValueError("Delay and scan count must be integers")
        if self.delay < 1 or self.k < 1 or self.k*self.delay > 4 or not 0 <= self.loss <= 1:
            raise ValueError("Infeasible measurement queue")


def take(a, beam):
    return np.take_along_axis(a, beam[..., None], -1)[..., 0]


class Batch:
    """Vectorise over disjoint cells and loss masks. Ignore right padding in metrics."""

    def __init__(self, traces, repeats=8, seed=2051):
        self.keys = list(traces)
        self.lengths = [len(x) for x in traces.values()]
        self.repeats = repeats
        steps = max(self.lengths)
        x = np.stack([np.pad(a, ((0, steps-len(a)), (0, 0), (0, 0)), mode="edge")
                      for a in traces.values()], axis=1)
        self.x = x.repeat(repeats, axis=1)
        self.peak = self.x.max(-1)
        self.best = self.x.argmax(-1)
        self.margin = self.peak - np.partition(self.x, -2, axis=-1)[..., -2]
        # All policies face the same erasure field by cell, mask, time and link.
        self.draw = np.random.default_rng(seed).random(self.best.shape)

    def run(self, name, bonus=0, model=None, channel=Channel()):
        d, k = channel.delay, channel.k
        best = self.best
        held = np.empty_like(best)
        held[0] = best[0]
        stamp = np.zeros_like(best[0])
        ref, margin = self.peak[0], self.margin[0]
        requested = np.zeros_like(best, dtype=bool)
        delivered = np.zeros_like(requested)
        last_request = np.full_like(stamp, -d)
        prev = ref
        for t in range(1, len(best)):
            s = t-d
            if s > 0:
                delivered[t] = requested[s] & (self.draw[s] >= channel.loss)
                stamp = np.where(delivered[t], s, stamp)
                ref = np.where(delivered[t], self.peak[s], ref)
                margin = np.where(delivered[t], self.margin[s], margin)
                held[t] = np.where(delivered[t], best[s], held[t-1])
            else:
                held[t] = held[t-1]
            serving = take(self.x[t], held[t])
            # A newly delivered one-step scan includes yesterday's peak.
            # With longer delay do not reconstruct an unobserved previous reading.
            prior = np.where(delivered[t], ref if d == 1 else serving, prev)
            obs = features(t-stamp, ref, serving, prior, margin, held[t])
            scores = priority(name, bonus, obs, model, t, k)
            available = (t-last_request) >= d
            if np.any(available.sum(1) < k) or not np.isfinite(scores).all():
                raise ValueError("Invalid schedule")
            chosen = np.argsort(-np.where(available, scores, -np.inf), axis=1, kind="stable")[:, :k]
            np.put_along_axis(requested[t], chosen, True, axis=1)
            last_request = np.where(requested[t], t, last_request)
            prev = serving
        # No instant-best field is passed to a candidate.
        regret = self.peak - take(self.x, held)
        return dict(held=held, requested=requested, delivered=delivered, regret=regret)

    def metrics(self, result, channel):
        for i, (key, n) in enumerate(zip(self.keys, self.lengths, strict=True)):
            idx = (slice(1, n), slice(i*self.repeats, (i+1)*self.repeats))
            loss = result["regret"][idx]
            requests = result["requested"][idx]
            if not np.all(requests.sum(2) == channel.k):
                raise ValueError("Budget mismatch")
            hit = loss > 3
            yield dict(cell=key, steps=n-1, miss_pct=100*hit.mean(),
                       mean_db=loss.mean(), p95_db=np.percentile(loss, 95),
                       worst_link_pct=100*hit.mean((0, 1)).max(),
                       scans=4+channel.k*(n-1), readings=256+(4+64*channel.k)*(n-1),
                       delivered=result["delivered"][idx].sum()/self.repeats)
