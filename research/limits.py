"""How much could any method find? A perfect learner has to pick the one true pattern out of many that are pure luck.

python research/limits.py        about 1 minute. Used in NEW_PLAN.md

Simplified on purpose: the wrong patterns are independent of each other, the true one is exactly in the list, every
year has the same risk, and markets that share the pattern are independent. Learning starts after 2.5 years, like
2010 to 2013, and goes on for eleven traded years. Nothing here uses market data.
"""
import numpy as np

BEFORE, YEARS = 2.55, 11
GUESSES = np.array([0.5, 1, 1.5, 2, 3])  # the learner does not know the strength, nor whether to go with or against


def learner(patterns, strength, markets=1, runs=300, seed=0):
    """Share of runs that pass the exam's first mark, and the average Sharpe ratio reached."""
    rng, true, reached = np.random.default_rng(seed), strength * markets ** 0.5, np.zeros(runs)
    for run in range(runs):
        past, time = rng.normal(0, BEFORE ** 0.5, patterns), BEFORE
        past[0] += true * BEFORE
        for _ in range(YEARS):
            fit = np.stack([np.logaddexp(g * past, -g * past) - g * g * time / 2 for g in GUESSES])
            belief = np.exp(fit - fit.max())
            weight = (belief * GUESSES[:, None] * np.tanh(GUESSES[:, None] * past)).sum(0)
            year = rng.normal(0, 1, patterns)
            year[0] += true
            reached[run] += weight @ year / np.sqrt(weight @ weight) / YEARS
            past += year
            time += 1
    return (reached > 2.2414 / YEARS ** 0.5).mean(), reached.mean()


if __name__ == "__main__":
    for patterns in (1, 10, 100, 1000):
        print(f"{patterns} patterns, one market:", *(f"strength {s}: {learner(patterns, s)[0]:.0%} " for s in (0.5, 1, 1.5, 2)))
    for markets in (1, 2, 4, 8):
        print(f"1000 patterns, {markets} markets:", *(f"strength {s}: {learner(1000, s, markets, 150)[0]:.0%} " for s in (0.5, 0.75, 1)))
