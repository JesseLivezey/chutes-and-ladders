from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

if TYPE_CHECKING:
    from pathlib import Path

chutes = {
    16: 6,
    48: 26,
    49: 11,
    56: 53,
    62: 19,
    64: 60,
    87: 24,
    93: 73,
    95: 75,
    98: 78,
}

ladders = {
    1: 38,
    4: 14,
    9: 31,
    21: 42,
    28: 84,
    36: 44,
    51: 67,
    71: 91,
    80: 100
}

print(f"Number of chutes: {len(chutes)}")
print(f"Number of ladders: {len(ladders)}")

transition_mat = np.zeros((101, 101))

for start in range(100):
    for roll in range(1, 7):
        end = start + roll
        if end > 100:
            continue
        end = chutes.get(end, end)
        end = ladders.get(end, end)
        transition_mat[start, end] += 1
transition_mat[100, 100] += 1
transition_mat /= transition_mat.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(1)
ax.imshow(transition_mat, cmap='gray_r', origin="lower")
ax.set_xlabel("End Square")
ax.set_ylabel("Start Square")
fig.tight_layout()
plt.savefig("transition.png", dpi=150)

def make_hist_gif(n_turns: int, fname: Path, fps: float = 3):
    """Make a gif of the square distribution across turns."""
    fig, ax = plt.subplots(1)
    ax.set_yscale("log")
    x = np.zeros(101)
    x[0] = 1
    bars = ax.bar(np.arange(101), x, color=["k"] * 100 + ["r"])
    text = ax.text(1, 0.75, "Turn: 0", va="top")
    ax.set_ylim(1e-5, 1e-0)
    ax.set_xlim(0, 101)
    ax.set_xlabel("Square")
    ax.set_ylabel("Probability of Being on Square")
    fig.tight_layout()

    def animate(ii):
        if ii > 0:
            x[:] = x @ transition_mat
            x[:]= x / x.sum()
            text.set_text(f"Turn: {ii}")
        for idx, bar in enumerate(bars):
            bar.set_height(x[idx]) 
        return bars, text

    ani = animation.FuncAnimation(
        fig, animate, repeat=True, frames=n_turns, interval=50
    )

    writer = animation.PillowWriter(fps=fps, metadata={"artist": "Me"}, bitrate=1800)
    ani.save(fname, writer=writer)

make_hist_gif(20, 'dist.gif', fps=1)

def sim_games(n_games: int, rng: np.random.Generator):
    n_turns = np.zeros(n_games, dtype=int)
    for ii in range(n_games):
        idx = 0
        turn = 0
        while idx < 100:
            idx = rng.choice(101, size=1, p=transition_mat[idx]).item()
            turn += 1
        n_turns[ii] = turn
    return n_turns
rng = np.random.default_rng(20260115)
turns = sim_games(10000, rng)
fig, ax = plt.subplots(1)
ax.hist(turns, bins=np.linspace(0, max(turns), max(turns) + 1), cumulative=-1, density=True)
ax.set_xlabel("Number of Turns")
ax.set_ylabel("Fraction of Games Still Going")
#ax.set_ylim(None, 1)
ax.set_xlim(0, max(turns))

p_not_done = []
x = np.zeros(101)
x[0] = 1
p_not_done.append(1 - x[-1])
for ii in range(max(turns)):
    x = x @ transition_mat
    p_not_done.append(1 - x[-1])
p_not_done = np.array(p_not_done)
ax.plot(np.arange(max(turns) + 1), p_not_done, c='k')
ax.set_yscale('log')
fig.tight_layout()
plt.savefig("length.png", dpi=150)

fig, ax = plt.subplots(1)
four_turns = np.stack([rng.permutation(turns) for _ in range(4)], axis=0)
four_turns = np.max(four_turns, axis=0)
ax.hist(four_turns, bins=np.linspace(0, max(four_turns), max(four_turns) + 1), cumulative=-1, density=True)
ax.set_xlabel("Number of Turns")
ax.set_ylabel("Fraction of 4 Player Games Still Going")
ax.set_xlim(0, max(turns))

p_4_not_done = 1 - (1 - p_not_done)**4
ax.plot(np.arange(max(turns) + 1), p_4_not_done, c='k')
ax.set_yscale('log')
fig.tight_layout()
plt.savefig("length4.png", dpi=150)