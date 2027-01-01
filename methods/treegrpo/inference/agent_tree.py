"""One expansion round of Tree-GRPO with either batch or online admission."""

import random
import re
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass, replace

TURNS = 3
ACTION = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
INVALID = (
    "\nMy previous action is invalid. If I want to search, I should put the query between "
    "<search> and </search>. If I want to give the final answer, I should put the answer "
    "between <answer> and </answer>. Let me try again.\n"
)


@dataclass(frozen=True)
class Layout:
    roots: int
    sites: int
    siblings: int
    probability: float | None = None

    def __post_init__(self):
        if self.probability is not None and (not 0 <= self.probability <= 1 or self.sites != TURNS + 1):
            raise ValueError("Online branching requires a probability in [0,1] and one trial per eligible depth")

    @property
    def children(self):
        return self.sites * self.siblings

    @property
    def width(self):
        """Maximum answers, including the roots. Online draws can return fewer."""
        return self.roots * (1 + self.children)


TREE6 = Layout(2, 2, 1)
TREE30 = Layout(6, 2, 2)
ONLINE = Layout(6, TURNS + 1, 2, probability=5 / 6)
IID6 = Layout(6, 0, 0)
IID30 = Layout(30, 0, 0)


@dataclass(frozen=True)
class Path:
    tree: int
    slot: int  # zero is the initial trajectory
    depth: int
    ids: tuple[int, ...]

    @property
    def key(self):
        return self.tree, self.slot


def fork_order(seed, tree, slot):
    """First choice is uniform. The remaining order handles early termination.

    Given k eligible states, the first valid depth in a random permutation is
    uniform on [0, k). Separate permutations allow two draws of the same state.
    """
    depths = list(range(TURNS + 1))
    random.Random(f"fork/{seed}/{tree}/{slot}").shuffle(depths)
    return depths


def online_slots(seed, layout, tree, depth):
    """Use a separate random stream per decision, independent of engine completion order."""
    if random.Random(f"online/{seed}/{tree}/{depth}").random() < layout.probability:
        start = 1 + depth * layout.siblings
        return range(start, start + layout.siblings)
    return range(0)


def decode(mode, seed, prompt, engine, encode, submit_search, *, layout=TREE6, order=fork_order):
    """Submit (path, seed) to engine. step() returns finished (key, text, token IDs) triples.

    submit_search takes a list of queries and returns a Future of passage strings. Only the original
    trajectories are eligible fork sites, even when children finish first.
    """
    online = layout.probability is not None
    if mode not in ("batch", "stream", "online") or (mode == "online") != online:
        raise ValueError(mode)
    # Draw once per site. Siblings inherit the same prefix but get distinct sampling seeds.
    choices = {}
    for tree in range(layout.roots):
        for site in range(0 if online else layout.sites):
            depths = order(seed, tree, site + 1)
            for sibling in range(layout.siblings):
                choices[tree, site * layout.siblings + sibling + 1] = depths
    # Only the historical fixed-width trees need old states for retrospective forks.
    states = [[] for _ in range(layout.roots)] if choices else None
    eligible = [0] * layout.roots
    ready, active, finished, waiting = [], {}, [], {}
    answers, splits = {}, {}
    expanded = False
    tokens = searches = early = invalid = 0

    def branch(key, depth):
        splits[key] = depth
        ready.append(replace(states[key[0]][depth], slot=key[1]))

    def admit(path):
        nonlocal early
        ready.append(path)
        if path.slot == 0:
            eligible[path.tree] += 1
            if online:
                # Admit the root continuation and every selected sibling together.
                for slot in online_slots(seed, layout, path.tree, path.depth):
                    child = replace(path, slot=slot)
                    splits[child.key] = path.depth
                    ready.append(child)
                    early += 1
                return
            if states is None:
                return
            states[path.tree].append(path)
            if mode == "stream":
                for key, depths in choices.items():
                    if key[0] == path.tree and depths[0] == path.depth:
                        branch(key, path.depth)
                        early += 1

    def close_tree(tree):
        for key, depths in choices.items():
            if key[0] == tree and key not in splits:
                branch(key, next(d for d in depths if d < len(states[tree])))

    def advance(path, observation):
        ids = path.ids + tuple(encode(observation)[:500])
        admit(replace(path, depth=path.depth + 1, ids=ids[-4096:]))

    for i in range(layout.roots):
        admit(Path(i, 0, 0, tuple(prompt)))

    while ready or active or waiting or finished:
        # Batch mode waits for every generation and retrieval in a turn.
        if mode != "batch" or not (active or waiting):
            for path in ready:
                draw = random.Random(f"sample/{seed}/{path.tree}/{path.slot}/{path.depth}")
                engine.start(path, draw.randrange(2**31))
                active[path.key] = path
            ready.clear()

        if active:
            for key, text, ids in engine.step():
                tokens += len(ids)
                finished.append((active.pop(key), text, ids))
        elif waiting:
            wait(waiting, return_when=FIRST_COMPLETED)

        if mode != "batch" or not active:
            requests = []
            for path, text, ids in finished:
                match = ACTION.search(text)
                action, content = (match[1], match[2].strip()) if match else (None, "")
                if action == "answer" or path.depth == TURNS:
                    answers[path.key] = content if action == "answer" else None
                    if mode == "stream" and choices and path.slot == 0:
                        close_tree(path.tree)
                    continue
                path = replace(path, ids=path.ids + tuple(ids))
                if action == "search":
                    searches += 1
                    requests.append((path, content))
                else:
                    invalid += 1
                    advance(path, INVALID)
            if requests:
                future = submit_search([query for _, query in requests])
                waiting.setdefault(future, []).append([path for path, _ in requests])
            finished.clear()

        for future in list(waiting):
            if future.done():
                for paths in waiting.pop(future):
                    for path, docs in zip(paths, future.result(), strict=True):
                        advance(path, f"\n\n<information>{docs.strip()}</information>\n\n")

        if mode == "batch" and not expanded and len(answers) == layout.roots:
            for tree in range(layout.roots):
                close_tree(tree)
            expanded = True

    if not online and splits.keys() != choices.keys():
        raise RuntimeError("Incomplete tree")
    if answers.keys() != {(i, 0) for i in range(layout.roots)} | splits.keys():
        raise RuntimeError("Missing or unexpected path")
    return {
        "answers": [answers[k] for k in sorted(answers)],
        "fork_depths": [splits[k] for k in sorted(splits)],
        "fork_roots": [k[0] for k in sorted(splits)],
        "eligible": eligible,
        "early_forks": early,
        "generated_tokens": tokens,
        "searches": searches,
        "invalid_actions": invalid,
    }
