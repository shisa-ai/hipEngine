"""What the prompt cache keeps, gives back and still owns when its memory is short.

One server with 1,100 MiB for K/V pages and stored state goes through four phases:
eight agents that take turns, a conversation that branches, more conversations at once
than fit, and rest. At rest the pool's account has to agree with the memory that is
really allocated, and a request that finds its prompt has to draft as a cold one does.
"""
from __future__ import annotations

import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

MODEL = Path(os.environ.get(
    "HIPENGINE_QWEN35_MOE_GGUF", "/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))
PAGE = 256


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (_hip_available() and MODEL.is_file()), reason=f"requires ROCm and {MODEL.name}")


def _talk(name, turn, lines=70):
    """The messages of one conversation. Every turn repeats those before it."""

    log = " ".join(f"{name} stored crate {n} on shelf {n * 7 % 13}." for n in range(lines))
    messages = [{"role": "user", "content": f"{log}\nWhat does {name} do?"}]
    for n in range(turn):
        more = " ".join(f"{name} moved crate {n}-{k} to dock {k % 5}." for k in range(30))
        messages += [{"role": "assistant", "content": f"{name} stores crates."},
                     {"role": "user", "content": f"{more}\nAnd what happened in round {n}?"}]
    return messages


def _live():
    """Device allocations of this process that were not freed, by address."""

    from hipengine.core import memory

    return dict(memory._MEMORY_STATS._live)


def _owned(loop):
    """Device memory of stored state, by address: live, idle and in quarantine."""

    from hipengine.generation.qwen35_gguf_prompts import snapshots

    owned = {}
    for snapshot in snapshots(loop._prompts.states()):
        owned.update(snapshot.device_allocations)
    for arenas in loop._known_prefix_arena_pools():
        owned.update(arenas.device_allocations)
    store = loop._mtp2_adapter._prefix_checkpoint_store_instance
    for key in () if store is None else store.token_keys():
        owned.update(store.device_allocations_for(key))
    return owned


def _set_aside(loop):
    """What sizing leaves out of the pool because prompts are cached: the same sizing without the cache."""

    generator, runner = loop.generator, loop._shared_runner
    positions = loop._resident_sessions()[0].scratch.max_positions
    size = lambda: generator.kv_pool_execution_reserve_bytes(
        runner, max_positions=int(positions), serving_capacity=loop.capacity)
    recorded, reserve, mode = loop._prefix_state_reserved_bytes, size(), generator._sizing_prefix_cache_mode
    generator._sizing_prefix_cache_mode = lambda: "off"
    try:
        without = size()
    finally:
        generator._sizing_prefix_cache_mode = mode
    assert sum(recorded) == reserve - without > 0
    return reserve - without


def _check_account(loop):
    """What is allocated is either set aside by sizing or charged to the pool."""

    owned = _owned(loop)
    live = _live()
    assert owned and all(live.get(ptr) == size for ptr, size in owned.items())
    set_aside = _set_aside(loop)
    pool = loop._kv_pool
    charged = sum(item.bytes for item in pool.resident_consumers if item.name == "stored_prompts")
    assert sum(owned.values()) <= set_aside + charged
    assert pool.accounted_bytes <= pool.budget_bytes
    return owned, charged


def test_stored_prompts_under_memory_pressure(monkeypatch):
    from fastapi.testclient import TestClient

    from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner as Loop
    from hipengine.server import ServerConfig, create_app

    monkeypatch.setenv("HIPENGINE_KV_POOL_MEMORY_BUDGET_MIB", "1100")
    loops, accepted = [], []
    release = Loop._release_row_resources

    def observed_release(self, row, **kwargs):
        loops[:] = [self]
        accepted.append(tuple(row.mtp2_accepted_counts))
        return release(self, row, **kwargs)

    monkeypatch.setattr(Loop, "_release_row_resources", observed_release)
    config = ServerConfig(model=str(MODEL), served_model_name="m", max_context_tokens=8192,
                          max_active_requests=4, startup_chat_smoke=False)
    with TestClient(create_app(config)) as client:
        def ask(messages, tokens=24, **options):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": tokens, "temperature": 0, "ignore_eos": True,
                "reasoning_effort": "none", "messages": messages, **options})
            assert response.status_code == 200, response.text
            body = response.json()
            usage = body["usage"]
            return (body["choices"][0]["message"]["content"], usage["prompt_tokens"],
                    usage["prompt_tokens_details"]["cached_tokens"])

        def settle():
            while loops[0]._rows:  # A row outlives its response.
                time.sleep(0.01)

        # Eight agents in turn on four slots: each finds its last turn.
        agents = [f"Agent{n}" for n in range(8)]
        first = {name: ask(_talk(name, 0)) for name in agents}
        for name in agents:
            _text, _prompt, cached = ask(_talk(name, 1))
            assert cached >= first[name][1] // PAGE * PAGE - PAGE, name
        settle()
        (loop,) = loops
        _check_account(loop)

        # Three branches of one conversation start from its last turn, and then from their own.
        trunk = _talk("Trunk", 1)
        length = ask(trunk)[1]
        branches = [[*trunk, {"role": "assistant", "content": "It was moved."},
                     {"role": "user", "content": f"Branch {n}: " + f"look at dock {n} again. " * 60}]
                    for n in range(3)]
        own = [ask(branch) for branch in branches]
        assert all(cached >= length // PAGE * PAGE - PAGE for _text, _prompt, cached in own)
        for n, branch in enumerate(branches):
            again = [*branch, {"role": "assistant", "content": "Done."},
                     {"role": "user", "content": "Thanks. " * 80 + "What is next?"}]
            assert ask(again)[2] >= own[n][1] // PAGE * PAGE - PAGE, n

        # Twelve longer conversations at once do not fit. Stored prompts make room, and nothing fails.
        finished = []

        def session(n):
            found = [ask(_talk(f"Crew{n}", turn, lines=120), speculative_mtp=True)[1:] for turn in range(2)]
            finished.append(n)
            return found

        with ThreadPoolExecutor(12) as threads:
            results = list(threads.map(session, range(12)))
        evictions = loop._prefix_cache_observability()["retained_snapshot_evictions_by_reason"]
        assert sum(evictions.values()) > 0, results

        # Rest: every request is done. The account agrees with the device.
        settle()
        owned, charged = _check_account(loop)

        # A stored conversation goes on, and drafts as it does on an empty cache.
        prompt = _talk(f"Crew{finished[-1]}", 2, lines=120)
        warm = ask(prompt, tokens=48, speculative_mtp=True)
        settle()
        warm_accepted = accepted[-1]
        assert warm[2] > 0 and sum(warm_accepted) > 0
        loop._prompts.clear()
        assert not any(item.name == "stored_prompts" for item in loop._kv_pool.resident_consumers)
        cold = ask(prompt, tokens=48, speculative_mtp=True)
        settle()
        assert cold[2] == 0 and cold[0] == warm[0] and accepted[-1] == warm_accepted
        print({"evictions": evictions, "owned": sum(owned.values()), "charged": charged,
               "entries": len(loop._prompts), "results": results, "accepted": sum(warm_accepted)})
    # Closing the server frees what the store still owned.
    assert not set(owned) & set(_live())
