"""Hex profiling for Python and C++ search backends."""

PROFILER_VERSION = "cpp-boundaries-2"
import csv
import functools
import os
import threading
import uuid
import pstats
import sys
import traceback
from pathlib import Path

if sys.version_info >= (3, 15):
    from profiling.tracing import Profile
else:
    from cProfile import Profile


def summarize(stats, agent_dir):
    data = stats.stats
    agent_dir = Path(agent_dir).resolve()

    def keys(file, name):
        return [k for k in data if k[2] == name and
                Path(k[0]).resolve() == agent_dir / file]

    def entries(file, name):
        return set(keys(file, name))

    def edge_total(targets, callers):
        count, duration = 0, 0.0
        for target in targets:
            for caller, edge in data[target][4].items():
                if caller in callers:
                    # cProfile caller tuple: total calls, primitive calls,
                    # exclusive time, cumulative time.
                    count += edge[0]
                    duration += edge[3]
        return count, duration

    move = entries('agent.py', 'make_move')
    python_search = entries('mcts_new.py', 'run_mcts_batched') | entries('mcts_new.py', 'run_mcts')
    fast_search = entries('mcts_fast.py', 'run_mcts_batched')
    search = python_search | fast_search
    evaluate = entries('mcts_new.py', 'evaluate')
    batch = entries('inference.py', 'predict_batch')
    tactics = entries('tactics.py', 'tactical_move')
    opening = entries('inference.py', 'get_opening_move') | entries('inference.py', 'should_swap_opening')
    convert = entries('agent.py', 'convert_board')
    if not move:
        raise RuntimeError('No Group004 make_move calls captured; check agent directory and process/thread.')

    # These boundaries follow the current uploaded call graph. Fail rather
    # than silently misattribute time if a future implementation changes it.
    def require_callers(targets, allowed, label):
        unexpected = [(target, caller) for target in targets
                      for caller in data[target][4] if caller not in allowed]
        if unexpected:
            raise RuntimeError(f'Unexpected callers for {label}: {unexpected!r}')

    require_callers(fast_search, move, 'C++ search')
    require_callers(python_search, move | fast_search, 'Python search')
    for targets, label in [(tactics, 'tactics'),
                           (opening, 'opening'), (convert, 'conversion')]:
        require_callers(targets, move, label)
    require_callers(evaluate, python_search, 'root/sequential evaluation')
    require_callers(batch, python_search | evaluate, 'batch inference')
    arrays = entries('inference.py', 'predict_arrays')
    require_callers(arrays, batch | fast_search, 'array inference')

    moves = sum(data[k][1] for k in move)
    total = sum(data[k][3] for k in move)
    sc, st = edge_total(search, move)
    bc, bt = edge_total(batch, python_search | evaluate)
    ac, at = edge_total(arrays, fast_search)
    bc += ac
    bt += at
    tc, tt = edge_total(tactics, move)
    oc, ot = edge_total(opening, move)
    cc, ct = edge_total(convert, move)
    rows = [('MCTS excluding inference', sc, st - bt),
            ('NN inference (end to end)', bc, bt),
            ('Tactics', tc, tt), ('Opening and swap', oc, ot),
            ('Board conversion', cc, ct),
            ('Other agent work', None, total - st - tt - ot - ct)]
    tolerance = max(1e-9, total * 1e-8)
    if any(t < -tolerance for _, _, t in rows):
        raise RuntimeError(f'Invalid timing partition: {rows!r}')
    if abs(sum(t for _, _, t in rows) - total) > tolerance:
        raise RuntimeError('Category totals do not reconcile')
    return moves, total, rows


def _profile_backend(stats, agent_dir):
    directory = Path(agent_dir).resolve()
    def has(name):
        return any(k[2] in ('run_mcts', 'run_mcts_batched') and
                   Path(k[0]).resolve() == directory / name
                   for k in stats.stats)
    fast, python = has('mcts_fast.py'), has('mcts_new.py')
    return ('python_fallback' if fast and python else
            'cpp' if fast else 'python' if python else 'none')


def save(profile, output_dir, agent_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profile.dump_stats(str(output_dir / 'full_profile.prof'))
    stats = profile if isinstance(profile, pstats.Stats) else pstats.Stats(profile)
    for filename, sort in [('cumulative_times.txt', 'cumulative'),
                           ('exclusive_times.txt', 'tottime')]:
        with (output_dir / filename).open('w') as stream:
            stats.stream = stream
            stats.sort_stats(sort).print_stats()
    with (output_dir / 'function_timings.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file', 'line', 'function', 'primitive_calls', 'total_calls', 'exclusive_s', 'inclusive_s'])
        for (file, line, name), (cc, nc, tt, ct, _) in stats.stats.items():
            w.writerow([file, line, name, cc, nc, tt, ct])
    moves, total, rows = summarize(stats, agent_dir)
    with (output_dir / 'category_timings.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['category', 'calls', 'seconds', 'seconds_per_agent_move', 'percent_agent_time'])
        for name, count, duration in rows:
            w.writerow([name, count, duration, duration / moves, 100 * duration / total if total else 0])
        w.writerow(['Total agent move time', moves, total, total / moves, 100 if total else 0])
    print(f'\nGroup004: {moves} moves, {total:.6f}s total')
    for name, count, duration in rows:
        print(f'{name:28} {duration:12.6f}s  {100 * duration / total if total else 0:6.2f}%  calls={count}')
    print(f'Results: {output_dir.resolve()}')


def run_profiled(main, *, enabled=False, agent_dir, output_dir='profiling_results'):
    if not enabled:
        return main()
    profile = Profile()
    original_error = None
    try:
        return profile.runcall(main)
    except BaseException as exc:
        original_error = exc
        raise
    finally:
        try:
            save(profile, output_dir, agent_dir)
        except BaseException:
            if original_error is None:
                raise
            # Preserve original exception and display reporting failure too.
            traceback.print_exc(file=sys.stderr)


# A separate output directory per process/run prevents competing agents
# or later runs from overwriting previous results.
_RUN_ID = f"{os.getpid()}-{uuid.uuid4().hex[:10]}"
_LOCK = threading.RLock()


def profile_move(*, enabled=False, output_dir="profiling_results"):
    """Profile each synchronous agent move, preserving its return/exception."""
    def decorate(function):
        if not enabled:
            return function
        agent_dir = Path(function.__code__.co_filename).resolve().parent
        root = Path(output_dir).resolve() / _RUN_ID
        aggregate = None
        sequence = 0

        @functools.wraps(function)
        def wrapped(self, turn, *args, **kwargs):
            nonlocal aggregate, sequence
            profile = Profile()
            original_error = None
            try:
                return profile.runcall(function, self, turn, *args, **kwargs)
            except BaseException as exc:
                original_error = exc
                raise
            finally:
                try:
                    with _LOCK:
                        sequence += 1
                        index = sequence
                        move_dir = root / "moves" / f"{index:06d}"
                        # Keep the raw profile even if category analysis fails.
                        move_dir.mkdir(parents=True, exist_ok=True)
                        profile.dump_stats(str(move_dir / "full_profile.prof"))
                        stats = pstats.Stats(profile)
                        if aggregate is None:
                            aggregate = pstats.Stats(profile)
                        else:
                            aggregate.add(stats)
                        aggregate.dump_stats(str(root / "full_profile.prof"))
                        moves, total, rows = summarize(stats, agent_dir)
                        if moves != 1:
                            raise RuntimeError(f"Expected one move, captured {moves}")
                        colour = str(getattr(self, "colour", "unknown"))
                        path = root / "move_timings.csv"
                        new = not path.exists()
                        with path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            if new:
                                writer.writerow(["move_id", "turn", "agent_id", "colour", "status", "total_seconds", *[name for name, _, _ in rows], "inference_calls", "mcts_backend"])
                            writer.writerow([index, turn, id(self), colour,
                                             "raised" if original_error is not None else "returned",
                                             total, *[duration for _, _, duration in rows], rows[1][1],
                                             _profile_backend(stats, agent_dir)])
                        # Reports use aggregated raw statistics, not sums of
                        # inclusive function times. Reporting is outside timing.
                        save(aggregate, root, agent_dir)
                except Exception:
                    print('[timing_profiler] Reporting failed; results may be incomplete.', file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
        return wrapped
    return decorate


# Lightweight instrumentation: only component boundaries are timed.
# Patches are temporary and the active move is isolated to its own thread.
import time
from contextlib import ExitStack

_CATEGORIES = (
    'MCTS excluding inference', 'NN inference (end to end)',
    'Tactics', 'Opening and swap', 'Board conversion', 'Other agent work',
)
_LIGHT_LOCK = threading.RLock()
_ACTIVE = threading.local()
_full_profile_move = profile_move


class _MoveTimer:
    def __init__(self):
        self.times = dict.fromkeys(_CATEGORIES, 0.0)
        self.calls = dict.fromkeys(_CATEGORIES, 0)
        self.boards = 0
        self.backends = set()
        self.stack = ['Other agent work']
        self.start = self.last = 0.0

    def switch(self, now):
        self.times[self.stack[-1]] += now - self.last
        self.last = now

    def invoke(self, category, fn, args, kwargs):
        if category == _CATEGORIES[0]:
            self.backends.add(Path(fn.__code__.co_filename).name)
        # Nested fallback searches or nested inference boundaries are
        # already attributed to the outer call; do not count them again.
        if self.stack[-1] == category:
            return fn(*args, **kwargs)
        self.switch(time.perf_counter())
        self.stack.append(category)
        self.calls[category] += 1
        try:
            if category == _CATEGORIES[1]:
                batch = args[0] if args else kwargs['boards' if fn.__name__ == 'predict_arrays' else 'games']
                self.boards += len(batch)
            return fn(*args, **kwargs)
        finally:
            self.switch(time.perf_counter())
            self.stack.pop()


def _timed(fn, category):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        timer = getattr(_ACTIVE, 'timer', None)
        if timer is None:
            return fn(*args, **kwargs)
        return timer.invoke(category, fn, args, kwargs)
    return wrapper


def _patch_boundaries(function, self, cleanup):
    """Patch the actual imported aliases used by the uploaded agent/MCTS."""
    namespace = function.__globals__
    seen = set()

    def patch(mapping, name, category):
        key = (id(mapping), name)
        if key in seen:
            return
        original = mapping[name]  # fail explicitly if interface changes
        if not callable(original):
            raise TypeError(f'{name} is not callable')
        cleanup.callback(mapping.__setitem__, name, original)
        mapping[name] = _timed(original, category)
        seen.add(key)

    # Instrument actual aliases, not just their original definitions.
    # The fast wrapper imports the Python fallback inside the function.
    from importlib import import_module
    for name in ('run_mcts_batched', 'run_mcts'):
        if name not in namespace:
            continue
        original = namespace[name]
        search_globals = original.__globals__
        filename = Path(original.__code__.co_filename).name
        if filename == 'mcts_fast.py':
            patch(search_globals, 'predict_arrays', _CATEGORIES[1])
            if search_globals['hexmcts'] is None:
                fallback = import_module(search_globals['__package__'] + '.mcts_new')
                patch(vars(fallback), 'predict_batch', _CATEGORIES[1])
                patch(vars(fallback), 'run_mcts_batched', _CATEGORIES[0])
        elif filename == 'mcts_new.py':
            patch(search_globals, 'predict_batch', _CATEGORIES[1])
        else:
            raise RuntimeError(f'Unrecognised MCTS implementation: {filename}')
        patch(namespace, name, _CATEGORIES[0])
    if not any(name in namespace for name in ('run_mcts_batched', 'run_mcts')):
        raise RuntimeError('No supported MCTS alias found in agent')
    for name, category in [('tactical_move', _CATEGORIES[2]),
                           ('get_opening_move', _CATEGORIES[3]),
                           ('should_swap_opening', _CATEGORIES[3])]:
        patch(namespace, name, category)
    owner = next(cls for cls in type(self).__mro__ if 'convert_board' in vars(cls))
    original = vars(owner)['convert_board']
    cleanup.callback(setattr, owner, 'convert_board', original)
    setattr(owner, 'convert_board', _timed(original, _CATEGORIES[4]))


def _lightweight_move(function, output_dir):
    root = Path(output_dir).resolve() / (_RUN_ID + '-timing')
    sequence = 0
    totals = dict.fromkeys(_CATEGORIES, 0.0)
    calls = dict.fromkeys(_CATEGORIES, 0)
    total_time = 0.0
    total_boards = 0

    @functools.wraps(function)
    def wrapped(self, turn, *args, **kwargs):
        nonlocal sequence, total_time, total_boards
        # Serialize temporary patch lifetimes, not native PyTorch workers.
        with _LIGHT_LOCK, ExitStack() as cleanup:
            if getattr(_ACTIVE, 'timer', None) is not None:
                raise RuntimeError('Nested profiled make_move calls are unsupported')
            try:
                _patch_boundaries(function, self, cleanup)
            except Exception:
                # Instrumentation failure is not a gameplay failure. Restore
                # partially installed patches and omit this move from timings.
                cleanup.close()
                print('[timing_profiler] Setup failed; move will run unprofiled.', file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                return function(self, turn, *args, **kwargs)
            timer = _MoveTimer()
            _ACTIVE.timer = timer
            error = None
            timer.start = timer.last = time.perf_counter()
            try:
                return function(self, turn, *args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                end = time.perf_counter()
                timer.switch(end)
                del _ACTIVE.timer
                try:
                    # Restore aliases before doing any report I/O.
                    cleanup.close()
                    elapsed = end - timer.start
                    if abs(sum(timer.times.values()) - elapsed) > max(1e-9, elapsed * 1e-8):
                        raise RuntimeError('Lightweight category timings do not reconcile')
                    if len(timer.stack) != 1:
                        raise RuntimeError('Unbalanced timing stack')
                    root.mkdir(parents=True, exist_ok=True)
                    sequence += 1
                    total_time += elapsed
                    total_boards += timer.boards
                    for name in _CATEGORIES:
                        totals[name] += timer.times[name]
                        calls[name] += timer.calls[name]
                    path = root / 'move_timings.csv'
                    new = not path.exists()
                    with path.open('a', newline='') as f:
                        writer = csv.writer(f)
                        if new:
                            writer.writerow(['move_id', 'turn', 'agent_id', 'colour', 'status',
                                             'total_seconds', *_CATEGORIES, 'inference_calls', 'boards_submitted', 'mcts_backend'])
                        writer.writerow([sequence, turn, id(self), str(getattr(self, 'colour', 'unknown')),
                                         'raised' if error is not None else 'returned', elapsed,
                                         *timer.times.values(), timer.calls[_CATEGORIES[1]], timer.boards,
                                         ('python_fallback' if len(timer.backends) == 2 else
                                          'cpp' if 'mcts_fast.py' in timer.backends else
                                          'python' if 'mcts_new.py' in timer.backends else 'none')])
                    with (root / 'category_timings.csv').open('w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(['category', 'calls', 'seconds', 'seconds_per_agent_move', 'percent_agent_time'])
                        for name in _CATEGORIES:
                            duration = totals[name]
                            writer.writerow([name, calls[name] if name != _CATEGORIES[-1] else '', duration,
                                             duration / sequence, 100 * duration / total_time if total_time else 0])
                        writer.writerow(['Total agent move time', sequence, total_time, total_time / sequence, 100 if total_time else 0])
                    with (root / 'inference_summary.csv').open('w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(['inference_calls', 'boards_submitted', 'mean_batch_size'])
                        n = calls[_CATEGORIES[1]]
                        writer.writerow([n, total_boards, total_boards / n if n else 0])
                except Exception:
                    print('[timing_profiler] Reporting failed; results may be incomplete.', file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
    return wrapped


def profile_move(*, mode=None, enabled=None, output_dir='profiling_results'):
    """OFF: original function; TIMING: selective timers; FULL: deterministic.

    The old enabled=True/False interface remains supported (FULL/OFF).
    Configuration is evaluated when the agent class is defined.
    """
    if mode is not None and enabled is not None:
        raise ValueError('Specify mode or enabled, not both')
    mode = ('FULL' if enabled else 'OFF') if mode is None else mode.upper()
    if mode == 'OFF':
        return lambda function: function
    if mode == 'FULL':
        return _full_profile_move(enabled=True, output_dir=output_dir)
    if mode == 'TIMING':
        return lambda function: _lightweight_move(function, output_dir)
    raise ValueError(f'Unknown profiling mode: {mode!r}')
