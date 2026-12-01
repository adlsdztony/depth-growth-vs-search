"""Opt-in grouped transport for synchronous flat-Box MT50 environments.

Reuse Tianshou's public vector semantics, but batch logical slot commands by
process. Observation slots retain the pinned ShmemVectorEnv float cast.
"""
from collections import defaultdict
import multiprocessing as mp
import traceback

import cloudpickle
import gymnasium as gym
import numpy as np
from tianshou.env.venvs import BaseVectorEnv
from tianshou.env.worker import EnvWorker
from tianshou.env.worker.subproc import _setup_buf


def _serve(parent, pipe, factories, buffers):
    parent.close()
    envs = []
    try:
        envs = [cloudpickle.loads(fn)() for fn in factories]
        pipe.send((True, [e.action_space for e in envs]))
        while True:
            batch = pipe.recv()
            if batch is None:
                pipe.send((True, None))
                return
            out = {}
            for slot, op, arg in batch:
                env = envs[slot]
                if op in ('step', 'reset'):
                    r = env.step(arg) if op == 'step' else env.reset(**arg)
                    b = buffers[slot]
                    b.save(np.asarray(r[0], dtype=b.dtype))
                    out[slot] = (None, *r[1:])
                elif op == 'get':
                    out[slot] = getattr(env, arg, None)
                elif op == 'set':
                    setattr(env.unwrapped, *arg)
                    out[slot] = None
                elif op == 'seed':
                    if hasattr(env, 'seed'):
                        out[slot] = env.seed(arg)
                    else:
                        env.action_space.seed(seed=arg)
                        env.reset(seed=arg)
                        out[slot] = None
                elif op == 'render':
                    out[slot] = env.render(**arg)
                else:
                    raise ValueError(op)
            pipe.send((True, out))
    except EOFError:
        return
    except Exception:
        try:
            pipe.send((False, traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        for env in envs:
            env.close()
        pipe.close()


class _Group:
    def __init__(self, ctx, fns, buffers):
        self.buffers = buffers
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(
            self.pipe, child, [cloudpickle.dumps(f) for f in fns], buffers), daemon=True)
        self.closed = False
        try:
            self.process.start()
            child.close()
            self.spaces = self.read()
        except BaseException:
            child.close()
            self.close(abort=True)
            raise
        self.refs = len(fns)

    def read(self):
        ok, output = self.pipe.recv()
        if not ok:
            raise RuntimeError(output)
        return output

    def close(self, abort=False):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.is_alive() and not abort:
                self.pipe.send(None)
                if self.pipe.poll(2):
                    self.read()
        except (EOFError, BrokenPipeError, OSError):
            pass
        finally:
            self.pipe.close()
            if self.process.pid is not None:
                self.process.join(2)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(2)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join()


class _Broker:
    def __init__(self):
        self.groups = []
        self.pending = defaultdict(list)
        self.inflight = set()
        self.finished = {}
        self.failed = False
        self.batch_messages = 0

    def queue(self, group, slot, op, arg):
        key = group, slot
        if self.failed or group in self.inflight or key in self.finished or any(x[0]==slot for x in self.pending[group]):
            raise RuntimeError('invalid or repeated grouped slot request')
        self.pending[group].append((slot, op, arg))

    def receive(self, group, slot):
        try:
            for g, batch in self.pending.items():
                g.pipe.send(batch)
                self.batch_messages += 1
                self.inflight.add(g)
            self.pending.clear()
            if group in self.inflight:
                for i, value in group.read().items():
                    self.finished[group, i] = value
                self.inflight.remove(group)
                self.batch_messages += 1
            return self.finished.pop((group, slot))
        except BaseException:
            self.failed = True
            raise


class _Slot(EnvWorker):
    def __init__(self, fn, broker, group, slot):
        self.broker, self.group, self.slot = broker, group, slot
        super().__init__(fn)

    def _rpc(self, op, arg):
        self.broker.queue(self.group, self.slot, op, arg)
        return self.broker.receive(self.group, self.slot)

    def get_env_attr(self, key):
        if key == 'action_space' and not hasattr(self, 'action_space'):
            return self.group.spaces[self.slot]
        return self._rpc('get', key)

    def set_env_attr(self, key, value):
        self._rpc('set', (key, value))

    def send(self, action, **kwargs):
        if action is None:
            if 'seed' in kwargs:
                super().seed(kwargs['seed'])
            self.broker.queue(self.group, self.slot, 'reset', kwargs)
        else:
            self.broker.queue(self.group, self.slot, 'step', action)

    def recv(self):
        result = self.broker.receive(self.group, self.slot)
        return (self.group.buffers[self.slot].get(), *result[1:])

    def reset(self, **kwargs):
        self.send(None, **kwargs)
        return self.recv()

    def seed(self, seed=None):
        super().seed(seed)
        return self._rpc('seed', seed)

    def render(self, **kwargs):
        return self._rpc('render', kwargs)

    def close_env(self):
        self.group.refs -= 1
        if not self.group.refs:
            b = self.broker
            self.group.close(abort=b.failed or bool(b.inflight or b.pending))


class GroupedShmemVectorEnv(BaseVectorEnv):
    """Synchronous flat Box only; each logical slot still owns its own env."""
    def __init__(self, env_fns, *, group_size=5):
        if not env_fns or not isinstance(group_size, int) or group_size < 1:
            raise ValueError('invalid grouped vector configuration')
        ctx = mp.get_context()
        broker = self._group_broker = _Broker()
        slots = []
        try:
            for start in range(0, len(env_fns), group_size):
                fns = env_fns[start:start + group_size]
                buffers = []
                for fn in fns:
                    dummy = fn()
                    try:
                        space = dummy.observation_space
                        if not isinstance(space, gym.spaces.Box):
                            raise TypeError('grouped transport expects Box observations')
                        buffers.append(_setup_buf(space, ctx))
                    finally:
                        dummy.close()
                g = _Group(ctx, fns, buffers)
                broker.groups.append(g)
                slots.extend((g, j) for j in range(len(fns)))
            pending = iter(slots)
            super().__init__(env_fns, lambda fn: _Slot(fn, broker, *next(pending)))
        except BaseException:
            for g in broker.groups:
                g.close(abort=True)
            raise

    @property
    def grouped_messages(self):
        return self._group_broker.batch_messages
