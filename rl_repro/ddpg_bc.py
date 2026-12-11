"""DDPG + behaviour cloning with mixed exploration (Chiu et al., ICRA 2021).

Networks: 3 hidden layers of 512 units each for both actor and critic
(Sec. IV).  The actor outputs a 6-D normalised action; the environment scales
it to (2 mm, 10 deg) per step.

The paper's action is (Delta p, Delta q) with a 4-component quaternion, and its
action-space quadratic penalty is applied to those raw quantities.  We use a
rotation-vector action and normalised actions, so the penalty is kept small
(1e-3) rather than 1; otherwise it would dominate the (O(1)) Q loss.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim: int, out_dim: int, hidden: int = 512, layers: int = 3,
         out_act=None):
    mods = []
    d = in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU(inplace=True)]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    if out_act is not None:
        mods.append(out_act)
    net = nn.Sequential(*mods)
    # DDPG-style small final-layer init
    last = [m for m in net if isinstance(m, nn.Linear)][-1]
    nn.init.uniform_(last.weight, -3e-3, 3e-3)
    nn.init.uniform_(last.bias, -3e-3, 3e-3)
    return net


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 512):
        super().__init__()
        self.net = _mlp(state_dim, action_dim, hidden, out_act=nn.Tanh())

    def forward(self, s):
        return self.net(s)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 512):
        super().__init__()
        self.net = _mlp(state_dim + action_dim, 1, hidden)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        self.cap = capacity
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros((capacity, action_dim), dtype=np.float32)
        self.r = np.zeros((capacity, 1), dtype=np.float32)
        self.s2 = np.zeros((capacity, state_dim), dtype=np.float32)
        self.d = np.zeros((capacity, 1), dtype=np.float32)
        self.n = 0
        self.ptr = 0

    def __len__(self):
        return self.n

    def add(self, s, a, r, s2, d):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        self.d[i] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.n, size=batch)
        return (self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx])


class DDPGBC:
    def __init__(self, state_dim: int, action_dim: int, device="cpu",
                 actor_lr=1e-4, critic_lr=1e-4, gamma=0.99,
                 tau=0.95, action_penalty=1e-3, bc_coef=1e-3, q_coef=1.0,
                 hidden=512, seed=0, capturable=False, q_clip=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.action_penalty = action_penalty
        self.bc_coef = bc_coef
        self.q_coef = q_coef
        self.q_clip = None if q_clip is None else float(q_clip)
        self._graph = None

        self.actor = Actor(state_dim, action_dim, hidden).to(self.device)
        self.actor_t = copy.deepcopy(self.actor)
        self.critic = Critic(state_dim, action_dim, hidden).to(self.device)
        self.critic_t = copy.deepcopy(self.critic)
        for p in self.actor_t.parameters():
            p.requires_grad_(False)
        for p in self.critic_t.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr,
                                          capturable=capturable)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr,
                                           capturable=capturable)

    def act(self, s: np.ndarray, noise: float = 0.0,
            rng: np.random.Generator | None = None) -> np.ndarray:
        with torch.no_grad():
            st = torch.as_tensor(s, dtype=torch.float32, device=self.device)
            a = self.actor(st).cpu().numpy()
        if noise > 0.0:
            rng = rng or np.random
            a = a + rng.normal(0.0, noise, size=a.shape)
        return np.clip(a, -1.0, 1.0)

    def update(self, buf: ReplayBuffer, demo_buf: ReplayBuffer | None,
               batch: int, demo_batch: int, rng: np.random.Generator):
        s, a, r, s2, d = buf.sample(batch, rng)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device)

        with torch.no_grad():
            a2 = self.actor_t(s2)
            q_t = self.critic_t(s2, a2)
            y = r + self.gamma * (1.0 - d) * q_t
            if self.q_clip is not None:
                y = torch.clamp(y, -self.q_clip, self.q_clip)

        q = self.critic(s, a)
        critic_loss = F.mse_loss(q, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        pi = self.actor(s)
        q_pi = self.critic(s, pi)
        actor_loss = -self.q_coef * q_pi.mean() + self.action_penalty * (pi ** 2).mean()

        bc_loss = torch.zeros((), device=self.device)
        if demo_buf is not None and len(demo_buf) >= demo_batch:
            ds, da, _, _, _ = demo_buf.sample(demo_batch, rng)
            ds = torch.as_tensor(ds, device=self.device)
            da = torch.as_tensor(da, device=self.device)
            bc_loss = F.mse_loss(self.actor(ds), da)
            actor_loss = actor_loss + self.bc_coef * bc_loss

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        return critic_loss.detach(), actor_loss.detach(), bc_loss.detach()

    @staticmethod
    def _unwrap(module):
        """Return the original module if ``torch.compile`` wrapped it."""
        return getattr(module, "_orig_mod", module)

    def enable_compile(self):
        """Compile the four MLPs; the optimizer still owns their original params."""
        for name in ("actor", "critic", "actor_t", "critic_t"):
            module = getattr(self, name)
            if not hasattr(module, "_orig_mod"):
                setattr(self, name, torch.compile(module))

    @torch.no_grad()
    def soft_update(self):
        for m, mt in ((self.actor, self.actor_t),
                      (self.critic, self.critic_t)):
            ps = list(self._unwrap(m).parameters())
            pts = list(self._unwrap(mt).parameters())
            torch._foreach_mul_(pts, self.tau)
            torch._foreach_add_(pts, ps, alpha=1.0 - self.tau)

    def setup_cuda_graph(self, buf, demo_buf, batch: int, demo_batch: int, rng):
        """Capture the whole DDPG+BC update in a CUDA graph.

        The paper-scale run is 5M updates; eager/compiled updates cost 3-7 ms
        each on this machine (4-7 h). With static input buffers and a captured
        graph the measured cost is ~0.8 ms/update (~1.1 h). The optimizers must
        be created with ``capturable=True``. The target-network soft update is
        deliberately left outside the graph.
        """
        if self.device.type != "cuda":
            raise RuntimeError("setup_cuda_graph requires a CUDA device")
        if demo_buf is None or len(demo_buf) < demo_batch:
            raise RuntimeError("CUDA graph needs a demo buffer for the BC term")
        dev = self.device
        self._g_buf, self._g_demo_buf = buf, demo_buf
        self._g_rng, self._g_batch, self._g_demo_batch = rng, batch, demo_batch
        self._gs = torch.zeros(batch, self.state_dim, device=dev)
        self._ga = torch.zeros(batch, self.action_dim, device=dev)
        self._gr = torch.zeros(batch, 1, device=dev)
        self._gs2 = torch.zeros(batch, self.state_dim, device=dev)
        self._gd = torch.zeros(batch, 1, device=dev)
        self._gds = torch.zeros(demo_batch, self.state_dim, device=dev)
        self._gda = torch.zeros(demo_batch, self.action_dim, device=dev)

        def fill():
            s, a, r, s2, d = buf.sample(batch, rng)
            ds, da, _, _, _ = demo_buf.sample(demo_batch, rng)
            self._gs.copy_(torch.as_tensor(s, device=dev))
            self._ga.copy_(torch.as_tensor(a, device=dev))
            self._gr.copy_(torch.as_tensor(r, device=dev))
            self._gs2.copy_(torch.as_tensor(s2, device=dev))
            self._gd.copy_(torch.as_tensor(d, device=dev))
            self._gds.copy_(torch.as_tensor(ds, device=dev))
            self._gda.copy_(torch.as_tensor(da, device=dev))

        def step():
            with torch.no_grad():
                a2 = self.actor_t(self._gs2)
                q_t = self.critic_t(self._gs2, a2)
                y = self._gr + self.gamma * (1.0 - self._gd) * q_t
                if self.q_clip is not None:
                    y = torch.clamp(y, -self.q_clip, self.q_clip)
            q = self.critic(self._gs, self._ga)
            cl = F.mse_loss(q, y)
            self.critic_opt.zero_grad(set_to_none=False)
            cl.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.critic_opt.step()

            pi = self.actor(self._gs)
            q_pi = self.critic(self._gs, pi)
            al = (-self.q_coef * q_pi.mean()
                  + self.action_penalty * (pi ** 2).mean())
            bl = F.mse_loss(self.actor(self._gds), self._gda)
            al = al + self.bc_coef * bl
            self.actor_opt.zero_grad(set_to_none=False)
            al.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_opt.step()
            return cl.detach(), al.detach(), bl.detach()

        fill()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        fill()
        with torch.cuda.graph(self._graph):
            self._g_out = step()
        torch.cuda.synchronize()
        self._g_fill = fill

    def update_graph(self):
        """One captured update; returns the static loss tensors."""
        self._g_fill()
        self._graph.replay()
        return self._g_out

    @torch.no_grad()
    def sync_targets(self):
        for p, pt in zip(self.actor.parameters(), self.actor_t.parameters()):
            pt.copy_(p)
        for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
            pt.copy_(p)

    def bc_pretrain(self, demo_buf: ReplayBuffer, steps: int, batch: int,
                    rng: np.random.Generator, lr: float = 1e-3):
        """Warm-start the actor on the expert buffer (compute-limited aid).

        The paper relies on 1e-3 BC inside a 1M-update DDPG run.  At a few
        thousand updates that weight is far too small, so the reduced-scale
        recipe first fits the actor to demonstrations, then keeps a stronger BC
        term during DDPG.
        """
        opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        last = 0.0
        for i in range(steps):
            ds, da, _, _, _ = demo_buf.sample(batch, rng)
            ds = torch.as_tensor(ds, device=self.device)
            da = torch.as_tensor(da, device=self.device)
            loss = F.mse_loss(self.actor(ds), da)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            opt.step()
            last = float(loss.item())
        self.sync_targets()
        return last

    def save(self, path: str):
        torch.save({
            "actor": self._unwrap(self.actor).state_dict(),
            "critic": self._unwrap(self.critic).state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self._unwrap(self.actor).load_state_dict(ckpt["actor"])
        self._unwrap(self.critic).load_state_dict(ckpt["critic"])
        self.actor_t = copy.deepcopy(self._unwrap(self.actor))
        self.critic_t = copy.deepcopy(self._unwrap(self.critic))
