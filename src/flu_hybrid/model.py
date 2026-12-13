"""The hybrid neural-renewal forecaster, its training loop and saved ensembles."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .calendar import N_CALENDAR_FEATURES, N_HARMONICS, N_HOLIDAY_FLAGS
from .data import LOCATIONS, N_HORIZONS, N_SEQ_FEATURES, N_STATIC_FEATURES

GI_DAYS = 14
GI_MEAN, GI_SD = 3.0, 1.5
N_CAL_INPUTS = N_CALENDAR_FEATURES + len(LOCATIONS)

# Calendar inputs that reach the transmission network ("none" removes it).
CALENDAR_MASKS = {
    "full": [1.0] * N_CALENDAR_FEATURES,
    "season": [1.0] * N_HARMONICS + [0.0] * N_HOLIDAY_FLAGS,
    "holidays": [0.0] * N_HARMONICS + [1.0] * N_HOLIDAY_FLAGS,
    "none": [0.0] * N_CALENDAR_FEATURES,
}
# Initial bias of the encoder head per number of hidden epidemics:
# (level, growth, capacity) or (level, growth 1, capacity 1, logit share of
# epidemic 2, growth 2, capacity 2).
HEAD_BIAS = {1: [0.0, 0.0, 2.0], 2: [0.0, 0.0, 2.0, -3.0, 0.0, 2.0]}


@dataclass(frozen=True)
class ModelConfig:
    decoder: str = "renewal"  # "renewal", or "direct" for the GRU-only ablation
    components: int = 1  # hidden epidemics in the renewal decoder: 1 or 2
    calendar: str = "full"
    hidden: int = 32

    def __post_init__(self):
        if self.decoder not in ("renewal", "direct"):
            raise ValueError(f"Unknown decoder {self.decoder!r}")
        if self.decoder == "renewal" and self.components not in HEAD_BIAS:
            raise ValueError(f"components must be one of {sorted(HEAD_BIAS)}")
        if self.calendar not in CALENDAR_MASKS:
            raise ValueError(f"Unknown calendar {self.calendar!r}")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 300
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 5.0
    recon_weight: float = 0.5
    seeds: int = 5
    seed_offset: int = 0


def generation_interval() -> np.ndarray:
    """Gamma generation interval discretised onto days 1..GI_DAYS."""
    shape = (GI_MEAN / GI_SD) ** 2
    scale = GI_SD ** 2 / GI_MEAN
    grid = np.linspace(1e-6, GI_DAYS + 0.5, 20000)
    pdf = grid ** (shape - 1) * np.exp(-grid / scale) / (math.gamma(shape) * scale ** shape)
    pmf = np.array([pdf[(grid > k - 0.5) & (grid <= k + 0.5)].sum() for k in range(1, GI_DAYS + 1)])
    return pmf / pmf.sum()


class HybridForecaster(nn.Module):
    """GRU encoder -> epidemic state -> renewal decoder -> weekly means."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.register_buffer(
            "cal_mask",
            torch.tensor(CALENDAR_MASKS[config.calendar] + [1.0] * len(LOCATIONS)),
            persistent=False,
        )
        self.gru = nn.GRU(N_SEQ_FEATURES, config.hidden, batch_first=True)
        if config.decoder == "renewal":
            n_out = len(HEAD_BIAS[config.components])
        else:
            n_out = N_HORIZONS
        self.head = nn.Sequential(
            nn.Linear(config.hidden + N_STATIC_FEATURES, config.hidden),
            nn.Tanh(),
            nn.Linear(config.hidden, n_out),
        )
        self.calendar = nn.Sequential(nn.Linear(N_CAL_INPUTS, 16), nn.Tanh(), nn.Linear(16, 1))
        self.log_alpha = nn.Parameter(torch.full((len(LOCATIONS),), -2.0))
        self.register_buffer("gi", torch.tensor(generation_interval(), dtype=torch.float32))
        if config.decoder == "renewal":
            with torch.no_grad():
                self.head[-1].bias.copy_(torch.tensor(HEAD_BIAS[config.components]))

    def encode(self, batch):
        _, hidden = self.gru(batch["seq"])
        return self.head(torch.cat([hidden[-1], batch["static"]], dim=-1))

    def forward(self, batch):
        """Weekly forecast means [batch, 4] and reconstructions of weeks W-1, W."""
        out = self.encode(batch)
        last = batch["last"] + 0.5
        if self.config.decoder == "direct":
            return last[:, None] * torch.exp(out), None
        return self.renewal(self.decode_state(out, last), batch["cal"])

    @staticmethod
    def decode_state(out, last):
        """Epidemic state at the origin, each tensor shaped [batch, components]."""
        if out.shape[-1] == 3:
            level, growth_raw, capacity_raw = out.unbind(-1)
            x0 = last / 7 * torch.exp(level)
            return {
                "x0": x0[:, None],
                "r": (0.3 * torch.tanh(growth_raw))[:, None],
                "capacity": (7 * x0 * torch.exp(capacity_raw))[:, None],
            }
        level, growth1, capacity1, share_raw, growth2, capacity2 = out.unbind(-1)
        total = last / 7 * torch.exp(level)
        share = torch.sigmoid(share_raw)
        return {
            "x0": torch.stack([total * (1 - share), total * share], dim=-1),
            "r": 0.3 * torch.tanh(torch.stack([growth1, growth2], dim=-1)),
            "capacity": 7 * total[:, None] * torch.exp(torch.stack([capacity1, capacity2], dim=-1)),
        }

    def calendar_effect(self, cal):
        """Change in log transmission from the origin, [batch, days 0..28]."""
        if self.config.calendar == "none":
            return torch.zeros(cal.shape[:2])
        h = torch.tanh(self.calendar(cal * self.cal_mask).squeeze(-1))
        return h - h[:, :1]

    def renewal(self, state, cal, return_daily=False):
        """One renewal equation per hidden epidemic, summed.

        Epidemics share the generation interval and the calendar effect but
        each depletes its own susceptible pool.
        """
        x0, r, capacity = state["x0"], state["r"], state["capacity"]
        lags = torch.arange(1, GI_DAYS + 1, dtype=torch.float32)
        # Euler-Lotka: the R that makes the current growth rate a steady state.
        r_now = 1 / (self.gi * torch.exp(-r[..., None] * lags)).sum(-1)
        dh = self.calendar_effect(cal)
        buffer = x0[..., None] * torch.exp(-r[..., None] * (lags - 1))
        cumulative = torch.zeros_like(x0)
        daily = []
        for d in range(1, N_HORIZONS * 7 + 1):
            pressure = (self.gi * buffer).sum(-1)
            susceptible = torch.clamp(1 - cumulative / capacity, min=1e-3)
            x = r_now * torch.exp(dh[:, d])[:, None] * susceptible * pressure
            daily.append(x)
            cumulative = cumulative + x
            buffer = torch.cat([x[..., None], buffer[..., :-1]], dim=-1)
        by_component = torch.stack(daily, dim=1)
        weekly = by_component.sum(-1).view(-1, N_HORIZONS, 7).sum(-1)
        history = (x0[..., None] * torch.exp(-r[..., None] * torch.arange(0, 14.0))).sum(1)
        recon = torch.stack([history[:, 7:].sum(-1), history[:, :7].sum(-1)], dim=1)
        if return_daily:
            return weekly, recon, by_component
        return weekly, recon


def nb_nll(y, mu, alpha):
    """Mean negative-binomial negative log-likelihood over observed entries."""
    mask = ~torch.isnan(y)
    y = torch.where(mask, y, torch.zeros_like(y))
    size = 1 / alpha
    ll = (
        torch.lgamma(y + size) - torch.lgamma(size) - torch.lgamma(y + 1)
        + size * torch.log(size / (size + mu)) + y * torch.log(mu / (size + mu) + 1e-12)
    )
    return -(ll * mask).sum() / mask.sum().clamp(min=1)


def train_one(batch, model_config: ModelConfig, training: TrainingConfig, seed: int):
    torch.manual_seed(seed)
    model = HybridForecaster(model_config)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    for _ in range(training.epochs):
        optimizer.zero_grad()
        mu, recon = model(batch)
        alpha = torch.exp(model.log_alpha)[batch["loc"]][:, None]
        loss = nb_nll(batch["target"], mu, alpha)
        if recon is not None:
            loss = loss + training.recon_weight * nb_nll(batch["recon"], recon, alpha)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), training.gradient_clip)
        optimizer.step()
    model.eval()
    return model


def _train_worker(args):
    torch.set_num_threads(1)
    batch, model_config, training, seed = args
    return train_one(batch, model_config, training, seed).state_dict()


@dataclass
class Ensemble:
    """Equally weighted networks; the forecast is the mean of their means."""

    model_config: ModelConfig
    models: list = field(default_factory=list)
    training: TrainingConfig = TrainingConfig()
    info: dict = field(default_factory=dict)

    @classmethod
    def train(cls, batch, model_config: ModelConfig, training: TrainingConfig, info=None):
        seeds = [training.seed_offset + s for s in range(training.seeds)]
        jobs = [(batch, model_config, training, seed) for seed in seeds]
        with ProcessPoolExecutor(max_workers=min(len(jobs), 6)) as pool:
            states = list(pool.map(_train_worker, jobs))
        ensemble = cls(model_config, training=training, info=dict(info or {}))
        for state in states:
            ensemble.models.append(_load_state(model_config, state))
        return ensemble

    def predict(self, batch) -> np.ndarray:
        with torch.no_grad():
            return torch.stack([m(batch)[0] for m in self.models]).mean(0).numpy()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save([m.state_dict() for m in self.models], folder / "models.pt")
        description = {
            "model": asdict(self.model_config),
            "training": asdict(self.training),
            "info": self.info,
            "torch_version": torch.__version__,
        }
        (folder / "config.json").write_text(json.dumps(description, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> "Ensemble":
        description = json.loads((folder / "config.json").read_text())
        model_config = ModelConfig(**description["model"])
        states = torch.load(folder / "models.pt", weights_only=True)
        return cls(
            model_config,
            models=[_load_state(model_config, state) for state in states],
            training=TrainingConfig(**description["training"]),
            info=description.get("info", {}),
        )


def _load_state(model_config: ModelConfig, state) -> HybridForecaster:
    model = HybridForecaster(model_config)
    model.load_state_dict(state)
    model.eval()
    return model
