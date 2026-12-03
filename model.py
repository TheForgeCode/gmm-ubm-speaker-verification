"""Phase features and the original custom PyTorch mixture model."""

import math
from pathlib import Path

import torch
import torchaudio

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PhaseFeatureExtractor:
    def __init__(
        self,
        sr: int = 16000,
        win_ms: float = 25.0,
        hop_ms: float = 10.0,
        n_fft: int = 512,
        n_mels: int = 32,
        n_ceps: int = 12,
        f_min: float = 60.0,
        f_max: float = 7600.0,
        bin_floor_db: float = 55.0,
        vad_db: float = 30.0,
        min_speech_frames: int = 15,
        use_delta: bool = True,
        use_ddelta: bool = True,
        apply_vad: bool = True,
        apply_cmvn: bool = True,
        device: torch.device = DEVICE,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.win_len = int(round(sr * win_ms / 1000.0))
        self.hop_len = int(round(sr * hop_ms / 1000.0))
        self.n_mels = n_mels
        self.n_ceps = n_ceps
        self.bin_floor_db = bin_floor_db
        self.vad_db = vad_db
        self.min_speech_frames = min_speech_frames
        self.use_delta = use_delta
        self.use_ddelta = use_ddelta
        self.apply_vad = apply_vad
        self.apply_cmvn = apply_cmvn
        self.device = device

        n_freqs = n_fft // 2 + 1
        self.window = torch.hann_window(self.win_len, device=device)

        fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_freqs, f_min=f_min, f_max=f_max, n_mels=n_mels, sample_rate=sr, norm=None, mel_scale="htk"
        )
        self.fb = (fb / fb.sum(dim=0, keepdim=True).clamp_min(1e-8)).to(device)
        self.dct = torchaudio.functional.create_dct(n_mfcc=n_ceps, n_mels=n_mels, norm="ortho").to(device)

        bins = torch.arange(n_freqs, device=device, dtype=torch.float32)
        self.expected_time_adv = (2.0 * math.pi * self.hop_len * bins) / float(n_fft)

    @property
    def feature_dim(self) -> int:
        base = 4 * self.n_ceps
        return base * (1 + int(self.use_delta) + int(self.use_ddelta))

    @staticmethod
    def wrap_phase(theta: torch.Tensor) -> torch.Tensor:
        return torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi

    @torch.no_grad()
    def extract_with_diagnostics(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        x = waveform.to(self.device, dtype=torch.float32)
        if x.ndim > 1:
            x = x.mean(dim=0)
        x = x - x.mean()
        if x.numel() < self.win_len:
            x = torch.nn.functional.pad(x, (0, self.win_len - x.numel()))

        x = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
        stft_c = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            center=True,
            return_complex=True,
        )

        phase = torch.angle(stft_c)

        if_dev = self.wrap_phase(phase[:, 1:] - phase[:, :-1] - self.expected_time_adv[:, None])

        gd_raw = torch.zeros_like(phase[:, 1:])
        gd_raw[1:, :] = self.wrap_phase(phase[1:, 1:] - phase[:-1, 1:] - math.pi)

        power = (stft_c.real ** 2 + stft_c.imag ** 2)[:, 1:]
        bin_db_rel = 10.0 * torch.log10(power + 1e-12) - 10.0 * torch.log10(power.max(dim=0, keepdim=True).values + 1e-12)
        active_bin = (bin_db_rel > -self.bin_floor_db).to(torch.float32)

        streams = [
            torch.cos(if_dev) * active_bin,
            torch.sin(if_dev) * active_bin,
            torch.cos(gd_raw) * active_bin,
            torch.sin(gd_raw) * active_bin,
        ]
        static_feats = torch.cat([(s.transpose(0, 1) @ self.fb) @ self.dct for s in streams], dim=1)

        parts = [static_feats]
        if self.use_delta:
            d1 = torchaudio.functional.compute_deltas(static_feats.transpose(0, 1), win_length=5).transpose(0, 1)
            parts.append(d1)
            if self.use_ddelta:
                d2 = torchaudio.functional.compute_deltas(d1.transpose(0, 1), win_length=5).transpose(0, 1)
                parts.append(d2)
        feats = torch.cat(parts, dim=1)

        frame_db = 10.0 * torch.log10(power.sum(dim=0) + 1e-10)
        if self.apply_vad:
            vad_mask = frame_db > (frame_db.max() - self.vad_db)
            if int(vad_mask.sum().item()) < self.min_speech_frames:
                k_keep = min(self.min_speech_frames, frame_db.numel())
                vad_mask = torch.zeros_like(frame_db, dtype=torch.bool)
                vad_mask[frame_db.topk(k_keep).indices] = True
            feats = feats[vad_mask]
        else:
            vad_mask = torch.ones_like(frame_db, dtype=torch.bool)

        if self.apply_cmvn and feats.shape[0] > 1:
            feats = (feats - feats.mean(dim=0, keepdim=True)) / (feats.std(dim=0, keepdim=True) + 1e-5)

        return {
            "features": feats,
            "if_dev": if_dev * active_bin,
            "frame_db": frame_db,
            "vad_mask": vad_mask,
        }

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.extract_with_diagnostics(waveform)["features"]

    def from_file(self, wav_path: Path) -> torch.Tensor:
        wav, sr = torchaudio.load(str(wav_path))
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        return self(wav).cpu()


LOG2PI = math.log(2.0 * math.pi)

class PyTorchGMM:
    def __init__(
        self,
        n_components: int = 64,
        cov_type: str = "diag",
        cov_floor: float = 1e-4,
        device: torch.device = DEVICE,
        dtype: torch.dtype = torch.float32,
    ):
        assert cov_type in {"spherical", "diag", "tied", "full"}, f"Unsupported cov_type: {cov_type}"
        self.K = n_components
        self.cov_type = cov_type
        self.cov_floor = cov_floor
        self.device = device
        self.dtype = dtype

        self.weights: torch.Tensor | None = None
        self.means: torch.Tensor | None = None
        self.covs: torch.Tensor | None = None
        self.history_: list[float] = []
        self.chunk_size = 2048 if cov_type in {"full", "tied"} else 16384
        self._cache: dict[str, torch.Tensor] = {}

    def _stabilise_psd(self, mat: torch.Tensor) -> torch.Tensor:
        sym = 0.5 * (mat + mat.transpose(-1, -2))
        eigvals, eigvecs = torch.linalg.eigh(sym)
        eigvals = eigvals.clamp_min(self.cov_floor)
        return (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)

    def _refresh_cache(self) -> None:
        assert self.weights is not None and self.means is not None and self.covs is not None
        log_w = torch.log(self.weights.clamp_min(1e-12))
        if self.cov_type == "full":
            L = torch.linalg.cholesky(self.covs)
            logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)
            self._cache = {"log_w": log_w, "L": L, "logdet": logdet}
        elif self.cov_type == "tied":
            L = torch.linalg.cholesky(self.covs)
            logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum()
            self._cache = {"log_w": log_w, "L": L, "logdet": logdet}
        else:
            inv_var = 1.0 / self.covs
            mu_inv = self.means * inv_var
            mu2_inv_sum = (self.means * mu_inv).sum(dim=1)
            logdet = torch.log(self.covs).sum(dim=1)
            self._cache = {
                "log_w": log_w,
                "inv_var": inv_var,
                "mu_inv": mu_inv,
                "mu2_inv_sum": mu2_inv_sum,
                "logdet": logdet,
            }

    def _log_joint(self, X: torch.Tensor) -> torch.Tensor:
        D = X.shape[1]
        c = self._cache
        if self.cov_type == "full":
            diff = (X.unsqueeze(0) - self.means.unsqueeze(1)).transpose(1, 2)
            z = torch.linalg.solve_triangular(c["L"], diff, upper=False)
            quad = (z ** 2).sum(dim=1).transpose(0, 1)
            log_prob = -0.5 * (D * LOG2PI + c["logdet"].unsqueeze(0) + quad)
        elif self.cov_type == "tied":
            wx = torch.linalg.solve_triangular(c["L"], X.transpose(0, 1), upper=False).transpose(0, 1)
            wm = torch.linalg.solve_triangular(c["L"], self.means.transpose(0, 1), upper=False).transpose(0, 1)
            quad = (wx ** 2).sum(dim=1, keepdim=True) - 2.0 * (wx @ wm.transpose(0, 1)) + (wm ** 2).sum(dim=1).unsqueeze(0)
            quad = quad.clamp_min(0.0)
            log_prob = -0.5 * (D * LOG2PI + c["logdet"] + quad)
        else:
            quad = (
                (X ** 2) @ c["inv_var"].transpose(0, 1)
                - 2.0 * (X @ c["mu_inv"].transpose(0, 1))
                + c["mu2_inv_sum"].unsqueeze(0)
            ).clamp_min(0.0)
            log_prob = -0.5 * (D * LOG2PI + c["logdet"].unsqueeze(0) + quad)
        return log_prob + c["log_w"].unsqueeze(0)

    @torch.no_grad()
    def score_samples(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device, self.dtype)
        out = []
        for start in range(0, X.shape[0], self.chunk_size):
            lj = self._log_joint(X[start : start + self.chunk_size])
            out.append(torch.logsumexp(lj, dim=1))
        return torch.cat(out, dim=0)

    @staticmethod
    def kmeans_init(
        X: torch.Tensor, K: int, gen: torch.Generator, n_iter: int = 10, plusplus: bool = True, chunk: int = 32768
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = X.shape[0]
        if plusplus:
            first_idx = int(torch.randint(0, N, (1,), generator=gen, device=X.device).item())
            centers = [X[first_idx]]
            min_d2 = ((X - centers[0]) ** 2).sum(dim=1)
            for _ in range(1, K):
                probs = min_d2.clamp_min(1e-12)
                idx = int(torch.multinomial(probs, 1, generator=gen).item())
                centers.append(X[idx])
                min_d2 = torch.minimum(min_d2, ((X - X[idx]) ** 2).sum(dim=1))
            C = torch.stack(centers, dim=0)
        else:
            perm = torch.randperm(N, generator=gen, device=X.device)
            C = X[perm[:K]].clone()

        def assign(centroids: torch.Tensor) -> torch.Tensor:
            labs = []
            for s in range(0, N, chunk):
                labs.append(torch.cdist(X[s : s + chunk], centroids).argmin(dim=1))
            return torch.cat(labs, dim=0)

        for _ in range(n_iter):
            labels = assign(C)
            counts = torch.bincount(labels, minlength=K).to(X.dtype)
            sums = torch.zeros_like(C).index_add_(0, labels, X)
            reseed = X[torch.randint(0, N, (K,), generator=gen, device=X.device)]
            C = torch.where((counts > 0).unsqueeze(1), sums / counts.clamp_min(1.0).unsqueeze(1), reseed)
        return C, assign(C)

    def _e_step(self, X: torch.Tensor, hard_labels: torch.Tensor | None = None, need_second: bool = True):
        K, D = self.K, X.shape[1]
        need_outer = self.cov_type in {"full", "tied"}
        Nk = torch.zeros(K, device=X.device, dtype=X.dtype)
        Fk = torch.zeros((K, D), device=X.device, dtype=X.dtype)
        Sk = (
            torch.zeros((K, D * D if need_outer else D), device=X.device, dtype=X.dtype)
            if need_second
            else None
        )
        total_ll = torch.zeros((), device=X.device, dtype=torch.float64)

        for s in range(0, X.shape[0], self.chunk_size):
            Xc = X[s : s + self.chunk_size]
            if hard_labels is None:
                lj = self._log_joint(Xc)
                lse = torch.logsumexp(lj, dim=1)
                gamma = torch.exp(lj - lse.unsqueeze(1))
                total_ll += lse.to(torch.float64).sum()
            else:
                gamma = torch.nn.functional.one_hot(hard_labels[s : s + self.chunk_size], num_classes=K).to(X.dtype)

            Nk += gamma.sum(dim=0)
            Fk += gamma.transpose(0, 1) @ Xc
            if need_second:
                if need_outer:
                    outer = (Xc.unsqueeze(2) * Xc.unsqueeze(1)).reshape(Xc.shape[0], D * D)
                    Sk += gamma.transpose(0, 1) @ outer
                else:
                    Sk += gamma.transpose(0, 1) @ (Xc ** 2)
        return Nk, Fk, Sk, total_ll

    def _m_step(self, Nk: torch.Tensor, Fk: torch.Tensor, Sk: torch.Tensor, N: int) -> None:
        K, D = self.K, Fk.shape[1]
        Nk_safe = Nk.clamp_min(1e-10)
        w = (Nk / float(N)).clamp_min(1e-10)
        self.weights = w / w.sum()
        self.means = Fk / Nk_safe.unsqueeze(1)

        if self.cov_type == "full":
            covs = Sk.view(K, D, D) / Nk_safe.view(K, 1, 1) - self.means.unsqueeze(2) * self.means.unsqueeze(1)
            self.covs = self._stabilise_psd(covs)
        elif self.cov_type == "tied":
            cov_k = Sk.view(K, D, D) / Nk_safe.view(K, 1, 1) - self.means.unsqueeze(2) * self.means.unsqueeze(1)
            tied_cov = (self.weights.view(K, 1, 1) * cov_k).sum(dim=0)
            self.covs = self._stabilise_psd(tied_cov)
        elif self.cov_type == "diag":
            var = Sk / Nk_safe.unsqueeze(1) - self.means ** 2
            self.covs = var.clamp_min(self.cov_floor).contiguous()
        elif self.cov_type == "spherical":
            var = (Sk / Nk_safe.unsqueeze(1) - self.means ** 2).mean(dim=1, keepdim=True).expand(K, D)
            self.covs = var.clamp_min(self.cov_floor).contiguous()
        self._refresh_cache()

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        n_iter: int = 35,
        tol: float = 1e-4,
        init: str = "kmeans++",
        seed: int = 42,
        kmeans_iter: int = 8,
        reseed_thresh: float = 1e-3,
        verbose: bool = False,
    ) -> "PyTorchGMM":
        X = X.to(self.device, self.dtype)
        N, D = X.shape
        gen = torch.Generator(device=X.device)
        gen.manual_seed(seed)

        if init == "kmeans++":
            _, labels = self.kmeans_init(X, self.K, gen, n_iter=kmeans_iter, plusplus=True)
        elif init == "random":
            _, labels = self.kmeans_init(X, self.K, gen, n_iter=0, plusplus=False)
        else:
            raise ValueError(f"Unknown init strategy: {init}")

        Nk0, Fk0, Sk0, _ = self._e_step(X, hard_labels=labels, need_second=True)
        self._m_step(Nk0, Fk0, Sk0, N)

        global_var = X.var(dim=0).clamp_min(self.cov_floor)
        self.history_ = []
        prev_ll = -float("inf")

        for it in range(n_iter):
            Nk, Fk, Sk, total_ll = self._e_step(X, hard_labels=None, need_second=True)
            avg_ll = float((total_ll / float(N)).item())
            self.history_.append(avg_ll)
            if not math.isfinite(avg_ll):
                print(f"Non-finite log-likelihood at EM iteration {it}; halting.")
                break

            self._m_step(Nk, Fk, Sk, N)

            if reseed_thresh > 0.0:
                dead = Nk < reseed_thresh
                if dead.any():
                    n_dead = int(dead.sum().item())
                    idx = torch.randint(0, N, (n_dead,), generator=gen, device=X.device)
                    self.means[dead] = X[idx]
                    if self.cov_type == "full":
                        self.covs[dead] = torch.diag(global_var)
                    elif self.cov_type in {"diag", "spherical"}:
                        self.covs[dead] = global_var if self.cov_type == "diag" else global_var.mean()
                    self.weights[dead] = 1.0 / float(N)
                    self.weights = self.weights / self.weights.sum()
                    self._refresh_cache()

            if verbose and (it % 5 == 0 or it == n_iter - 1):
                print(f"  EM iter {it:02d} | train avg LL = {avg_ll:.4f}")
            if tol > 0.0 and abs(avg_ll - prev_ll) < tol:
                break
            prev_ll = avg_ll
        return self

    def num_free_params(self, D: int) -> int:
        K = self.K
        cov_params = {
            "spherical": K,
            "diag": K * D,
            "tied": D * (D + 1) // 2,
            "full": K * D * (D + 1) // 2,
        }[self.cov_type]
        return (K - 1) + K * D + cov_params

    def bic_aic(self, X: torch.Tensor) -> tuple[float, float]:
        total_ll = float(self.score_samples(X).to(torch.float64).sum().item())
        p = self.num_free_params(X.shape[1])
        N = X.shape[0]
        bic = -2.0 * total_ll + p * math.log(N)
        aic = -2.0 * total_ll + 2.0 * p
        return bic, aic

    @torch.no_grad()
    def map_adapt(self, X: torch.Tensor, r: float = 16.0) -> "PyTorchGMM":
        assert self.weights is not None and self.means is not None and self.covs is not None
        X = X.to(self.device, self.dtype)
        Nk, Fk, _, _ = self._e_step(X, hard_labels=None, need_second=False)
        alpha = (Nk / (Nk + r)).unsqueeze(1)
        emp_means = torch.where(Nk.unsqueeze(1) > 0.0, Fk / Nk.clamp_min(1e-10).unsqueeze(1), self.means)
        adapted_means = alpha * emp_means + (1.0 - alpha) * self.means

        spk = PyTorchGMM(self.K, self.cov_type, self.cov_floor, self.device, self.dtype)
        spk.weights = self.weights
        spk.covs = self.covs
        spk.means = adapted_means
        spk.chunk_size = self.chunk_size
        spk._refresh_cache()
        return spk
