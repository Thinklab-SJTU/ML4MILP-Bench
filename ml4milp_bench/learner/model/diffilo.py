"""
Method Name: DiffILO
Adapted from "Differentiable Integer Linear Programming" (ICLR'25)

Loss (training, per instance):
    obj_term   = sigmoid(logits) · c_eff      (expected minimization-view objective)
    cons_pos   = relu(A @ x.T - b).mean(dim=1)   [n_con]  (mean over N Gumbel samples)
    loss_config options:
        "mean"      : obj_term + mu * cons_pos.mean()
        "sum"       : obj_term + mu * cons_pos.sum()
        "normalize" : obj_term/‖c_eff‖ + mu * sum(cons_pos[i]/‖A[i]‖ for i if cons_pos[i]>0)
                      / num_nonzero_cons   [default for SC in original paper]

Mu update (per epoch, after all train batches):
    mu = clip(mu + step_size * (epoch_cons_sum / n_instances - mu_target),
              mu_min, mu_max)
    where epoch_cons_sum accumulates cons_pos.sum() per instance
    (i.e. sum over constraints, averaged over N Gumbel samples)

Validation metrics logged each epoch:
    val/loss      : mean merit = mean(obj_eff + mu * cons_pos.sum()) over num_samples samples
                    Corresponds to original Valid/loss (always sum-mode).
    val/obj       : mean best feasible sampled objective over val_num_samples,
                    or 1e3 if no sampled solution is feasible.
    val/merit     : alias of val/loss for backwards compatibility.
    val/exp_obj   : expected obj_eff = mean(sigmoid(logits) · c_eff)
    val/violation : mean constraint violation over num_samples
    val/feas_rate : fraction of feasible samples among all val_num_samples samples
    val/best_obj  : mean best feasible sampled objective over feasible instances only
    val/mean_sample_obj : mean sampled objective over val_num_samples samples
"""

from typing import Any
import torch
import torch.nn.functional as F
from torch import nn
from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.utils import MILPBatchData


class MILPDiffILOModel(BaseModel):
    def __init__(
        self,
        env,
        backbone: nn.Module,
        num_samples: int = 15,
        temperature: float = 1.0,
        mu_init: float = 5.0,
        mu_step_size: float = 0.01,
        mu_target: float = 1.0,
        mu_min: float = 0.1,
        mu_max: float = 5.0,
        val_num_samples: int = 500,
        val_infeasible_obj: float = 1e3,
        loss_config: str = "normalize",      # "normalize" | "mean" | "sum"
        lr_scheduler: str = "cos",
        learning_rate: float = 1e-4,
        lr_inner: float | None = None,
        lr_output: float | None = None,
        lr_cos_t: int = 200,
        lr_cos_min: float = 0.0,
        weight_decay: float = 0.0,
    ):
        super().__init__(
            env=env,
            model=backbone,
            lr_scheduler=lr_scheduler,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        self.num_samples    = int(num_samples)
        self.val_num_samples = int(val_num_samples)
        self.temperature    = float(temperature)
        self.mu             = float(mu_init)
        self.mu_step_size   = float(mu_step_size)
        self.mu_target      = float(mu_target)
        self.mu_min         = float(mu_min)
        self.mu_max         = float(mu_max)
        self.val_infeasible_obj = float(val_infeasible_obj)
        self.loss_config    = loss_config
        self.lr_inner       = float(learning_rate if lr_inner is None else lr_inner)
        self.lr_output      = float(learning_rate if lr_output is None else lr_output)
        self.lr_cos_t       = int(lr_cos_t)
        self.lr_cos_min     = float(lr_cos_min)

        # Accumulate epoch-level stats for mu update.
        # epoch_cons_sum: sum of cons_pos.sum() per instance (=sum over cons, avg over samples)
        self._epoch_cons_sum      = 0.0
        self._epoch_num_instances = 0

    # ── Helpers ───────────────────────────────────────────────────────────

    def _require_raw_milp_tensors(self, batch: MILPBatchData) -> None:
        if any(t is None for t in (batch.A_rows, batch.A_cols, batch.A_vals, batch.b, batch.c, batch.obj_sense)):
            raise RuntimeError(
                "MILPDiffILOModel requires raw MILP tensors A_rows/A_cols/A_vals/b/c/obj_sense. "
                "Ensure MILPEnv loads data without sol_dir restriction and collate_milp "
                "has access to the raw problem tensors."
            )

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    # ── Optimizer / scheduler ─────────────────────────────────────────────

    def configure_optimizers(self):
        """
        Official DiffILO settings:
          Adam, vars output head uses lr_o, all non-output parameters use lr_i,
          CosineAnnealingLR is stepped once per epoch.
        """
        output_module = getattr(self.model, "out_proj", None)
        output_params = list(output_module.parameters()) if output_module is not None else []
        output_param_ids = {id(p) for p in output_params}
        inner_params = [p for p in self.model.parameters() if id(p) not in output_param_ids]

        param_groups = []
        if output_params:
            param_groups.append({"params": output_params, "lr": self.lr_output})
        if inner_params:
            param_groups.append({"params": inner_params, "lr": self.lr_inner})

        optimizer = torch.optim.Adam(param_groups, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.lr_cos_t,
            eta_min=self.lr_cos_min,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    # ── Gumbel-Softmax hard sampling ─────────────────────────────────────

    def _sample_solutions(
        self,
        logits: torch.Tensor,   # [n_var]
        num_samples: int,
    ) -> torch.Tensor:
        """
        Returns hard binary samples [num_samples, n_var] matching DiffILO's gumbel_sample().
        Exactly mirrors src/utils.py::gumbel_sample():
            logits = logits.reshape(-1,1).repeat(N,1,1)
            logits = cat([zeros, logits], dim=-1)
            return gumbel_softmax(logits, tau, hard=True)[:,:,1]
        """
        # [N, n_var, 1]
        lg = logits.reshape(-1, 1).unsqueeze(0).expand(num_samples, -1, -1)
        # [N, n_var, 2]: class-0 logit = 0, class-1 logit = logit
        two_class = torch.cat([torch.zeros_like(lg), lg], dim=-1)
        # hard Gumbel-Softmax → take class-1  → [N, n_var]
        return F.gumbel_softmax(two_class, tau=self.temperature, hard=True, dim=-1)[..., 1]

    # ── Per-instance violation ────────────────────────────────────────────

    def _instance_violation_dense(
        self,
        samples: torch.Tensor,       # [S, n_var]
        local_rows: torch.Tensor,    # [nnz]  global-offset rows
        local_cols: torch.Tensor,    # [nnz]  global-offset cols
        local_vals: torch.Tensor,    # [nnz]
        local_b: torch.Tensor,       # [n_con]
        v0: int, c0: int,
    ) -> torch.Tensor:
        """
        Returns cons_pos [n_con]: constraint violation averaged over S samples.
        Assumes all constraints are <= (after to_leq_inplace).
        Matches DiffILO's  relu(A @ x.T - b).mean(dim=1).
        """
        n_con = local_b.shape[0]
        n_var = samples.shape[1]

        A_dense = samples.new_zeros(n_con, n_var)
        A_dense[local_rows - c0, local_cols - v0] = local_vals

        # [n_con, S]  →  relu  →  mean over S  →  [n_con]
        Ax = A_dense @ samples.T
        return torch.relu(Ax - local_b.unsqueeze(1)).mean(dim=1)

    # ── Training loss ─────────────────────────────────────────────────────

    def _compute_training_loss(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, float]:
        """
        DiffILO training loss, matching train.py under a unified objective convention:
          obj_term  = sigmoid(logits) · c_eff    (expected minimization-view objective)
          cons_pos  = relu(A @ x.T - b).mean(dim=1)  [n_con]  (mean over N samples)
          loss = obj_term/‖c_eff‖ + mu * nonzero-normalized-cons   (normalize)
               | obj_term + mu * cons_pos.sum()                (sum)
               | obj_term + mu * cons_pos.mean()               (mean)

        Returns (loss, cons_sum_this_batch) for mu accumulation.
        cons_sum_this_batch = sum over instances of cons_pos.sum() (scalar).
        """
        total_loss     = logits.new_tensor(0.0)
        total_cons_sum = 0.0   # for mu update

        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            c0 = int(batch.ptr_con[i].item())
            c1 = int(batch.ptr_con[i + 1].item())

            row_mask  = (batch.A_rows >= c0) & (batch.A_rows < c1)
            local_rows = batch.A_rows[row_mask]
            local_cols = batch.A_cols[row_mask]
            local_vals = batch.A_vals[row_mask]
            local_b    = batch.b[c0:c1]
            local_c    = batch.c[v0:v1] * batch.obj_sense[i]
            local_logits = logits[v0:v1]

            # Gumbel samples [N, n_var]
            samples = self._sample_solutions(local_logits, self.num_samples)

            # cons_pos [n_con]: mean violation over N samples  (all <= after normalization)
            cons_pos = self._instance_violation_dense(
                samples, local_rows, local_cols, local_vals, local_b, v0, c0,
            )

            # Expected objective in minimization view: sigmoid(logits) · c_eff.
            obj_term = (torch.sigmoid(local_logits) * local_c).sum()

            if self.loss_config == "normalize":
                c_norm = torch.norm(local_c)
                if c_norm > 0:
                    n_con = local_b.shape[0]
                    n_var = v1 - v0
                    A_dense = samples.new_zeros(n_con, n_var)
                    A_dense[local_rows - c0, local_cols - v0] = local_vals
                    row_norms = torch.norm(A_dense, dim=1)   # [n_con]
                    num_nonzero = (cons_pos > 0).sum()
                    if num_nonzero > 0:
                        nonzero_mask = cons_pos > 0
                        norm_viol = (cons_pos[nonzero_mask]
                                     / row_norms[nonzero_mask].clamp(min=1e-8))
                        loss_i = obj_term / c_norm + self.mu * norm_viol.sum() / num_nonzero
                    else:
                        loss_i = obj_term / c_norm
                else:
                    loss_i = obj_term
            elif self.loss_config == "sum":
                loss_i = obj_term + self.mu * cons_pos.sum()
            else:  # "mean"
                loss_i = obj_term + self.mu * cons_pos.mean()

            total_loss     = total_loss + loss_i
            total_cons_sum += cons_pos.sum().item()

        loss = total_loss / batch.batch_size
        return loss, total_cons_sum

    # ── Validation metrics ────────────────────────────────────────────────

    @torch.no_grad()
    def _compute_validation_metrics(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
    ) -> dict:
        """Return official-style DiffILO validation metrics on sampled solutions."""
        total_merit      = 0.0   # obj_eff + mu * cons_pos.sum()  (sum-mode, num_samples)
        total_exp_obj    = 0.0   # sigmoid(logits) · c_eff
        total_best       = 0.0
        total_violation  = 0.0
        total_feas       = 0
        total_best_obj   = 0.0
        total_best_obj_n = 0
        total_mean_sobj  = 0.0

        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            c0 = int(batch.ptr_con[i].item())
            c1 = int(batch.ptr_con[i + 1].item())

            row_mask   = (batch.A_rows >= c0) & (batch.A_rows < c1)
            local_rows = batch.A_rows[row_mask]
            local_cols = batch.A_cols[row_mask]
            local_vals = batch.A_vals[row_mask]
            local_b    = batch.b[c0:c1]
            local_c    = batch.c[v0:v1] * batch.obj_sense[i]
            local_logits = logits[v0:v1]

            # ── Pass 1: num_samples for merit / violation ─────────────
            samples_s = self._sample_solutions(local_logits, self.num_samples)

            cons_pos = self._instance_violation_dense(
                samples_s, local_rows, local_cols, local_vals, local_b, v0, c0,
            )  # [n_con]

            exp_obj   = (torch.sigmoid(local_logits) * local_c).sum().item()
            merit_i   = exp_obj + self.mu * cons_pos.sum().item()   # sum-mode, matches original
            total_merit     += merit_i
            total_exp_obj   += exp_obj
            total_violation += cons_pos.mean().item()

            samples_f = self._sample_solutions(local_logits, self.val_num_samples)
            n_con = c1 - c0
            n_var = v1 - v0
            A_dense = samples_f.new_zeros(n_con, n_var)
            A_dense[local_rows - c0, local_cols - v0] = local_vals
            viol_sum = torch.relu(A_dense @ samples_f.T - local_b.unsqueeze(1)).sum(dim=0)
            sample_obj = samples_f @ local_c
            feasible_mask = viol_sum <= 1e-6
            n_feas = int(feasible_mask.sum().item())
            total_feas += n_feas

            if n_feas > 0:
                best_obj = sample_obj[feasible_mask].min().item()
                total_best_obj += best_obj
                total_best_obj_n += 1
            else:
                best_obj = self.val_infeasible_obj

            total_best += best_obj
            total_mean_sobj += sample_obj.mean().item()

        n = batch.batch_size
        return {
            "loss":             total_merit / n,
            "merit":            total_merit / n,
            "obj":              total_best / n,
            "exp_obj":          total_exp_obj / n,
            "violation":        total_violation / n,
            "feas_count":       total_feas,
            "best_obj_sum":     total_best_obj,
            "best_obj_n":       total_best_obj_n,
            "mean_sample_obj":  total_mean_sobj / n,
            "batch_size":       n,
        }

    # ── Lightning hooks ───────────────────────────────────────────────────

    def on_train_epoch_start(self) -> None:
        self._epoch_cons_sum      = 0.0
        self._epoch_num_instances = 0

    def on_train_epoch_end(self) -> None:
        """Update mu once per epoch, matching DiffILO train.py line 239:
        mu = mu + step_size * (epoch_cons / num_samples - mu_value)
        where epoch_cons = sum of cons_pos.sum() per instance,
              num_samples = total number of instances processed.
        """
        if self._epoch_num_instances > 0:
            mean_cons = self._epoch_cons_sum / self._epoch_num_instances
            self.mu = float(
                max(min(self.mu + self.mu_step_size * (mean_cons - self.mu_target),
                        self.mu_max), self.mu_min)
            )

    def on_validation_epoch_start(self) -> None:
        self._val_metrics = {
            "loss": 0.0, "merit": 0.0, "obj": 0.0, "exp_obj": 0.0, "violation": 0.0,
            "feas_count": 0, "best_obj_sum": 0.0, "best_obj_n": 0,
            "mean_sample_obj": 0.0, "n": 0,
        }

    def on_validation_epoch_end(self) -> None:
        m = self._val_metrics
        n = m["n"]
        if n == 0 or getattr(self, "_trainer", None) is None:
            return

        sync_dist = self._sync_dist_enabled()
        log_kw = dict(on_epoch=True, sync_dist=sync_dist, batch_size=n)

        # val/loss = "Valid/loss" in original DiffILO: obj + mu*cons_pos.sum() (sum-mode)
        self.log("val/loss",            m["loss"] / n,            prog_bar=True,  **log_kw)
        self.log("val/merit",           m["merit"] / n,           prog_bar=False, **log_kw)
        # val/obj = "Valid/best" in original DiffILO: best feasible obj or 1e3
        self.log("val/obj",             m["obj"] / n,             prog_bar=False, **log_kw)
        self.log("val/exp_obj",         m["exp_obj"] / n,         prog_bar=False, **log_kw)
        self.log("val/violation",       m["violation"] / n,       prog_bar=False, **log_kw)
        self.log("val/feas_rate",       m["feas_count"] / (n * self.val_num_samples),
                 prog_bar=True, **log_kw)
        self.log("val/mean_sample_obj", m["mean_sample_obj"] / n, prog_bar=True, **log_kw)
        self.log("train/mu",            float(self.mu),           prog_bar=False, **log_kw)
        if m["best_obj_n"] > 0:
            self.log("val/best_obj", m["best_obj_sum"] / m["best_obj_n"],
                     prog_bar=False, **log_kw)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        self._require_raw_milp_tensors(batch)
        batch = batch.to(self.device)

        logits = self.model(batch)
        if isinstance(logits, tuple):
            raise RuntimeError(
                "MILPDiffILOModel expects unified backbone output, but got split_vars output."
            )

        sync_dist = self._sync_dist_enabled()

        if phase == "train":
            loss, cons_sum = self._compute_training_loss(logits, batch)

            self._epoch_cons_sum      += cons_sum
            self._epoch_num_instances += batch.batch_size

            if getattr(self, "_trainer", None) is not None:
                self.log("train/loss", loss,
                         on_step=True, on_epoch=True, prog_bar=True,
                         batch_size=batch.batch_size, sync_dist=sync_dist)
                self.log("train/cons_sum_per_inst",
                         cons_sum / batch.batch_size,
                         on_step=False, on_epoch=True, prog_bar=False,
                         batch_size=batch.batch_size, sync_dist=sync_dist)

        else:  # val / test
            metrics = self._compute_validation_metrics(logits, batch)

            n = metrics["batch_size"]
            self._val_metrics["loss"]            += metrics["loss"] * n
            self._val_metrics["merit"]           += metrics["merit"] * n
            self._val_metrics["obj"]             += metrics["obj"] * n
            self._val_metrics["exp_obj"]         += metrics["exp_obj"] * n
            self._val_metrics["violation"]       += metrics["violation"] * n
            self._val_metrics["feas_count"]      += metrics["feas_count"]
            self._val_metrics["best_obj_sum"]    += metrics["best_obj_sum"]
            self._val_metrics["best_obj_n"]      += metrics["best_obj_n"]
            self._val_metrics["mean_sample_obj"] += metrics["mean_sample_obj"] * n
            self._val_metrics["n"]               += n

            loss = logits.new_tensor(metrics["loss"])

        return loss
