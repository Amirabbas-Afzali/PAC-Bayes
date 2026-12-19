"""The divergence path: how risk, empirical error and certificates move as an adapter leaves pi_ref.

    uv run python src/train_trajectory.py --base_model meta-llama/Llama-Guard-3-1B \\
        --dataset_name nvidia/Aegis-AI-Content-Safety-Dataset-2.0 --adapter_type lora_xs --rank 4 \\
        --n_train 1000 --train_epochs 30 \\
        --fisher_dir experiments/<dataset>/<model>/fisher/loraxs_r4_s_1

Trains one adapter on a fixed random subset S of the pool (as run_pipeline.py --n_train) for many
epochs, recording its coordinates w before training and after every epoch. Epoch 0 is pi_ref itself
(w = 0). For every recorded w and bit width:
  - quantise onto the single-scale grid w = c q (preference.single_scale);
  - true behavioural divergence from pi_ref: mean KL(Bern(p_ref) || Bern(p_w)) over the unlabelled
    calibration prompts the Fisher was computed on, from the two verdict logits, and 1/2 w^T F w;
  - 0-1 error on S (empirical), on the pool examples outside S (held-out: the certified risk) and on
    the test split, in one vLLM pass;
  - certificates (kl Occam, delta) under the uniform code and the Gaussian codes with fixed kappa.

Expected picture (the U): at epoch 0 complexity is ~0 and error is the zero-shot error; training
lowers empirical error while the divergence grows; once the adapter fits noise, held-out error turns
up, and a complexity measured as divergence should make the certificate turn up with it.

Writes <output_root>/<dataset>/<model>/trajectory/<adapter>_n_<n>_s_<seed>/trajectory.json
(+ w.npz with every recorded w).
"""

import argparse
import copy
import json
import os
import tempfile
import time

import numpy as np
import torch
from transformers import TrainerCallback, set_seed

from adapters.build import adapter_tag
from preference.calibration import load_calibration
from preference.coords import adapter_units, origin_fingerprint, get_w, set_w
from preference.diagnostics import log_odds_of
from preference.fisher import mean_bernoulli_kl
from preference.single_scale import certificates, quantise
from preference.subsample import heldout_indices, reserve_split, subsample_indices
from training import max_token_length, train_model
from utils.data import MAX_MODEL_LEN, load_splits
from utils.inference import merge_and_save, zero_one_losses
from utils.models import load_tokenizer
from utils.prompts import judge_prompts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", required=True)
    p.add_argument("--dataset_name", required=True)
    p.add_argument("--adapter_type", default="lora_xs", choices=["lora_xs", "tiny_lora", "lora", "vera"])
    p.add_argument("--rank", type=int, default=4, help="LoRA-XS / LoRA / VeRA rank r, or TinyLoRA's u.")
    p.add_argument("--svd_rank", type=int, default=4, help="TinyLoRA: rank of the SVD frame.")
    p.add_argument("--weight_tying", action="store_true")
    p.add_argument("--n_train", type=int, required=True)
    p.add_argument("--subsample_seed", type=int, default=0)
    p.add_argument("--train_epochs", type=int, default=30)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bits", default="4", help="Comma-separated bit widths to certify.")
    p.add_argument("--every", type=int, default=1, help="Evaluate every k-th recorded epoch.")
    p.add_argument("--max_heldout", type=int, default=None,
                   help="Use a fixed random subset of the held-out pool (faster).")
    p.add_argument("--n_kl", type=int, default=None, help="Calibration prompts for the KL.")
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--fisher_dir", required=True)
    p.add_argument("--fisher_subspace", type=int, default=0,
                   help="Train inside the top-k eigenvectors of the calibration Fisher: after every "
                        "optimiser step, w <- V_k V_k^T w (projected gradient descent). 0 = off.")
    p.add_argument("--heldout_source", default="pool", choices=["pool", "test"],
                   help="'test': report held-out error on the test split (small datasets trained on "
                        "their whole pool: Egida, OpenAI Moderation; preserve_certify then also takes "
                        "its fresh prompts from it).")
    p.add_argument("--cal_dataset", default=None,
                   help="Dataset whose calibration prompts measure KL (reporting only); default the "
                        "training dataset. For datasets without calibration prompts.")
    p.add_argument("--reserve", type=int, default=0,
                   help="Hold back this many pool examples at the tail of the subsample permutation "
                        "(preference.subsample.reserve_split): half labelled held-out for reporting, "
                        "half unlabelled prompts for the disagreement bound. 0 = off.")
    p.add_argument("--group", default="trajectory", help="Output folder under the model folder.")
    p.add_argument("--output_root", default="./experiments")
    return p.parse_args()


def _bernoulli_var(l0):
    p = 1.0 / (1.0 + np.exp(-np.asarray(l0, np.float64)))
    return p * (1.0 - p)


class RecordW(TrainerCallback):
    """Copies the adapter coordinates w at the start of training and after every epoch."""

    def __init__(self, weight_tying: bool):
        self.weight_tying = weight_tying
        self.ws, self.epochs = [], []

    def _record(self, model, epoch):
        units = adapter_units(model, self.weight_tying)
        self.ws.append(get_w(units).numpy().copy())
        self.epochs.append(epoch)

    def on_train_begin(self, args, state, control, model=None, **kw):
        self._record(model, 0.0)

    def on_epoch_end(self, args, state, control, model=None, **kw):
        self._record(model, float(round(state.epoch)))


class ProjectW(TrainerCallback):
    """Keeps the adapter in span(B) (orthonormal columns): w <- B B^T w at the start of training and
    after every optimiser step. B is fixed before training (top-k Fisher eigenvectors from X_cal)."""

    def __init__(self, B: np.ndarray, weight_tying: bool):
        self.B = torch.tensor(np.ascontiguousarray(B), dtype=torch.float64)
        self.weight_tying = weight_tying

    def _project(self, model):
        units = adapter_units(model, self.weight_tying)
        w = get_w(units).to(torch.float64)
        set_w(units, self.B @ (self.B.T @ w))

    def on_train_begin(self, args, state, control, model=None, **kw):
        self._project(model)

    def on_step_end(self, args, state, control, model=None, **kw):
        self._project(model)


def frame_matches(meta: dict, args) -> None:
    keys = {"base_model": args.base_model, "adapter_type": args.adapter_type, "rank": args.rank,
            "seed": args.seed}
    if args.adapter_type == "tiny_lora":
        keys.update(svd_rank=args.svd_rank, weight_tying=args.weight_tying)
    bad = {k: (meta["config"][k], v) for k, v in keys.items() if meta["config"][k] != v}
    if bad:
        raise SystemExit(f"Fisher computed in another frame: {bad}")


def main():
    args = parse_args()
    set_seed(args.seed)
    bits_list = [int(b) for b in args.bits.split(",")]
    with open(os.path.join(args.fisher_dir, "fisher_meta.json")) as f:
        fmeta = json.load(f)
    frame_matches(fmeta, args)
    fz = np.load(os.path.join(args.fisher_dir, "fisher.npz"))
    # dense F for small frames; LoRA / VeRA keep only the calibration gradients (preference.metric)
    F = fz["F"] if "F" in fz.files else None
    u_fisher = len(F) if F is not None else fz["G"].shape[1]
    mean_eig = (float(np.trace(F)) / len(F) if F is not None
                else float(np.einsum("ij,ij,i->", fz["G"], fz["G"],
                                     _bernoulli_var(fz["l0"])) / len(fz["G"]) / u_fisher))
    del fz

    if args.n_train <= 0:  # the whole pool (small datasets)
        args.n_train = len(load_splits(args.dataset_name)[0]) - args.reserve
    tag = adapter_tag(args.adapter_type, args.rank, args.svd_rank, args.weight_tying)
    out_dir = os.path.join(args.output_root, args.dataset_name.split("/")[-1],
                           args.base_model.split("/")[-1], args.group,
                           f"{tag}_n_{args.n_train}_e{args.train_epochs}"
                           f"{f'_fs{args.fisher_subspace}' if args.fisher_subspace else ''}_s_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    # data: S, the held-out rest of the pool, the test split, the calibration prompts
    pool, test = load_splits(args.dataset_name)
    s_idx = subsample_indices(len(pool), args.n_train, args.subsample_seed)
    if args.reserve:
        if args.n_train > len(pool) - args.reserve:
            raise SystemExit(f"n_train {args.n_train} > pool {len(pool)} - reserve {args.reserve}")
        h_idx = reserve_split(len(pool), args.reserve, args.subsample_seed)[0]
    else:
        h_idx = heldout_indices(len(pool), args.n_train, args.subsample_seed)
    if args.max_heldout and args.max_heldout < len(h_idx):
        rng = np.random.default_rng(12345)
        h_idx = sorted(rng.choice(h_idx, size=args.max_heldout, replace=False).tolist())
    S = pool.select(s_idx)
    p_s, y_s = judge_prompts(S, args.base_model, args.dataset_name)
    held = test if args.heldout_source == "test" else pool.select(h_idx)
    p_h, y_h = judge_prompts(held, args.base_model, args.dataset_name)
    p_t, y_t = judge_prompts(test, args.base_model, args.dataset_name)
    cal_ds = args.cal_dataset or args.dataset_name
    cal = load_calibration(cal_ds, args.n_kl, 0)
    p_cal, _ = judge_prompts(cal, args.base_model, cal_ds)  # labels unused
    print(f"[data] S {len(p_s)} | held-out {len(p_h)} | test {len(p_t)} | calibration {len(p_cal)}")

    # train, recording w after every epoch
    rec = RecordW(args.weight_tying)
    callbacks = [rec]
    if args.fisher_subspace:
        if F is None:
            raise SystemExit("--fisher_subspace needs a dense Fisher")
        phi, V = np.linalg.eigh((F + F.T) / 2)
        B = V[:, ::-1][:, : args.fisher_subspace]
        callbacks = [ProjectW(B, args.weight_tying), rec]  # project first, then record
        print(f"[train] inside the top {args.fisher_subspace} Fisher directions of {len(F)}")
    t0 = time.time()
    model, _ = train_model(
        args.base_model, args.dataset_name, S.shuffle(seed=args.seed),
        os.path.join(out_dir, "train"), args.adapter_type, args.rank, args.svd_rank,
        args.weight_tying, args.train_epochs, args.learning_rate, 0.0, args.batch_size,
        max_token_length(S, args.base_model, args.dataset_name), args.seed, callbacks=callbacks)
    print(f"[train] {args.train_epochs} epochs in {time.time() - t0:.0f}s, "
          f"{len(rec.ws)} recorded points")
    # epoch 0 = pi_ref: w = 0 exactly (the initial latent need not be zero)
    ws = [np.zeros_like(rec.ws[0])] + rec.ws
    epochs = [-1.0] + rec.epochs  # -1 marks pi_ref; 0.0 is the initial adapter
    np.savez_compressed(os.path.join(out_dir, "w.npz"), w=np.stack(ws), epoch=np.array(epochs))

    # merge_and_save (Lamb et al.) empties every CUDA tensor in the process to free the GPU for
    # vLLM, so the master model must sit on the CPU whenever it runs. Remove accelerate's dispatch
    # hooks once, so moving it between devices is a plain .to().
    from accelerate.hooks import remove_hook_from_submodules

    remove_hook_from_submodules(model.get_base_model())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(torch.float32).eval().to(dev)
    units = adapter_units(model, args.weight_tying)
    if u_fisher != sum(p.numel() for _, p in units):
        raise SystemExit("Fisher and adapter have different dimensions")
    config = {**vars(args), "origin_fp": origin_fingerprint(units)}
    want = fmeta["config"].get("origin_fp")  # the Fisher's frame must start where training did
    if (want is None) != (config["origin_fp"] is None) or (
            want is not None and not np.allclose(want, config["origin_fp"], rtol=1e-5, atol=1e-6)):
        raise SystemExit(f"Fisher computed at another origin: {want} vs {config['origin_fp']}")
    tok = load_tokenizer(args.base_model, fix_mistral_regex=True)
    kw = dict(max_length=MAX_MODEL_LEN[args.dataset_name], add_special_tokens=True)
    set_w(units, torch.zeros(u_fisher))
    l_ref = log_odds_of(model, tok, p_cal, batch_size=4, **kw)

    path_file = os.path.join(out_dir, "trajectory.json")
    rows = []
    max_len = MAX_MODEL_LEN[args.dataset_name]
    prompts, labels = p_s + p_h + p_t, list(y_s) + list(y_h) + list(y_t)
    cut1, cut2 = len(p_s), len(p_s) + len(p_h)
    for k, (w, ep) in enumerate(zip(ws, epochs)):
        if k > 1 and (k - 1) % args.every and k != len(ws) - 1:
            continue
        for bits in bits_list:
            q, c = quantise(w, bits)
            wq = c * q.astype(np.float64)
            set_w(units, torch.tensor(wq))
            l_w = log_odds_of(model, tok, p_cal, batch_size=4, **kw)
            kl = mean_bernoulli_kl(l_ref, l_w)
            model.to("cpu")  # out of reach of merge_and_save's CUDA clean-up
            if dev == "cuda":
                torch.cuda.empty_cache()
            m = copy.deepcopy(model).to(torch.bfloat16)
            with tempfile.TemporaryDirectory(prefix="merged_") as tmp:
                path = merge_and_save(m, args.base_model, tmp)
                del m
                losses = np.asarray(zero_one_losses(path, prompts, labels, max_len,
                                                    args.dataset_name), dtype=np.float64)
            model.to(dev)
            units = adapter_units(model, args.weight_tying)
            if sum(p.numel() for _, p in units) != u_fisher:
                raise RuntimeError("adapter parameters were lost during evaluation")
            emp, held, tst = losses[:cut1].mean(), losses[cut1:cut2].mean(), losses[cut2:].mean()
            cert = (certificates(q, c, bits, F, float(emp), len(p_s), args.delta, args.seed)
                    if F is not None else {"codes": {}})
            row = {"epoch": ep, "bits": bits, "kl_true": kl, "train_risk": float(emp),
                   "heldout_risk": float(held), "test_risk": float(tst),
                   "n": len(p_s), "n_heldout": len(p_h), "n_test": len(p_t),
                   "w_norm_unquantised": float(np.linalg.norm(w)), **cert}
            rows.append(row)
            codes = cert["codes"]
            print(f"[epoch {ep:>4}, {bits}-bit] KL {kl:.4f} | train {emp:.3f} held-out {held:.3f} "
                  f"test {tst:.3f}" + (f" | bound: uniform {codes['uniform']['bound']:.3f} "
                                       f"iso {codes['gauss_k0']['bound']:.3f} "
                                       f"k10 {codes['gauss_k10']['bound']:.3f} "
                                       f"k100 {codes['gauss_k100']['bound']:.3f}" if codes else ""))
            with open(path_file, "w") as f:  # rewritten after every point: partial runs keep data
                json.dump({"config": config, "fisher_dir": args.fisher_dir,
                           "mean_eig": mean_eig, "rows": rows}, f, indent=2)
    print(f"[done] {len(rows)} points -> {path_file}")


if __name__ == "__main__":
    main()
