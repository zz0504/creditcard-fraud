# -*- coding: utf-8 -*-
"""扩展模型（models_extra.py）：白化残差 PCA 评分、Torch 小型自编码器、HGB 监督对照。

纪律（只读审查 2026-11-06 建议 / 策划书边界）：
- AE 与 PCA 使用相同数据切分、输入特征（仅 V1–V28）与训练期缩放；
- AE 早停集 = 训练时间段末尾预留的正常样本（不是验证集）；
- 所有组件只做预注册网格与种子，不追测试分数调参；
- 未稳定优于 PCA 的模型保留为对照，不写成性能提升。
"""

import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier


# ---------------- 白化加权残差（PCA 深挖） ----------------

def fit_whitened_resid(pca, X_train_normal):
    """在训练正常样本上估计各维残差标准差，返回评分上下文。"""
    R = X_train_normal - pca.inverse_transform(pca.transform(X_train_normal))
    rstd = R.std(axis=0)
    rstd[rstd == 0] = 1.0
    return rstd


def whitened_resid_score(pca, X, rstd):
    """按残差方向的正常波动大小加权重构误差：||(x - recon) / rstd||_2（逐笔独立）。"""
    R = X - pca.inverse_transform(pca.transform(X))
    return np.linalg.norm(R / rstd, axis=1)


def explain_recon(pca, X, rstd, feature_names, top_k=3):
    """检测理由：每笔交易的逐特征标准化重构残差与 top-k 偏离维度。

    仅描述"匿名特征的重构偏差"，不得解释为业务原因（异地消费等）；
    异常分数也不是欺诈概率。
    """
    R = (X - pca.inverse_transform(pca.transform(X))) / rstd
    idx = np.argsort(-np.abs(R), axis=1)[:, :top_k]
    out = []
    for i in range(len(X)):
        out.append([(feature_names[j], float(R[i, j])) for j in idx[i]])
    return out


# ---------------- 稳健 PCA 拟合（抗污染：作用于拟合阶段） ----------------

def fit_robust_pca(X, n_components=26, rounds=3, trim=0.02, seed=42):
    """迭代修剪 PCA：拟合 → 剔除残差 top `trim` 比例样本 → 重拟合，共 `rounds` 轮。

    依据（污染分解实验，2026-11-06）：PCA 污染脆弱性 ~100% 来自主成分方向被污染，
    评分阶段（L2/标准化）无差别崩塌——因此缓解必须作用于拟合阶段。实测 0.1% 污染
    下 AP 0.005→0.650（剔除 87% 混入欺诈，残留少量时 PCA 容忍）。
    返回 (pca, kept_idx)：kept_idx 为进入最终拟合的行索引（相对输入 X）。
    """
    idx = np.arange(len(X))
    pca = PCA(n_components=n_components, random_state=seed).fit(X[idx])
    for _ in range(rounds):
        r = np.linalg.norm(X[idx] - pca.inverse_transform(pca.transform(X[idx])), axis=1)
        keep = r <= np.quantile(r, 1.0 - trim)
        idx = idx[keep]
        pca = PCA(n_components=n_components, random_state=seed).fit(X[idx])
    return pca, idx


# ---------------- HGB 监督对照 ----------------

def make_hgb(max_iter=300, learning_rate=0.1, seed=42) -> HistGradientBoostingClassifier:
    """与 LR 相同信息条件（完整训练集+标签）的梯度提升树参照。"""
    return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=learning_rate,
                                          class_weight="balanced", random_state=seed)


# ---------------- Torch 小型自编码器 ----------------

class TorchAE:
    """28→16→8→16→28 全连接自编码器（ReLU 中间层、线性输出）。

    - 只用正常训练样本学习重构；早停集由调用方传入（训练期时间末尾正常样本）；
    - noise>0 时为去噪 AE（输入加高斯噪声，目标为干净输入）；
    - score() 为 L2 重构误差，逐笔独立（eval 模式、无 dropout）。
    """

    def __init__(self, dims=(28, 16, 8, 16, 28), seed=42, lr=1e-3, noise=0.0):
        import torch
        import torch.nn as nn
        self.torch = torch
        self.noise = float(noise)
        self.best_epoch = None
        self.loss_history = []
        torch.manual_seed(seed)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def fit(self, X_train, X_es, max_epochs=200, patience=20, batch=1024, log=print):
        torch = self.torch
        Xtr = torch.tensor(np.asarray(X_train, dtype=np.float32))
        Xes = torch.tensor(np.asarray(X_es, dtype=np.float32))
        g = torch.Generator().manual_seed(0)
        best, best_state, wait = float("inf"), None, 0
        n = len(Xtr)
        t0 = time.perf_counter()
        for epoch in range(1, max_epochs + 1):
            self.net.train()
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, batch):
                xb = Xtr[perm[s:s + batch]]
                inp = xb + self.noise * torch.randn(xb.shape, generator=g) if self.noise > 0 else xb
                self.opt.zero_grad()
                loss = self.loss_fn(self.net(inp), xb)
                loss.backward()
                self.opt.step()
            self.net.eval()
            with torch.no_grad():
                es_loss = float(self.loss_fn(self.net(Xes), Xes))
            self.loss_history.append(es_loss)
            if es_loss < best - 1e-7:
                best, best_state, wait = es_loss, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmin(self.loss_history)) + 1
        self.fit_sec = round(time.perf_counter() - t0, 2)
        log(f"    AE fit 完成: best_epoch={self.best_epoch}, es_loss={best:.6f}, 用时 {self.fit_sec}s")

    def score(self, X) -> np.ndarray:
        torch = self.torch
        self.net.eval()
        with torch.no_grad():
            Xs = torch.tensor(np.asarray(X, dtype=np.float32))
            R = Xs - self.net(Xs)
            return torch.norm(R, dim=1).numpy().astype(float)
