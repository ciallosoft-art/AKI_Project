# AKI 二分类模型训练与性能评估

课程作业《可解释的急性肾损伤预测模型》中**模型训练与性能评估**部分。本目录只包含：数据校验、必要预处理、6 个预先规定的传统机器学习模型 + 3 个事后补充对照模型 + 1 个基线的嵌套交叉验证（含 10 次重复）、性能评价、全量重训与模型交付。

**不包含**：SHAP、LIME、特征重要性、医学风险因素解释、列线图、DCA、前端或部署（由其他组员负责）。不使用深度学习。

> 结果仅为课程数据集上的**内部验证**。数据字典未提供（特征含义、采集时点、是否同一患者均未知），不能宣称临床可用。

## 1. 环境与复现

测试环境：Windows 11 x64，Python 3.11.18（conda 环境 `aki-ml`），仅 CPU。

```bash
conda create -n aki-ml python=3.11 -y
conda activate aki-ml
python -m pip install -r requirements.txt        # 直接依赖（已固定版本）
# 或完全一致的环境：python -m pip install -r requirements-lock.txt

python -m src.train --data aki.xlsx --output outputs --seed 42   # 主实验 + 10 次重复嵌套 CV（约 3.5 分钟，28 核）
python -m pytest tests -q                                          # 33 项测试
```

可选参数：`--sheet Sheet1`、`--n-repeats 10`（重复嵌套 CV 次数，含主实验；`0` = 只跑主实验，约 45 秒）、`--n-jobs N`（并行任务数，结果与其无关，已验证逐字节一致）、`--models LR GBDT ...`（只跑子集）、`--smoke`（缩减树模型搜索空间的流程检查；**输出不是实验结果**，请写到其他目录）。

主要依赖版本：numpy 1.26.4、pandas 2.2.3、openpyxl 3.1.5、scikit-learn 1.5.2、scipy 1.14.1、xgboost 2.1.3、matplotlib 3.9.2、seaborn 0.13.2、joblib 1.4.2、threadpoolctl 3.8.0、pytest 8.3.4（完整列表见 `outputs/environment.txt`）。

## 2. 项目结构

```text
├── aki.xlsx                 原始数据（只读，SHA256 951ef624…a23f，运行前后校验）
├── TASK.md                  任务说明（仅本地保留，已加入 .gitignore，不在仓库中）
├── requirements.txt         固定版本的直接依赖
├── requirements-lock.txt    实际运行环境的 pip freeze
├── src/
│   ├── data.py              读取、校验、特征/标签提取
│   ├── models.py            Pipeline、模型与参数空间
│   ├── evaluate.py          指标与性能图
│   ├── report.py            根据真实输出生成 training_report.md
│   ├── repeated_cv.py       补充：重复嵌套交叉验证
│   └── train.py             嵌套交叉验证、全量重训、产物保存（入口）
├── tests/test_pipeline.py   数据/划分/泄漏/指标/产物一致性测试
└── outputs/                 全部实验产物（见第 5 节）
```

## 3. 训练集 / 测试集如何划分

**不单独划出固定测试集**。256 个样本若再切出 20% 测试集，只有约 51 例（16 例正类），单次估计波动很大，且剩余训练样本更少。本项目用**嵌套分层交叉验证**，让每个样本都恰好当一次“测试样本”，同时保证调参和评估互不重叠：

```text
全部 256 例（正类 82）
│
├─ 外层 5 折 StratifiedKFold(shuffle, seed 42) —— 用于【评估】
│   第 k 折：外层验证集（≈“测试集”）51–52 例（16–17 正类）
│            外层训练集 204–205 例（65–66 正类）
│            │
│            └─ 内层 3 折 StratifiedKFold(shuffle, seed 42+k) —— 只在外层训练集内部【调参】
│                 每次：内层训练 136–137 例 / 内层验证 68–69 例（21–22 正类）
│                 → 选出内层平均 AUROC 最高的参数
│                 → 用该参数在完整外层训练集（204–205 例）重新拟合
│                 → 预测外层验证集（这 51–52 例从未参与本折的调参和拟合）
│
└─ 5 折跑完：每个样本恰有 1 次样本外预测 → 每个模型 256 条 OOF 预测 → 计算指标
```

| 外层折 | 外层训练集 n（正类） | 外层验证/测试集 n（正类） | 内层 3 折验证 n（正类） |
| --- | --- | --- | --- |
| 1 | 204（65） | 52（17） | 68（22） / 68（22） / 68（21） |
| 2 | 205（65） | 51（17） | 69（22） / 68（21） / 68（22） |
| 3 | 205（66） | 51（16） | 69（22） / 68（22） / 68（22） |
| 4 | 205（66） | 51（16） | 69（22） / 68（22） / 68（22） |
| 5 | 205（66） | 51（16） | 69（22） / 68（22） / 68（22） |
| 全量重训 | 256（82） | —（仅交付，不评估） | 86（28） / 85（27） / 85（27） |

- 分层：每折正类比例都保持约 32%。全部 10 个模型共用完全相同的外层和内层划分，比较公平。
- 标准化等预处理在 Pipeline 内部，每次只用当前训练部分拟合，验证/测试部分只做 `transform`，不会泄漏。
- 每行属于哪个外层验证折见 `outputs/splits.csv`（`row_id, outer_fold`，`outer_fold == k` 即第 k 折的测试样本，其余为训练样本）；内层划分见 `outputs/inner_splits.csv`。
- **重复嵌套 CV（补充）**：把上面整个流程用 10 个不同种子（42, 1042, …, 9042）各跑一次，每次得到一种新的 5 折划分，用来观察结果对“怎么分”的敏感程度；第 0 次就是主实验。每次重复的划分见 `outputs/repeated_cv/repeated_splits.csv`。
- 因为没有患者 ID，只能按样本划分；若同一患者有多条记录，可能跨越训练和测试折（见限制）。

## 4. 方法摘要

- **数据**：256 样本 × 46 特征（`X_1`–`X_26` 二值，`X_27`–`X_46` 数值），标签 `y`（0: 174，1: 82）；无缺失、无重复、无恒定列。`y=1` 为正类。`row_id` = 0 起始的数据行号，仅用于划分与交付，不参与训练。
- **预处理**（全部在 Pipeline 内，只在训练折上拟合）：LR / ElasticNet_LR / SVM 对数值列 `StandardScaler`，二值列保持 0/1；树模型不标准化；众数/中位数填补器仅为防御性实现（本数据无缺失）。不做 SMOTE、异常值删除或全量特征筛选。
- **正式模型（6 个，任务说明 TASK.md 中预先规定）**：LR(L2)；ElasticNet_LR(saga)；SVM(RBF, probability=True)；RF；GBDT；XGBoost(CPU, hist)。LR/EN/SVM 用 GridSearchCV，RF/GBDT/XGBoost 用 RandomizedSearchCV（20 组，固定种子）。参数空间按 TASK.md。
- **补充对照模型（3 个，事后加入）**：LDA（`solver='lsqr'`，shrinkage ∈ {auto, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9}）；KNN（n_neighbors ∈ {5, 9, 15, 21, 31} × weights ∈ {uniform, distance} × p ∈ {1, 2}）；ExtraTrees（与 RF 相同参数空间，随机搜索 20 组）。它们在看到 6 个正式模型的结果之后才加入，参数空间在首次运行前固定；评估流程与正式模型完全相同，但**不参与候选最佳模型评选**，名次仅作描述。在表格和图中以“（补充）”或 `†` 标注。
- **基线**：Dummy(prior)。全部参数空间记录于 `outputs/run_config.json`。
- **嵌套 CV**：外层 `StratifiedKFold(5, shuffle, 42)`，内层每个外层训练集上 `StratifiedKFold(3, shuffle, 42+折号)`；所有模型共用同一外层划分和同一内层划分。内层以 ROC AUC（正类概率）调参，最佳参数在完整外层训练集重拟合后预测外层验证折，得到每模型 256 条 OOF 预测。
- **阈值**：固定 0.5（`y_pred = 1(p ≥ 0.5)`），不做阈值调优，不用外层折做 early stopping。
- **候选最佳模型规则（预先规定）**：仅在 6 个正式模型中（排除 Dummy 和补充模型）按外层五折平均 AUROC 降序；并列看平均 AP，再看平均 Brier。
- **全量重训**：每个模型在全部 256 样本上重新三折调参并重训，仅用于交付，不用于估计性能。

## 5. 结果概要（`outputs/`，seed 42）

| 排名（正式模型） | 模型 | AUROC（五折均值 ± SD） | AP（五折均值 ± SD） | Brier（五折均值 ± SD） | OOF AUROC | 全部 9 个模型中名次（描述） |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | GBDT | 0.855 ± 0.039 | 0.725 ± 0.041 | 0.149 ± 0.015 | 0.850 | 1 |
| 2 | XGBoost | 0.845 ± 0.056 | 0.701 ± 0.086 | 0.158 ± 0.025 | 0.825 | 2 |
| 3 | RF | 0.839 ± 0.053 | 0.689 ± 0.096 | 0.155 ± 0.024 | 0.843 | 3 |
| 4 | ElasticNet_LR | 0.828 ± 0.054 | 0.641 ± 0.077 | 0.173 ± 0.018 | 0.810 | 5 |
| 5 | SVM | 0.815 ± 0.054 | 0.663 ± 0.067 | 0.162 ± 0.020 | 0.809 | 7 |
| 6 | LR | 0.808 ± 0.056 | 0.640 ± 0.090 | 0.183 ± 0.030 | 0.792 | 8 |
| — | LDA（补充） | 0.835 ± 0.059 | 0.686 ± 0.087 | 0.163 ± 0.046 | 0.828 | 4 |
| — | ExtraTrees（补充） | 0.822 ± 0.058 | 0.675 ± 0.081 | 0.187 ± 0.017 | 0.797 | 6 |
| — | KNN（补充） | 0.767 ± 0.058 | 0.599 ± 0.110 | 0.183 ± 0.010 | 0.769 | 9 |
| — | Dummy | 0.500 ± 0.000 | 0.320 ± 0.009 | 0.218 ± 0.003 | 0.490 | — |

内部验证下的候选最佳模型为 **GBDT**；它与第 2 名的平均 AUROC 差（0.010）小于其折间 SD，模型间差异不应解读为显著优势。SD 是折间标准差，不是置信区间。没有补充模型的平均 AUROC 超过 GBDT。

**补充：10 次重复嵌套 CV**（每次重复先算五折均值，再跨重复汇总；SD 为重复间 SD，只反映划分波动，不是置信区间）：

| 模型 | AUROC 重复均值 ± SD | AUROC 范围 | AP 重复均值 | Brier 重复均值 | 平均排名（正式模型内） | 排第 1 次数（正式模型内） | 平均排名（全部 9 个，描述） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF | 0.852 ± 0.009 | 0.839–0.864 | 0.727 | 0.153 | 2.2 | 2/10 | 2.3 |
| GBDT（候选最佳） | 0.852 ± 0.012 | 0.836–0.876 | 0.719 | 0.147 | 2.2 | 2/10 | 2.4 |
| XGBoost | 0.850 ± 0.009 | 0.839–0.865 | 0.721 | 0.153 | 1.6 | 6/10 | 1.8 |
| ElasticNet_LR | 0.832 ± 0.008 | 0.815–0.843 | 0.659 | 0.170 | 4.3 | 0/10 | 5.9 |
| SVM | 0.819 ± 0.013 | 0.798–0.837 | 0.673 | 0.160 | 5.2 | 0/10 | 7.2 |
| LR | 0.815 ± 0.013 | 0.799–0.839 | 0.649 | 0.174 | 5.5 | 0/10 | 7.5 |
| LDA（补充） | 0.841 ± 0.010 | 0.829–0.862 | 0.676 | 0.160 | — | — | 3.8 |
| ExtraTrees（补充） | 0.835 ± 0.007 | 0.822–0.844 | 0.687 | 0.175 | — | — | 5.2 |
| KNN（补充） | 0.785 ± 0.014 | 0.767–0.814 | 0.655 | 0.179 | — | — | 8.9 |

- RF、GBDT、XGBoost 三个树集成模型的重复均值 AUROC 只差 0.0014，10 次重复中前三名都是这三个模型，但内部顺序随划分变化：**三者在本数据上表现相当**，主实验中 GBDT 排第 1 依赖于那一次划分。
- 三个树集成模型稳定优于线性模型和 SVM：GBDT 的 AUROC、AP、Brier 在 10/10 次重复中都优于 LR 和 ElasticNet_LR（重复级 AUROC 差平均 +0.037 和 +0.020）。
- 补充模型：LDA（重复均值 0.841）排在三个树集成模型之后、ElasticNet_LR 之前，是表现最好的线性方法；ExtraTrees（0.835）低于 RF，Brier 也较差（0.175）；KNN（0.785）最弱，且在 0.5 阈值下灵敏度很低（主实验 OOF 0.195）。三个补充模型在 10 次重复中都没有排过第 1。
- 候选最佳模型仍按预先规定的规则由主实验的 6 个正式模型确定（GBDT），不根据重复结果或补充模型事后改选，以免引入新的选择偏差；交付模型均来自主实验。

完整指标、配对差异、分析和限制见 [outputs/training_report.md](outputs/training_report.md)。

## 6. 交付文件（`outputs/`）

| 文件 | 内容 |
| --- | --- |
| `data_summary.json` | 数据规模、字段、类型、缺失、重复、标签分布、校验结果 |
| `run_config.json` | 种子、折数、参数空间、搜索预算、数据 SHA256、评估与选模规则 |
| `environment.txt` | Python 与依赖实际版本 |
| `splits.csv` | `row_id, outer_fold`：每行所在的外层**验证**折（其余 4 折为训练集） |
| `inner_splits.csv` | 内层划分：`stage, outer_fold, row_id, inner_fold` |
| `fold_metrics.csv` | `model, outer_fold` + 全部指标 + `tn, fp, fn, tp` |
| `model_comparison.csv` | `<指标>_cv_mean` / `<指标>_cv_std` = 外层五折均值 / 样本 SD；`<指标>_oof` = 合并 256 条 OOF 计算；`rank_by_rule`、`is_candidate_best` |
| `oof_predictions.csv` | `row_id, outer_fold, model, y_true, y_prob, y_pred`（每模型 256 行） |
| `best_params.json` | 每模型每外层折的最佳参数 + 全量重训参数（Pipeline 参数名，如 `model__C`） |
| `inner_cv_results.csv` | 全部内层搜索候选的内层 AUROC |
| `leader_vs_regularized_lr.csv` | 候选最佳模型与 LR / ElasticNet_LR 的按折配对差异 |
| `model_metadata.json` | 特征顺序、正类、模型类、Pipeline 步骤、路径、阈值、候选最佳模型、重载校验 |
| `warnings_and_diagnostics.json` | 拟合警告（本次 0 条）、零除事件、收敛与概率方向诊断 |
| `models/<model>.joblib` | 全量重训的完整 Pipeline（10 个模型，含 3 个补充模型和 Dummy） |
| `models/folds/<model>_fold_<k>.joblib` | 只在 `outer_fold != k` 的样本上拟合的 Pipeline |
| `models/best_model.joblib` | 候选最佳模型（GBDT）全量 Pipeline 的副本 |
| `figures/` | `roc_curves`、`pr_curves`、`model_comparison`、`confusion_matrix_best`、`calibration_curves`、`repeated_cv_auroc`（PNG 300 DPI + PDF） |
| `repeated_cv/` | 补充重复嵌套 CV：`repeated_summary.csv`（跨重复汇总）、`repeated_repeat_metrics.csv`（每次重复指标与排名）、`repeated_fold_metrics.csv`、`repeated_oof_predictions.csv`（`repeat, row_id, outer_fold, model, y_true, y_prob, y_pred`）、`repeated_splits.csv`、`repeated_best_params.csv`、`repeated_rank_counts.csv`（正式模型内名次）、`repeated_rank_counts_all_descriptive.csv`（全部模型名次，描述）、`repeated_paired_differences.csv`、`repeated_warnings.json`（不保存模型） |
| `training_report.md` | 训练报告 |

## 7. 给组员：加载模型与预测（不含解释）

```python
import joblib
import pandas as pd

features = [f"X_{i}" for i in range(1, 47)]
df = pd.read_excel("aki.xlsx", sheet_name="Sheet1")
model = joblib.load("outputs/models/best_model.joblib")
positive_index = list(model.classes_).index(1)
prob = model.predict_proba(df[features])[:, positive_index]
pred = (prob >= 0.5).astype(int)          # 与训练时一致的固定阈值
```

样本外分析请使用外层折模型，并只在对应验证折上使用：

```python
splits = pd.read_csv("outputs/splits.csv")            # row_id 即 df 的行号（0 起始）
k = 1
fold_model = joblib.load(f"outputs/models/folds/GBDT_fold_{k}.joblib")
val_rows = splits.loc[splits.outer_fold == k, "row_id"].to_numpy()
X_val = df.loc[val_rows, features]                     # 这些样本未参与该折模型的拟合
X_train = df.loc[splits.outer_fold != k, features]     # 该折模型的训练样本
```

**注意事项**

- **输入**：传入包含 `X_1`…`X_46` 列名的 `pandas.DataFrame`（原始取值）。Pipeline 内已有预处理，**不要再对输入做标准化**。
- **Pipeline 步骤名**：`model.named_steps["preprocess"]`（`ColumnTransformer`）→ `model.named_steps["model"]`（分类器）。
  - `preprocess` 内：`"binary"` 转换器作用于 `X_1`–`X_26`（众数填补，保持 0/1）；`"numeric"` 转换器作用于 `X_27`–`X_46`（`imputer` 中位数填补；LR / ElasticNet_LR / SVM / LDA / KNN 另有 `scaler` = `StandardScaler`）。
  - 转换后特征顺序与原始顺序相同：`X_1, …, X_46`（`model.named_steps["preprocess"].get_feature_names_out()` 可获取）。对 LR / ElasticNet_LR / SVM / LDA / KNN，内部估计器看到的 `X_27`–`X_46` 是标准化后的值。
  - 只需转换后的矩阵时：`model.named_steps["preprocess"].transform(df[features])`。
- 正类概率列用 `list(model.classes_).index(1)` 定位（所有模型 `classes_ = [0, 1]`）。SVM 概率来自其训练数据内部的 Platt 缩放（`probability=True`），本项目所有 `y_pred` 均由 `predict_proba ≥ 0.5` 得到，而非 `model.predict()`。
- **全量模型对 256 个训练样本的输出是样本内结果，不是 OOF 预测**；需要样本外预测时用 `oof_predictions.csv` 或外层折模型。
- 各模型的最佳参数随折变化（见 `best_params.json`），全量模型参数可能与任何一折都不同。
- joblib 文件加载时会执行代码：只加载本项目生成的可信文件，不要加载来源不明的 joblib。加载需要相同的主版本依赖（见 `requirements.txt`）。

## 8. 限制

- 仅内部验证（主实验 5×3 嵌套 CV + 10 次重复），无外部验证；候选最佳模型由主实验外层结果选出，存在选择偏差。重复 CV 使用同一批 256 个样本，重复间 SD 不能替代置信区间或外部验证。LDA、KNN、ExtraTrees 是看到结果后事后加入的，只作对照描述。
- 无患者标识与数据字典：只能样本级分层划分，无法排除同患者跨折或结局后变量泄漏；若后续获得相关信息，应重新检查并考虑分组/时间划分。
- 样本量小（每个外层验证折约 16–17 个正类），指标折间波动大；校准图每模型仅 5 个分箱。
- 本仓库按项目负责人的决定包含原始数据 `aki.xlsx`（匿名特征 `X_1`–`X_46`，无患者标识）、逐行预测（`oof_predictions.csv`、`splits.csv`、`repeated_cv/repeated_oof_predictions.csv` 等）和全部模型文件，方便组员无需重新训练即可使用；任务说明 `TASK.md` 不在仓库中。joblib 文件只应从本仓库这类可信来源加载。
