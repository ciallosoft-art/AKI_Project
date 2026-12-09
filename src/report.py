"""Generate training_report.md from the actual run outputs (no hard-coded scores)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .evaluate import METRIC_LABELS, METRICS


def _ms(row, met, d=3):
    return f"{row[f'{met}_cv_mean']:.{d}f} ± {row[f'{met}_cv_std']:.{d}f}"


def _table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join([" --- "] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


ROLE_CN = {"formal": "正式", "supplementary": "补充（事后）", "baseline": "基线"}


def _nm(r) -> str:
    return r.model + ("（补充）" if r.role == "supplementary" else "")


def write_report(out: Path, summary, cfg, comp, fold_metrics, paired, best, best_params, warn, meta,
                 repeated=None):
    smoke = cfg["mode"] == "smoke"
    formal = comp[comp.role == "formal"].copy()
    dummy = comp[comp.model == "Dummy"]
    L = []
    title = "AKI 二分类模型训练与性能评估报告"
    L.append(f"# {title}" + ("（SMOKE TEST —— 非正式结果）" if smoke else ""))
    L.append("")
    if smoke:
        L.append("> **本目录为冒烟测试输出：树模型搜索空间被缩减，仅用于检查流程，不得作为实验结果引用。**\n")
    L.append(f"- 运行时间：{cfg['started']}，耗时 {cfg['elapsed_seconds']} 秒；模式：`{cfg['mode']}`；随机种子：{cfg['seed']}")
    L.append(f"- 数据：`{cfg['data']['path']}`（{cfg['data']['sheet']}），SHA256 `{cfg['data']['sha256_before']}`；"
             f"运行前后一致：{'是' if cfg['data']['unchanged'] else '否'}")
    v = cfg["package_versions"]
    L.append("- 环境：Python " + v["python"] + "；" + "，".join(f"{k} {v[k]}" for k in
             ["scikit-learn", "xgboost", "numpy", "pandas", "scipy", "matplotlib", "joblib"] if v.get(k)))
    L.append(f"- 本报告由 `src/report.py` 根据本次运行的真实输出自动生成，所有数值均来自 `{out.name}/` 下的 CSV/JSON。")
    L.append("")

    # ---------------------------------------------------------------- data
    L.append("## 1. 数据与任务")
    lc = summary["label_counts"]
    L.append(f"- 样本 {summary['n_rows']}，特征 46（`X_1`–`X_46`；二值 `X_1`–`X_26`，其他数值 `X_27`–`X_46`），"
             f"标签 `y`：0 = {lc.get('0')}，1 = {lc.get('1')}（正类比例 {summary['positive_rate']:.4f}）。")
    L.append(f"- 缺失值 {summary['n_missing_total']}，无穷值 {summary['n_infinite_values']}，完全重复行 "
             f"{summary['n_duplicate_rows_features_and_label']}，恒定特征 {len(summary['constant_features'])}；"
             f"二值列取值均为 {{0,1}}。与 TASK.md 记录{'一致' if summary['matches_expected'] else '存在差异：' + str(summary['differences_from_expected'])}。")
    L.append("- 以 `y=1` 为正类；模型输出 $\\hat p = P(y=1\\mid x)$，固定阈值 0.5。`row_id`（0 起始的数据行号）仅用于划分与交付，不参与训练。")
    L.append("- 数据字典未提供：特征的临床含义、采集时点以及样本是否来自不同患者均未知，因此只做样本级分层划分。")
    L.append("")

    # ---------------------------------------------------------------- design
    L.append("## 2. 实验设计")
    L.append("- **嵌套分层交叉验证**：外层 `StratifiedKFold(5, shuffle=True, random_state=42)`；"
             "内层在每个外层训练集上 `StratifiedKFold(3, shuffle=True, random_state=42+外层折号)`，同一外层折内所有模型共用相同内层划分。")
    L.append(f"- 外层验证折大小：{cfg['outer_cv']['fold_val_sizes']}；每个样本恰好一次出现在外层验证集，得到每个模型 256 条 OOF 预测。")
    L.append("- 不另设固定的独立测试集：每个外层折的验证集就是该折的“测试集”，它不参与该折的任何调参或拟合。各折划分明细：")
    L.append("")
    rows = []
    for fd in cfg["outer_cv"].get("fold_details", []):
        rows.append({"外层折": fd["outer_fold"],
                     "外层训练集 n（正类）": f"{fd['n_train']}（{fd['n_train_pos']}）",
                     "外层验证/测试集 n（正类）": f"{fd['n_val']}（{fd['n_val_pos']}）",
                     "内层 3 折：训练 n": " / ".join(map(str, fd["inner_train_sizes"])),
                     "内层 3 折：验证 n（正类）": " / ".join(f"{a}（{b}）" for a, b in
                                                    zip(fd["inner_val_sizes"], fd["inner_val_pos"]))})
    frd = cfg["inner_cv"].get("full_refit_details")
    if frd:
        rows.append({"外层折": "全量重训", "外层训练集 n（正类）": f"{frd['n_train']}（{frd['n_train_pos']}）",
                     "外层验证/测试集 n（正类）": "—（仅交付，不评估）",
                     "内层 3 折：训练 n": " / ".join(map(str, frd["inner_train_sizes"])),
                     "内层 3 折：验证 n（正类）": " / ".join(f"{a}（{b}）" for a, b in
                                                    zip(frd["inner_val_sizes"], frd["inner_val_pos"]))})
    if rows:
        L.append(_table(pd.DataFrame(rows)))
        L.append("")
        L.append("  每行样本所属的外层验证折见 `splits.csv`，内层划分见 `inner_splits.csv`。")
    L.append("- 内层调参指标：ROC AUC（由正类概率计算）；选出最佳参数后在完整外层训练集重拟合，再预测外层验证集。不做阈值调优，不用外层折做 early stopping。")
    L.append("- 预处理全部封装在 sklearn `Pipeline`（步骤名 `preprocess` → `model`）中，只在训练数据上拟合："
             "LR / ElasticNet_LR / SVM / LDA / KNN 对数值列做 `StandardScaler`，二值列保持 0/1；树模型不标准化；防御性众数/中位数填补器（本数据无缺失）。"
             "未使用 SMOTE、异常值删除或全量特征筛选。")
    L.append("- 搜索预算：")
    rows = []
    for m, c in cfg["models"].items():
        rows.append({"模型": m, "角色": ROLE_CN[c["role"]],
                     "搜索方式": {"none": "无", "grid": "GridSearchCV", "random": "RandomizedSearchCV"}[c["search"]],
                     "参数组合总数": c["grid_size"], "实际评估组合数": c["n_candidates_evaluated"],
                     "每个外层折内层拟合次数": c["inner_fits_per_outer_fold"]})
    L.append("")
    L.append(_table(pd.DataFrame(rows)))
    L.append("")
    L.append("  完整参数空间见 `run_config.json`；RandomizedSearchCV 使用固定 `random_state=42`，各外层折评估相同的候选组合。")
    sup_cfg = cfg.get("supplementary_models")
    if sup_cfg and sup_cfg["models"]:
        L.append("- **补充对照模型**（" + "、".join(f"`{m}`" for m in sup_cfg["models"]) + "）：在已看到 6 个预先规定模型的主实验和"
                 "重复 CV 结果之后才加入，属于**事后补充**。参数空间在首次运行前固定"
                 "（LDA：`solver='lsqr'`，shrinkage ∈ {auto, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9}；"
                 "KNN：n_neighbors ∈ {5, 9, 15, 21, 31} × weights ∈ {uniform, distance} × p ∈ {1, 2}；"
                 "ExtraTrees：与 RF 相同的参数空间，随机搜索 20 组）。评估流程与正式模型完全相同，"
                 "但**不参与候选最佳模型评选**；它们在全部模型中的名次仅作描述。")
    L.append("")

    # ---------------------------------------------------------------- results
    L.append("## 3. 性能结果")
    L.append("### 3.1 外层五折均值 ± 标准差（按预先规定的规则排序）")
    L.append("标准差为 5 个外层折之间的样本标准差（ddof=1），**不是置信区间**。阈值类指标均使用 0.5。")
    L.append("")
    rows = []
    for _, r in comp.iterrows():
        row = {"排名（正式模型）": "—" if pd.isna(r.rank_by_rule) else int(r.rank_by_rule), "模型": _nm(r),
               **{METRIC_LABELS[m]: _ms(r, m) for m in METRICS}}
        if "rank_all_non_baseline_descriptive" in comp and comp.role.eq("supplementary").any():
            v = r.rank_all_non_baseline_descriptive
            row["全部模型中名次（描述）"] = "—" if pd.isna(v) else int(v)
        rows.append(row)
    L.append(_table(pd.DataFrame(rows)))
    L.append("")
    L.append("### 3.2 合并 OOF 预测（256 条）上的指标")
    L.append("合并 OOF 指标在全部 256 条样本外预测上一次性计算，与五折均值属于不同统计口径，二者不必相等。")
    L.append("")
    rows = []
    for _, r in comp.iterrows():
        rows.append({"模型": _nm(r), **{METRIC_LABELS[m]: f"{r[f'{m}_oof']:.3f}" for m in METRICS},
                     "TN": int(r.oof_tn), "FP": int(r.oof_fp), "FN": int(r.oof_fn), "TP": int(r.oof_tp)})
    L.append(_table(pd.DataFrame(rows)))
    L.append("")
    L.append("AUPRC 采用 `average_precision_score`（Average Precision，阶梯求和，不插值）。"
             f"参考值：随机 AUROC = 0.5；正类比例（随机分类器的期望 AP）= {summary['positive_rate']:.4f}；"
             f"多数类准确率 = {summary['majority_class_accuracy']:.4f}。")
    L.append("")

    # ---------------------------------------------------------------- selection
    L.append("## 4. 候选最佳模型")
    L.append("- 预先规定的规则（运行前确定）：在 6 个正式模型中（排除 Dummy 和事后补充模型）按外层五折平均 AUROC 从高到低排序；"
             "并列时比较平均 AP（高者优先），再比较平均 Brier Score（低者优先）。")
    if best is not None:
        b = comp.set_index("model").loc[best]
        L.append(f"- **内部验证下的候选最佳模型：`{best}`**（外层五折 AUROC {_ms(b, 'auroc')}，AP {_ms(b, 'ap')}，"
                 f"Brier {_ms(b, 'brier')}；OOF AUROC {b.auroc_oof:.3f}）。")
        L.append("- 该模型由同一组外层结果选出，存在选择偏差；其分数不能视为独立测试集结果。")
        ranked = formal.sort_values("rank_by_rule")
        if len(ranked) > 1:
            second = ranked.iloc[1]
            gap = b.auroc_cv_mean - second.auroc_cv_mean
            L.append(f"- 与第 2 名 `{second.model}` 的平均 AUROC 差为 {gap:.3f}，"
                     f"{'小于' if gap < b.auroc_cv_std else '不小于'}领先模型自身的折间标准差（{b.auroc_cv_std:.3f}）。")
            spread = ranked.auroc_cv_mean.max() - ranked.auroc_cv_mean.min()
            L.append(f"- {len(ranked)} 个正式模型的平均 AUROC 范围为 {ranked.auroc_cv_mean.min():.3f}–{ranked.auroc_cv_mean.max():.3f}"
                     f"（极差 {spread:.3f}）；折间标准差范围 {ranked.auroc_cv_std.min():.3f}–{ranked.auroc_cv_std.max():.3f}。")
    L.append("")
    if len(paired):
        L.append("### 4.1 领先模型与正则化逻辑回归的配对差异（按外层折配对，仅作描述）")
        L.append("")
        rows = []
        for _, r in paired.iterrows():
            better = "更低更好" if r.metric == "brier" else "更高更好"
            rows.append({"对比": f"{r.leader} − {r.reference}", "指标": f"{METRIC_LABELS[r.metric]}（{better}）",
                         "均值差": f"{r.mean_paired_diff:+.3f}", "差值 SD": f"{r.sd_paired_diff:.3f}",
                         "各折差值": r.per_fold_diff.replace(";", ", "),
                         "领先模型更优的折数": f"{int(r.folds_leader_better)}/{int(r.n_folds)}",
                         "OOF 差": f"{r.oof_leader - r.oof_reference:+.3f}"})
        L.append(_table(pd.DataFrame(rows)))
        L.append("")
        L.append("仅 5 个外层折，未进行显著性检验；上述差异不能被解读为统计学显著的优势。")
        L.append("")
    elif best in ("LR", "ElasticNet_LR"):
        L.append("候选最佳模型本身即为正则化逻辑回归。")
        L.append("")

    # ---------------------------------------------------------------- analysis
    L.append("## 5. 结果分析")
    if best is not None:
        ranked = formal.sort_values("rank_by_rule")
        L.append(f"- 排名（外层平均 AUROC）：" + " > ".join(f"`{m}` ({a:.3f})" for m, a in
                                                       zip(ranked.model, ranked.auroc_cv_mean)) + "。")
        sup = comp[comp.role == "supplementary"]
        if len(sup):
            nb = comp[comp.role != "baseline"].sort_values("rank_all_non_baseline_descriptive")
            L.append("- 补充对照模型（事后）：" + "；".join(
                f"`{r.model}` AUROC {_ms(r, 'auroc')}、AP {r.ap_cv_mean:.3f}、Brier {r.brier_cv_mean:.3f}，"
                f"在全部 {len(nb)} 个模型中名次 {int(r.rank_all_non_baseline_descriptive)}"
                for _, r in sup.iterrows()) + "。")
            b = comp.set_index("model").loc[best]
            better = sup[sup.auroc_cv_mean > b.auroc_cv_mean]
            if len(better):
                L.append("- 有补充模型的平均 AUROC 高于候选最佳模型：" + "、".join(
                    f"`{m}`（{a:.3f} vs {b.auroc_cv_mean:.3f}）" for m, a in zip(better.model, better.auroc_cv_mean))
                    + "。由于它们是事后加入的，按预先规定的规则仍不作为候选最佳模型，以免引入额外的选择偏差。")
            else:
                L.append(f"- 没有补充模型的平均 AUROC 超过候选最佳模型 `{best}`（{b.auroc_cv_mean:.3f}）。")
        if len(dummy):
            d = dummy.iloc[0]
            L.append(f"- 所有正式模型的平均 AUROC 均{'高于' if (ranked.auroc_cv_mean > d.auroc_cv_mean).all() else '不全高于'} "
                     f"Dummy 基线（{d.auroc_cv_mean:.3f}）；Dummy 的 Brier = {d.brier_oof:.3f}（OOF），"
                     f"Brier 低于该值的正式模型：" +
                     (", ".join(f"`{m}`" for m in ranked[ranked.brier_oof < d.brier_oof].model) or "无") + "。")
            if abs(d.auroc_oof - 0.5) > 1e-9:
                L.append(f"- Dummy 的合并 OOF AUROC 为 {d.auroc_oof:.3f}（各折内为 0.5）：每折输出该折训练集的先验概率常数，"
                         "各折先验略有差异，合并后排序不再完全随机；这是合并 OOF 口径的已知现象，不代表 Dummy 具有区分能力。")
        rec = ranked.set_index("model")
        L.append(f"- 固定阈值 0.5 下 OOF 灵敏度范围 {rec.recall_oof.min():.3f}（`{rec.recall_oof.idxmin()}`）–"
                 f"{rec.recall_oof.max():.3f}（`{rec.recall_oof.idxmax()}`），特异度范围 {rec.specificity_oof.min():.3f}"
                 f"（`{rec.specificity_oof.idxmin()}`）–{rec.specificity_oof.max():.3f}（`{rec.specificity_oof.idxmax()}`）。"
                 "阈值类指标受 0.5 阈值与 class_weight 选择影响较大，本阶段不做阈值调优。")
        nb_models = list(ranked.model) + list(comp[comp.role == "supplementary"].model)
        cw = []
        for m in nb_models:
            folds = best_params[m]["outer_folds"]
            vals = [f["params"].get("model__class_weight", "n/a") for f in folds.values()]
            if any(v != "n/a" for v in vals):
                cw.append(f"`{m}`: " + ", ".join(str(v) for v in vals))
        if cw:
            L.append("- 各外层折选中的 class_weight（折 1–5）：" + "；".join(cw) + "。使用 balanced 加权会抬高正类概率，"
                     "可能提高灵敏度并恶化校准，因此同时报告 Brier Score。")
        unstable = []
        for m in nb_models:
            ps = [str(sorted(f["params"].items())) for f in best_params[m]["outer_folds"].values()]
            unstable.append(f"`{m}` {len(set(ps))}/5")
        L.append("- 各模型在 5 个外层折中选出的不同参数组合数：" + "，".join(unstable) +
                 "。不同折选出不同参数说明小样本下调参结果存在波动，这正是嵌套交叉验证需要评估的不确定性。")
    zd = warn["metric_zero_division_events"]
    if zd:
        L.append("- 零除事件（按规则记为 0）：" + "；".join(f"{e['model']} 折 {e['outer_fold']}: {e['zero_division']}" for e in zd) + "。")
    nconv = warn["n_convergence_warnings"]
    L.append(f"- 拟合期间 ConvergenceWarning 总数：{nconv}（详见 `warnings_and_diagnostics.json`）。")
    L.append("")

    # ---------------------------------------------------------------- limitations
    # ---------------------------------------------------------------- repeated nested CV
    if repeated is not None:
        R = repeated["n_repeats"]
        sm = repeated["summary"]
        L.append(f"## 6. 补充：重复嵌套交叉验证（{R} 次）")
        L.append(f"- 目的：检查性能估计和模型排名对“随机划分方式”的敏感程度。每次重复用 `repeat_seed = 42 + 1000 × r`"
                 f"（r = 0…{R - 1}，即 {', '.join(map(str, repeated['seeds']))}）代替主实验的种子，"
                 "完整重跑同一套 5 外层 × 3 内层嵌套 CV（外层划分、内层划分、随机搜索采样、估计器种子均随之改变）；"
                 "重复 0 即主实验本身（直接复用）。")
        L.append("- 统计口径：每次重复内部先计算五折均值和合并 OOF 指标，再在重复之间汇总均值、SD（ddof=1）和范围。"
                 f"不把 {R}×256 条预测当作独立患者合并，不据此构造置信区间。"
                 "重复间 SD 只反映同一批 256 个样本在不同划分下的波动，会低估真实的抽样不确定性。")
        L.append("- 候选最佳模型仍按预先规定的规则由主实验确定，重复 CV 只用于描述稳定性，不重新选模。")
        L.append("")
        rows = []
        for _, r in sm.iterrows():
            is_f = r.role == "formal"
            has_sup = sm.role.eq("supplementary").any()
            row = {
                "模型": _nm(r) + ("（候选最佳）" if r.is_primary_candidate_best else ""),
                "AUROC 重复均值 ± 重复间 SD": f"{r.auroc_repeat_mean:.3f} ± {r.auroc_repeat_sd:.3f}",
                "AUROC 范围": f"{r.auroc_repeat_min:.3f}–{r.auroc_repeat_max:.3f}",
                "主实验 AUROC": f"{r.auroc_primary_cv_mean:.3f}",
                "AP 重复均值 ± SD": f"{r.ap_repeat_mean:.3f} ± {r.ap_repeat_sd:.3f}",
                "Brier 重复均值 ± SD": f"{r.brier_repeat_mean:.3f} ± {r.brier_repeat_sd:.3f}",
                "合并 OOF AUROC 重复均值": f"{r.auroc_oof_repeat_mean:.3f}",
                "平均排名（正式模型内）": f"{r.mean_rank:.1f}" if is_f else "—",
                f"排第 1 次数（正式模型内，/{R}）": int(r.n_rank_1) if is_f else "—",
            }
            if has_sup:
                nbm = r.role != "baseline"
                row["平均排名（全部模型，描述）"] = f"{r.mean_rank_all_descriptive:.1f}" if nbm else "—"
                row[f"排第 1 次数（全部模型，描述）"] = int(r.n_rank_1_all_descriptive) if nbm else "—"
            rows.append(row)
        L.append(_table(pd.DataFrame(rows)))
        L.append("")
        L.append("表中“AUROC 重复均值”= 各次重复的外层五折平均 AUROC 再取平均；“重复间 SD”= 这些重复级均值之间的标准差。"
                 "完整指标见 `repeated_cv/repeated_summary.csv`。")
        L.append("")
        rc = repeated["rank_counts"]
        L.append("6 个预先规定模型在每次重复中的排名次数（行 = 模型，列 = 名次；补充模型不参与此排名）：")
        L.append("")
        rct = rc.reset_index()
        rct.columns = ["模型"] + [f"第 {c.split('_')[1]} 名" for c in rc.columns]
        L.append(_table(rct))
        L.append("")
        f = sm[sm.role == "formal"]
        if best is not None and best in f.model.values:
            b = f.set_index("model").loc[best]
            top = f.sort_values("order_by_repeat_mean_auroc").iloc[0]
            L.append(f"- 主实验候选最佳模型 `{best}` 在 {R} 次重复中排第 1 名 {int(b.n_rank_1)} 次，平均排名 {b.mean_rank:.1f}；"
                     f"按重复均值 AUROC 排序时位列第 {int(b.order_by_repeat_mean_auroc)}"
                     + ("。" if top.model == best else f"（重复均值最高的是 `{top.model}`，{top.auroc_repeat_mean:.3f}）。"))
            spread = f.auroc_repeat_mean.max() - f.auroc_repeat_mean.min()
            L.append(f"- 正式模型的重复均值 AUROC 范围 {f.auroc_repeat_mean.min():.3f}–{f.auroc_repeat_mean.max():.3f}（极差 {spread:.3f}）；"
                     f"重复间 SD 为 {f.auroc_repeat_sd.min():.3f}–{f.auroc_repeat_sd.max():.3f}，"
                     f"而单次重复内的五折 SD 平均为 {f.auroc_mean_within_repeat_fold_sd.min():.3f}–{f.auroc_mean_within_repeat_fold_sd.max():.3f}。")
            fo = f.sort_values("order_by_repeat_mean_auroc")
            top3 = fo.head(3)
            L.append("- 按重复均值 AUROC 的前三名：" + "，".join(f"`{m}` {v:.4f}" for m, v in
                     zip(top3.model, top3.auroc_repeat_mean)) +
                     f"（相差 {top3.auroc_repeat_mean.max() - top3.auroc_repeat_mean.min():.4f}，"
                     f"远小于重复间 SD 与折间 SD，可视为表现相当）。")
            rm_ = repeated["repeat_metrics"]
            top_rows = rm_[(rm_.role == "formal") & (rm_.rank_in_repeat <= 3)]
            sets = top_rows.groupby("repeat")["model"].agg(lambda x: tuple(sorted(x)))
            common = sets.value_counts()
            L.append(f"- 在 {int(common.iloc[0])}/{R} 次重复中，前三名都由 " + "、".join(f"`{m}`" for m in common.index[0]) +
                     " 组成（内部顺序随划分变化）。")
            n_lead = int(b.n_rank_1)
            if n_lead == R:
                L.append(f"- `{best}` 在全部 {R} 次重复中都排第 1：其领先位置不依赖某一次特定划分。但与其他模型的差距仍小，"
                         "且这仍是同一数据集上的内部验证，不代表外部数据上同样领先。")
            elif n_lead >= R / 2:
                L.append(f"- `{best}` 在多数重复中排第 1，但并非每次都是；排名靠前的模型之间差距较小，排序会随划分变化。")
            else:
                L.append(f"- `{best}` 在不到一半的重复中排第 1：主实验中的领先地位对划分方式敏感，"
                         "不应把它视为稳定优于其他模型。")
        sups = sm[sm.role == "supplementary"]
        if len(sups):
            nb_ = sm[sm.role != "baseline"].sort_values("order_all_by_repeat_mean_auroc_descriptive")
            L.append("- 补充模型（事后）在重复 CV 中：" + "；".join(
                f"`{r.model}` AUROC {r.auroc_repeat_mean:.3f} ± {r.auroc_repeat_sd:.3f}，全部 {len(nb_)} 个模型中"
                f"平均名次 {r.mean_rank_all_descriptive:.1f}，排第 1 {int(r.n_rank_1_all_descriptive)}/{R} 次"
                for r in sups.itertuples()) + "。")
            L.append("- 全部模型按重复均值 AUROC（描述）：" + " > ".join(
                f"`{r.model}` {r.auroc_repeat_mean:.3f}" for r in nb_.itertuples()) + "。")
        pr = repeated["paired"]
        if len(pr):
            L.append("")
            L.append("候选最佳模型与正则化逻辑回归的重复级配对差异（每次重复的五折均值之差；仅描述，不做显著性检验）：")
            L.append("")
            rows = []
            for _, r in pr[pr.scope == "repeat-level 5-fold mean"].iterrows():
                better = "更低更好" if r.metric == "brier" else "更高更好"
                rows.append({"对比": f"{r.leader} − {r.reference}", "指标": f"{METRIC_LABELS[r.metric]}（{better}）",
                             "均值差": f"{r.mean_diff:+.3f}", "重复间 SD": f"{r.sd_diff_across_repeats:.3f}",
                             "范围": f"{r.min_diff:+.4f} 至 {r.max_diff:+.4f}",
                             "领先模型更优的重复数": f"{int(r.n_repeats_leader_better)}/{int(r.n_repeats)}"})
            L.append(_table(pd.DataFrame(rows)))
        w = repeated["warnings"]
        L.append("")
        L.append(f"- 重复 CV 拟合期间 ConvergenceWarning 总数：{w['n_convergence_warnings']}"
                 f"（详见 `repeated_cv/repeated_warnings.json`）。图：`figures/repeated_cv_auroc.png`。")
        L.append("")
        sec = 7
    else:
        sec = 6

    L.append(f"## {sec}. 限制")
    L.append("- 仅为课程作业数据集上的**内部验证**，未做外部验证；不能宣称已实现临床可用的 AKI 预测。")
    L.append("- 无数据字典与患者标识：无法排除同一患者跨折、结局后变量或标签泄漏；特征仅以 `X_i` 匿名名称使用。"
             "若后续提供患者 ID、采集时点或数据字典，需要重新检查并可能改为分组或时间划分。")
    L.append("- 样本量小（256，正类 82），每个外层验证折仅约 16–17 个正类，折间波动较大；五折标准差不是置信区间。")
    L.append("- 候选最佳模型由同一外层结果选出，存在选择偏差；模型间的小幅均值差异不代表显著优势。")
    if comp.role.eq("supplementary").any():
        L.append("- LDA、KNN、ExtraTrees 是在看到主要结果后事后加入的补充模型；比较的模型越多，“最好”模型的分数越容易偏乐观，"
                 "因此它们只作为对照描述，不参与候选最佳模型评选。")
    if repeated is None:
        L.append("- 只进行一次 5×3 嵌套 CV（未做重复嵌套 CV），结果对划分随机性仍有一定依赖。")
    else:
        L.append(f"- 重复嵌套 CV（{repeated['n_repeats']} 次）仍使用同一批 256 个样本：重复间 SD 只反映划分波动，不能替代外部验证或置信区间。")
    L.append("- 校准图每模型仅 5 个分位数分箱（约 51 例/箱），估计噪声大；未拟合校准模型。")
    L.append("- 全量重训模型仅用于交付，对训练样本的输出不是 OOF 预测，不能用于估计泛化性能。")
    L.append("- 本阶段未做 SHAP、LIME、特征重要性或医学解释（由其他组员负责）。")
    L.append("")

    # ---------------------------------------------------------------- reproduce & deliverables
    L.append(f"## {sec + 1}. 复现命令")
    L.append("```bash")
    L.append("conda create -n aki-ml python=3.11 -y && conda activate aki-ml")
    L.append("python -m pip install -r requirements.txt")
    L.append("python -m src.train --data aki.xlsx --output outputs --seed 42")
    L.append("python -m pytest tests -q")
    L.append("```")
    L.append("所有随机过程（外层/内层划分、RandomizedSearchCV 采样、各估计器）均使用固定种子；结果不依赖 `--n-jobs`。")
    L.append("默认命令同时运行 10 次重复嵌套 CV（`--n-repeats 10`）；`--n-repeats 0` 只运行主实验。")
    L.append("")
    L.append(f"## {sec + 2}. 交付文件")
    files = [
        ("data_summary.json", "数据规模、字段、缺失、重复、标签分布与校验结果"),
        ("run_config.json", "随机种子、折数、参数空间、搜索预算、数据 SHA256、评估与选模规则"),
        ("environment.txt", "Python 与依赖实际版本（含 pip freeze）"),
        ("splits.csv", "`row_id, outer_fold`（外层验证折编号）"),
        ("inner_splits.csv", "各外层折及全量重训的内层划分（`stage, outer_fold, row_id, inner_fold`）"),
        ("fold_metrics.csv", "每模型每外层折的全部指标与 TN/FP/FN/TP"),
        ("model_comparison.csv", "`*_cv_mean`/`*_cv_std` = 五折均值/标准差；`*_oof` = 合并 OOF 指标；排名与候选最佳标记"),
        ("leader_vs_regularized_lr.csv", "领先模型与 LR / ElasticNet_LR 的按折配对差异"),
        ("oof_predictions.csv", "`row_id, outer_fold, model, y_true, y_prob, y_pred`（每模型 256 行）"),
        ("best_params.json", "每模型每外层折最佳参数及全量重训参数（Pipeline 参数名）"),
        ("inner_cv_results.csv", "所有内层搜索候选参数的内层平均 AUROC"),
        ("model_metadata.json", "特征顺序、正类、模型类、Pipeline 步骤、保存路径、阈值、候选最佳模型、重载校验"),
        ("warnings_and_diagnostics.json", "拟合警告、零除事件、收敛与概率方向诊断"),
        ("models/<model>.joblib", "全量数据调参重训的完整 Pipeline（仅交付用）"),
        ("models/folds/<model>_fold_<k>.joblib", "外层第 k 折训练集拟合的 Pipeline（用于 outer_fold == k 的样本外分析）"),
        ("models/best_model.joblib", f"候选最佳模型（`{best}`）全量 Pipeline 的副本"),
        ("figures/", "roc_curves / pr_curves / model_comparison / confusion_matrix_best / calibration_curves"
                     + (" / repeated_cv_auroc" if repeated is not None else "") + "（PNG 300 DPI + PDF）"),
        *([("repeated_cv/repeated_summary.csv", "重复 CV 跨重复汇总（均值、SD、范围、平均排名、排第 1 次数）"),
           ("repeated_cv/repeated_repeat_metrics.csv", "每次重复 × 每模型：五折均值/SD 与合并 OOF 指标、重复内排名"),
           ("repeated_cv/repeated_fold_metrics.csv", "每次重复 × 每模型 × 每外层折的全部指标"),
           ("repeated_cv/repeated_oof_predictions.csv", "`repeat, row_id, outer_fold, model, y_true, y_prob, y_pred`（每次重复每模型 256 行）"),
           ("repeated_cv/repeated_splits.csv", "`repeat, repeat_seed, row_id, outer_fold`"),
           ("repeated_cv/repeated_best_params.csv", "每次重复每折的最佳参数"),
           ("repeated_cv/repeated_rank_counts.csv", "6 个正式模型在各名次上的重复次数"),
           ("repeated_cv/repeated_rank_counts_all_descriptive.csv", "全部非基线模型（含补充模型）在各名次上的重复次数（描述）"),
           ("repeated_cv/repeated_paired_differences.csv", "候选最佳模型与 LR / ElasticNet_LR 的重复级配对差异"),
           ("repeated_cv/repeated_warnings.json", "重复 CV 拟合警告与零除事件")] if repeated is not None else []),
        ("train_log.txt", "运行日志"),
    ]
    L.append(_table(pd.DataFrame([{"文件（相对 outputs/）": f"`{f}`", "内容": c} for f, c in files])))
    L.append("")
    (out / "training_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
