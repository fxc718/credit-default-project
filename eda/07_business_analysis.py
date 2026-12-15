# -*- coding: utf-8 -*-
# 信贷风控项目：业务口径分析（测试集模拟审批）
# 读取 03 产出的测试集 WOE 数据与 04 保存的模型，按各模型最优阈值（KS 最大）模拟审批：
#   通过率 / 拒绝率、通过客户坏账率、拒绝客户坏账率、坏样本拦截率、TOP20% 高风险段捕获率
# 输出：output/business_metrics.csv，供 README 与面试口径引用
# 注意：这是测试集上的离线模拟，不等同于真实线上业务效果
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

TARGET = "SeriousDlqin2yrs"


def calc_ks(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return max(tpr - fpr)


def best_threshold(y_true, y_prob):
    """与 05_model_evaluate.py 相同口径：KS 最大处对应的阈值。"""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    idx = int(np.argmax(tpr - fpr))
    return thresholds[idx]


def business_metrics(name, y, prob, thr):
    total_bad = int(y.sum())
    reject = prob >= thr
    passed = ~reject
    return {
        "model": name,
        "threshold": round(float(thr), 4),
        "approval_rate": passed.mean(),
        "reject_rate": reject.mean(),
        "base_bad_rate": y.mean(),
        "bad_rate_passed": y[passed].mean() if passed.sum() else np.nan,
        "bad_rate_rejected": y[reject].mean() if reject.sum() else np.nan,
        "bad_capture_rate": y[reject].sum() / max(total_bad, 1),
        "top20_capture_rate": y[prob >= np.percentile(prob, 80)].sum() / max(total_bad, 1),
        "top10_capture_rate": y[prob >= np.percentile(prob, 90)].sum() / max(total_bad, 1),
    }


if __name__ == "__main__":
    os.makedirs("../output", exist_ok=True)
    print("正在读取测试集与模型...")
    test_df = pd.read_csv("../data/test_woe.csv")
    features = joblib.load("../models/feature_columns.pkl")
    y = test_df[TARGET].values
    X = test_df[features]

    models = {
        "逻辑回归": joblib.load("../models/lr_model.pkl"),
        "XGBoost": joblib.load("../models/xgb_model.pkl"),
    }

    rows = []
    for name, model in models.items():
        prob = model.predict_proba(X)[:, 1]
        thr = best_threshold(y, prob)
        r = business_metrics(name, y, prob, thr)
        r["auc"] = roc_auc_score(y, prob)
        r["ks"] = calc_ks(y, prob)
        rows.append(r)

    df = pd.DataFrame(rows)
    # 百分比展示列
    pct_cols = ["approval_rate", "reject_rate", "base_bad_rate", "bad_rate_passed",
                "bad_rate_rejected", "bad_capture_rate", "top20_capture_rate", "top10_capture_rate"]
    show = df.copy()
    for c in pct_cols:
        show[c] = (show[c] * 100).round(2).astype(str) + "%"
    print("\n===== 业务口径（测试集模拟审批，阈值=KS 最大处）=====")
    print(show.to_string(index=False))

    out_path = "../output/business_metrics.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("\n业务指标已保存到:", out_path)
    print("说明：通过 = 预测分数 < 阈值；坏样本拦截率 = 被拒客户中的真实坏样本 / 全部真实坏样本；"
          "通过客户坏账率 = 放行客户中的真实违约率；这是离线模拟，不等同于线上效果。")
