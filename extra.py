# Three checks: clinic-only inputs, stability of scores, performance by sex
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, cross_val_predict
from model import *

BASIC = "age sex cp trestbps chol fbs restecg".split()   # history, blood pressure, blood test, resting ECG
df = load_data()
Xtr, Xte, ytr, yte = split(df)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=1)
acc = {}
for name, m in build_models().items():
    for label, cols in (("all 13", list(Xtr.columns)), ("basic 7", BASIC)):
        r = cross_validate(m, Xtr[cols], ytr, cv=cv, scoring=SCORES)
        print(name, label, {s: (round(r["test_"+s].mean(), 3), round(r["test_"+s].std(), 3)) for s in SCORES})
        if label == "all 13": acc[name] = r["test_accuracy"]
plt.boxplot(list(acc.values()), tick_labels=list(acc)); plt.ylabel("Accuracy over 100 folds")
plt.tight_layout(); plt.savefig("stability.png", dpi=150)

X, y = df.drop(columns="target"), df.target
pred = cross_val_predict(build_models()["Logistic Regression"], X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
for code, label in ((1, "men"), (0, "women")):
    t, p = y[df.sex == code], pred[df.sex == code]
    print(label, "disease", int(t.sum()), "caught", int(((t == 1) & (p == 1)).sum()), "healthy", int((t == 0).sum()), "false alarms", int(((t == 0) & (p == 1)).sum()))
