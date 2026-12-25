import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from model import *

# Runs the whole experiment and saves the figures
def save(name):
    plt.tight_layout(); plt.savefig(name + ".png", dpi=150); plt.close()

# Exploratory analysis
df = load_data()
print(df.isnull().sum())
df.target.value_counts().sort_index().plot.bar(rot=0)
plt.xticks([0, 1], ["No disease", "Disease"]); plt.xlabel(""); plt.ylabel("Patients"); save("balance")
plt.figure(figsize=(9, 7)); c = df.corr()
plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(14), c.columns, rotation=90); plt.yticks(range(14), c.columns); save("heatmap")

# Cross-validation, then test set evaluation
Xtr, Xte, ytr, yte = split(df)
models = build_models()
cv = cross_val(models, Xtr, ytr); print("CV\n", cv.round(3))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
test = {}
for ax, (n, m) in zip(axes, models.items()):
    pred = m.fit(Xtr, ytr).predict(Xte)
    test[n] = metrics(yte, pred)
    ConfusionMatrixDisplay(confusion_matrix(yte, pred)).plot(ax=ax, colorbar=False)
    ax.set_title(n)
save("confusion")
print("TEST\n", pd.DataFrame(test, index=SCORES).T.round(3))

# Feature importance and threshold study
imp = pd.Series(models["Random Forest"][-1].feature_importances_, index=Xtr.columns).sort_values()
imp.plot.barh(); save("importance"); print(imp.round(3))
print("female/male", df.sex.value_counts().to_dict())
for t in (0.3, 0.4, 0.5):
    p = models["Logistic Regression"].predict_proba(Xte)[:, 1] >= t
    print(t, confusion_matrix(yte, p).ravel(), [round(v, 3) for v in metrics(yte, p)])
