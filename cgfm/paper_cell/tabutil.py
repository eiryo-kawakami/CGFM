"""Tiny helper: write a DataFrame as CSV and as a simple booktabs LaTeX table."""
import os


def _esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("±", r"$\pm$"), ("–", "--"), ("−", "$-$"), ("≥", r"$\geq$"), ("≤", r"$\leq$")):
        s = s.replace(a, b)
    return s


def write(df, path, caption="", label=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path + ".csv", index=False)
    cols = list(df.columns)
    lines = [r"\begin{table}[ht]", r"\centering", r"\small"]
    if caption:
        lines.append(r"\caption{" + _esc(caption) + "}")
    if label:
        lines.append(r"\label{" + label + "}")
    lines += [r"\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}", r"\toprule",
              " & ".join(_esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_esc(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path + ".tex", "w") as f:
        f.write("\n".join(lines) + "\n")
