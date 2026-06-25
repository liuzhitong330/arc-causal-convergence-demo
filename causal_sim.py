"""
Synthetic causal-inference mini-analysis for the Arc AD Initiative demo.

Simulates a factorial organoid perturbation screen under a known structural causal model (SCM)
with four exogenous perturbations -- genetic (G), immune (I), metabolic (M), and a non-AD
generic stressor control (S) -- and tests, via mediation analysis, whether each perturbation's
effect on a disease phenotype (DAM_score) is routed through a shared candidate convergence node
(mTORC1 activity) or bypasses it. This operationalizes the "specificity control" needed to
distinguish a genuine druggable convergence hub from a generic stress bottleneck.

True SCM (by construction):
  G (genetic: TREM2 R47H / APOE4 dosage)      -> SYK        -> mTORC1 -> DAM_score
  I (immune: TNF-alpha dosage)                -> NFkB       -> mTORC1 -> DAM_score
  M (metabolic: glucose-deprivation dosage)   -> AMPK        -> mTORC1 -> DAM_score
  S (non-AD generic stressor: heat shock)     -> ER_stress  ----------> DAM_score   (bypasses mTORC1)

G, I, M should show high mediation-through-mTORC1; S should show near-zero mediation through
mTORC1, despite also moving the phenotype -- demonstrating mTORC1 is a specific AD-relevant
convergence node, not a generic stress bottleneck.
"""

import json
import math
import os

import numpy as np

rng = np.random.default_rng(42)
N = 400

# ─── Simulate factorial perturbation dosages (0-1) ─────────────────────────
G = rng.uniform(0, 1, N)   # genetic risk dosage
I = rng.uniform(0, 1, N)   # immune perturbation dosage
M = rng.uniform(0, 1, N)   # metabolic perturbation dosage
S = rng.uniform(0, 1, N)   # non-AD generic stressor dosage

noise = lambda scale: rng.normal(0, scale, N)

# ─── True structural causal model ──────────────────────────────────────────
SYK       = -1.8 * G + noise(0.4)
NFkB      =  1.6 * I + noise(0.4)
AMPK      =  1.7 * M + noise(0.4)
ER_stress =  1.9 * S + noise(0.4)

mTORC1 = 0.9 * SYK + 0.7 * NFkB - 0.8 * AMPK + noise(0.5)
DAM_score = 0.95 * mTORC1 + 0.55 * ER_stress + noise(0.6)

# ─── Mediation analysis (product-of-coefficients / Baron-Kenny) ───────────
def ols(X, y):
    """Closed-form OLS with intercept. X: (n, p) array of predictors."""
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta  # beta[0] = intercept, beta[1:] = coefficients

predictors = np.column_stack([G, I, M, S])
names = ["G (genetic)", "I (immune)", "M (metabolic)", "S (generic stress)"]

# Total effect: DAM_score ~ G + I + M + S
beta_total = ols(predictors, DAM_score)[1:]

# Effect on mediator: mTORC1 ~ G + I + M + S
beta_mediator = ols(predictors, mTORC1)[1:]

# Direct effect controlling for mediator: DAM_score ~ G + I + M + S + mTORC1
predictors_med = np.column_stack([G, I, M, S, mTORC1])
beta_direct_full = ols(predictors_med, DAM_score)[1:]
beta_direct = beta_direct_full[:4]
beta_mediator_path = beta_direct_full[4]

mediation_table = []
for i, name in enumerate(names):
    total = beta_total[i]
    direct = beta_direct[i]
    indirect = beta_mediator[i] * beta_mediator_path
    pct_mediated = 100 * indirect / total if abs(total) > 1e-9 else 0.0
    mediation_table.append({
        "perturbation": name,
        "total_effect": round(float(total), 3),
        "direct_effect": round(float(direct), 3),
        "indirect_effect_via_mTORC1": round(float(indirect), 3),
        "pct_mediated_via_mTORC1": round(float(pct_mediated), 1),
    })

results = {
    "n_organoids": N,
    "mediation_table": mediation_table,
    "mTORC1_to_DAM_coefficient": round(float(beta_mediator_path), 3),
}

here = os.path.dirname(__file__)
with open(os.path.join(here, "causal_results.json"), "w") as f:
    json.dump(results, f, indent=2)

for row in mediation_table:
    print(f"{row['perturbation']:22s}  %mediated via mTORC1 = {row['pct_mediated_via_mTORC1']:5.1f}%")

# ─── SVG 1: causal graph diagram ───────────────────────────────────────────
W, H = 600, 420

def node(cx, cy, label, w=92, h=34, fill="#fff", stroke="#333", textcolor="#111", fontsize=12.5, bold=False):
    fw = "bold" if bold else "normal"
    return (f'<rect x="{cx-w/2:.0f}" y="{cy-h/2:.0f}" width="{w}" height="{h}" rx="6" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
            f'<text x="{cx:.0f}" y="{cy+4:.0f}" text-anchor="middle" font-size="{fontsize}" '
            f'font-weight="{fw}" fill="{textcolor}" font-family="system-ui,sans-serif">{label}</text>')

def arrow(x1, y1, x2, y2, color="#888", dashed=False):
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    return (f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" '
            f'stroke="{color}" stroke-width="1.6" marker-end="url(#arrow)"{dash}/>')

positions = {
    "G": (60, 35), "I": (220, 35), "M": (380, 35), "S": (540, 35),
    "SYK": (60, 130), "NFkB": (220, 130), "AMPK": (380, 130), "ER": (540, 130),
    "mTOR": (300, 240), "DAM": (300, 340),
}

nodes_svg = "".join([
    node(*positions["G"], "G — genetic", fill="#fdecec", stroke="rgb(170,35,35)"),
    node(*positions["I"], "I — immune", fill="#fdecec", stroke="rgb(170,35,35)"),
    node(*positions["M"], "M — metabolic", fill="#fdecec", stroke="rgb(170,35,35)"),
    node(*positions["S"], "S — generic stress", fill="#eef1f5", stroke="#888", w=120),
    node(*positions["SYK"], "SYK flux", fill="#fff", stroke="#555"),
    node(*positions["NFkB"], "NF-κB", fill="#fff", stroke="#555"),
    node(*positions["AMPK"], "AMPK", fill="#fff", stroke="#555"),
    node(*positions["ER"], "ER stress", fill="#fff", stroke="#888"),
    node(*positions["mTOR"], "mTORC1", w=130, h=44, fill="rgb(34,90,158)", stroke="rgb(34,90,158)", textcolor="#fff", fontsize=14, bold=True),
    node(*positions["DAM"], "DAM score", w=150, h=44, fill="#222", stroke="#222", textcolor="#fff", fontsize=14, bold=True),
])

edges_svg = "".join([
    arrow(positions["G"][0], positions["G"][1]+17, positions["SYK"][0], positions["SYK"][1]-17),
    arrow(positions["I"][0], positions["I"][1]+17, positions["NFkB"][0], positions["NFkB"][1]-17),
    arrow(positions["M"][0], positions["M"][1]+17, positions["AMPK"][0], positions["AMPK"][1]-17),
    arrow(positions["S"][0], positions["S"][1]+17, positions["ER"][0], positions["ER"][1]-17, color="#aaa"),
    arrow(positions["SYK"][0], positions["SYK"][1]+17, positions["mTOR"][0]-50, positions["mTOR"][1]-22, color="rgb(34,90,158)"),
    arrow(positions["NFkB"][0], positions["NFkB"][1]+17, positions["mTOR"][0]-15, positions["mTOR"][1]-22, color="rgb(34,90,158)"),
    arrow(positions["AMPK"][0], positions["AMPK"][1]+17, positions["mTOR"][0]+15, positions["mTOR"][1]-22, color="rgb(34,90,158)"),
    arrow(positions["ER"][0], positions["ER"][1]+17, positions["DAM"][0]+60, positions["DAM"][1]-22, color="#aaa", dashed=True),
    arrow(positions["mTOR"][0], positions["mTOR"][1]+22, positions["DAM"][0], positions["DAM"][1]-22, color="rgb(34,90,158)"),
])

causal_graph = f"""<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:{W}px;display:block;margin-top:.5rem">
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#888"/>
  </marker>
</defs>
{edges_svg}
{nodes_svg}
<text x="{positions['DAM'][0]:.0f}" y="{positions['DAM'][1]+36:.0f}" text-anchor="middle" font-size="11" fill="#666" font-family="system-ui,sans-serif">(phenotype)</text>
<text x="12" y="{H-16}" font-size="10.5" fill="#999" font-family="system-ui,sans-serif">Solid blue = routes through mTORC1 &#183; Dashed gray = bypasses mTORC1 (generic stress control)</text>
</svg>"""

with open(os.path.join(here, "causal_graph.svg"), "w") as f:
    f.write(causal_graph)

# ─── SVG 2: mediation bar chart ────────────────────────────────────────────
BW, BH = 560, 280
BL, BR, BT, BB = 150, 540, 20, 230

bar_h = (BB - BT - 3 * 14) / 4
colors = ["rgb(170,35,35)", "rgb(170,35,35)", "rgb(170,35,35)", "#888"]

bars_svg = ""
for i, row in enumerate(mediation_table):
    y = BT + i * (bar_h + 14)
    pct = max(0, min(100, row["pct_mediated_via_mTORC1"]))
    bw = (BR - BL) * pct / 100
    bars_svg += (
        f'<text x="{BL-8}" y="{y+bar_h*0.65:.0f}" text-anchor="end" font-size="12" '
        f'fill="#222" font-family="system-ui,sans-serif">{row["perturbation"]}</text>'
        f'<rect x="{BL}" y="{y:.0f}" width="{BR-BL}" height="{bar_h:.0f}" fill="#f0f0f0"/>'
        f'<rect x="{BL}" y="{y:.0f}" width="{bw:.1f}" height="{bar_h:.0f}" fill="{colors[i]}"/>'
        f'<text x="{BL+bw+6:.1f}" y="{y+bar_h*0.65:.0f}" font-size="12" font-weight="bold" '
        f'fill="#111" font-family="system-ui,sans-serif">{pct:.0f}%</text>'
    )

xticks = "".join(
    f'<line x1="{BL+(BR-BL)*v/100:.0f}" y1="{BB}" x2="{BL+(BR-BL)*v/100:.0f}" y2="{BB+4}" stroke="#bbb"/>'
    f'<text x="{BL+(BR-BL)*v/100:.0f}" y="{BB+16}" text-anchor="middle" font-size="10" fill="#999">{v}%</text>'
    for v in [0, 25, 50, 75, 100]
)

mediation_chart = f"""<svg viewBox="0 0 {BW} {BH}" width="{BW}" height="{BH}" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:{BW}px;display:block;margin-top:.5rem">
<line x1="{BL}" y1="{BT}" x2="{BL}" y2="{BB}" stroke="#bbb"/>
<line x1="{BL}" y1="{BB}" x2="{BR}" y2="{BB}" stroke="#bbb"/>
{xticks}
{bars_svg}
<text x="{BL+(BR-BL)//2}" y="{BH-12}" text-anchor="middle" font-size="12" fill="#555" font-family="system-ui,sans-serif">% of total effect on DAM score mediated through mTORC1</text>
</svg>"""

with open(os.path.join(here, "mediation_bars.svg"), "w") as f:
    f.write(mediation_chart)

print(f"\ncausal_graph.svg: {len(causal_graph):,} chars")
print(f"mediation_bars.svg: {len(mediation_chart):,} chars")
