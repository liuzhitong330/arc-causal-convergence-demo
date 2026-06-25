"""
Two experiments demonstrating AI-assisted scientific reasoning applied to Arc Institute's
Alzheimer's Disease Initiative's three stated platform pillars: scalable human tissue models,
diverse perturbations at scale, and causal inference for common-node / drug-target nomination.
Results are captured as structured dicts and printed as JSON for embedding in the website.
"""

import anthropic
import json
import os
import time

API_KEY = os.environ["ANTHROPIC_API_KEY"]
client = anthropic.Anthropic(api_key=API_KEY)

INITIATIVE_CONTEXT = """
Arc Institute's Alzheimer's Disease Initiative attacks Alzheimer's as a complex disease through
three integrated pillars (per Arc's public description):

1. Scalable human tissue models: 3D brain spheroids assembling neurons, microglia, and
   astrocytes with mature network activity, plus immuno-organoids with fully integrated,
   ramified (in vivo-like) microglia, designed for reproducible high-throughput screening.
2. Diverse perturbations at scale: systematic genetic, immune, and metabolic perturbations of
   these models, with perturbation choices guided by clues already present in patient data,
   reading out large volumes of molecular and functional data to find which risk-factor
   combinations produce convergent disease-relevant cell states.
3. Causal inference: building a comprehensive map of how genetic and environmental factors
   reroute cellular signaling in early AD; using causal inference to identify the key common
   nodes across these diverse inputs as the most promising drug-target candidates; then
   systematically testing whether nominated targets reverse disease phenotypes in the same
   model systems, with the explicit goal of advancing targets toward clinical trials.

Established AD biology relevant to this platform:
- AD risk factors span all three perturbation categories: genetic (APOE4, TREM2 R47H -- both
  impair microglial amyloid phagocytosis), immune (chronic neuroinflammation / TNF-alpha-NF-kB
  signaling), and metabolic (impaired glucose uptake / AMPK-mTOR signaling in aging brain).
- A central open question for a causal-inference platform like this one is whether genetically,
  immunologically, and metabolically distinct risk factors converge on a small number of shared
  intracellular nodes (e.g., a kinase, a transcriptional program, a metabolic checkpoint) that
  would make excellent broad-spectrum drug targets, or whether they act through largely
  independent parallel pathways that converge only at the level of the end phenotype.
- mTORC1 is a plausible candidate convergence node: it integrates growth-factor/immune signaling
  (via PI3K-AKT, downstream of receptors like TREM2/TYROBP and NF-kB-responsive genes) with
  metabolic state (via AMPK sensing of cellular energy charge), and mTORC1 activity is known to
  gate microglial phagocytic and inflammatory programs.
"""


def run_experiment_1():
    """
    Experiment 1: AI-assisted research gap identification across all three platform pillars.
    """
    print("Running Experiment 1: Research Gap Identification...", flush=True)
    start = time.time()

    prompt = f"""You are a computational systems biologist specializing in causal inference for drug target discovery. Below is a summary of Arc Institute's Alzheimer's Disease Initiative platform (scalable organoid models, diverse genetic/immune/metabolic perturbations at scale, and causal inference for common-node identification) plus relevant established AD biology.

{INITIATIVE_CONTEXT}

Task: Systematically identify the TOP 5 most tractable and highest-impact unexplored research gaps that follow directly from this three-pillar platform. For each gap:
1. State the gap precisely (one sentence)
2. Explain the biological/computational rationale (2-3 sentences)
3. Propose a specific, executable experiment that uses at least two of the three pillars (scalable models, diverse perturbations, causal inference)
4. Rate confidence that this is genuinely unexplored (High/Medium/Low) and briefly justify

Think step-by-step. Be specific, not vague. Prioritize gaps that test whether genetically, immunologically, and metabolically distinct risk factors causally converge on a small number of shared nodes versus acting independently -- since that distinction directly determines drug-target value."""

    response = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed = time.time() - start

    return {
        "name": "Experiment 1",
        "title": "AI-Assisted Research Gap Identification",
        "elapsed_seconds": round(elapsed, 1),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "output": response.content[0].text,
    }


def run_experiment_2():
    """
    Experiment 2: Iterative hypothesis refinement (3-turn) on which node genetic, immune,
    and metabolic AD risk factors causally converge on.
    """
    print("Running Experiment 2: Iterative Hypothesis Refinement...", flush=True)
    start = time.time()

    messages = []
    turns = []

    turn1 = f"""{INITIATIVE_CONTEXT}

Across the three perturbation categories the platform tests -- genetic (TREM2 R47H, APOE4), immune (TNF-alpha/NF-kB activation), and metabolic (glucose deprivation/AMPK activation) -- propose an initial hypothesis for whether these three mechanistically distinct categories of AD risk factor converge on a single shared intracellular node, and if so, name your best candidate node and explain why."""
    messages.append({"role": "user", "content": turn1})
    r1 = client.messages.create(model="claude-opus-4-8", max_tokens=700, messages=messages)
    messages.append({"role": "assistant", "content": r1.content[0].text})
    turns.append({"role": "user", "content": turn1})
    turns.append({"role": "assistant", "content": r1.content[0].text})

    turn2 = """But what if any apparent convergence on your candidate node is just an artifact of it being a generic downstream "bottleneck" that almost any cellular stressor passes through on its way to changing cell state -- making the finding mechanistically uninformative rather than a real causal hub? How would you design the perturbation panel and causal-inference analysis to distinguish a genuine, druggable convergence node from a generic stress bottleneck?"""
    messages.append({"role": "user", "content": turn2})
    r2 = client.messages.create(model="claude-opus-4-8", max_tokens=700, messages=messages)
    messages.append({"role": "assistant", "content": r2.content[0].text})
    turns.append({"role": "user", "content": turn2})
    turns.append({"role": "assistant", "content": r2.content[0].text})

    turn3 = """Assume the convergence hypothesis survives that control. Give a specific, falsifiable prediction about what should happen to the disease phenotype (in the organoid system) if you pharmacologically modulate your nominated node, versus what should happen with a node that only looks convergent due to the generic-bottleneck confound. State the specific perturbation-and-rescue experiment that would test this."""
    messages.append({"role": "user", "content": turn3})
    r3 = client.messages.create(model="claude-opus-4-8", max_tokens=700, messages=messages)
    turns.append({"role": "user", "content": turn3})
    turns.append({"role": "assistant", "content": r3.content[0].text})

    elapsed = time.time() - start

    return {
        "name": "Experiment 2",
        "title": "Iterative Hypothesis Refinement: Cross-Category Causal Convergence Node",
        "elapsed_seconds": round(elapsed, 1),
        "turns": turns,
    }


if __name__ == "__main__":
    results = {
        "experiment_1": run_experiment_1(),
        "experiment_2": run_experiment_2(),
    }
    out_path = os.path.join(os.path.dirname(__file__), "experiment_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")
    print(f"Experiment 1: {results['experiment_1']['elapsed_seconds']}s")
    print(f"Experiment 2: {results['experiment_2']['elapsed_seconds']}s")
