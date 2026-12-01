# F–α–ε–P Framework Blueprint

> **Provenance & Execution Benchmark Note (August 2025):**  
> This repository is retained verbatim with its original August 2025 commit chain as a dated provenance anchor. At the time of creation, the author's **`CIV` (*Concretion – Ingression – Involution*)** theoretical specification already required cutoff-free reciprocal bottleneck regularity, exact algebraic involution ($J^2 = \mathrm{id}$) across upper and near-zero regimes, and coupled structural projection rather than compensatory linear averaging.  
>  
> What the notebook code below actually captures is the ceiling of mid-2025 LLM code generation when prompted with that specification: unable to synthesize the non-Euclidean reciprocal geometry, the generator substituted stock data-science heuristics—amputating the very bottleneck tails via `np.quantile` + `1e-12` hacks, replacing true involution with a rolling average, pooling norms by flat `1/3` weights, and drawing an unlinked wireframe box in place of the `(C, I, V)` state space. The untouched August 2025 artifact is kept on purpose to document both the prior theoretical design and the exact failure mode of 2025-era automated translation; the faithful formalization lives privately outside this repository.

A reusable Jupyter/Colab notebook for evaluating models, experiments, or processes under heavy tails, sequential updates, and uncertainty. Includes explanations, code, calculations, and visualizations.

## Features
- **F (Concretion):** Empirical distribution and measurable outcomes
- **α (Ingression):** Tail index estimation via Hill-type estimators
- **ε (Involution):** Quantile-based truncation and sequential update coherence
- **P (Projection):** Aggregation using quadratic, harmonic, and geometric quasinorm lenses
- **Visualizations:** Distribution, lens scores, streaming updates, and 3D evaluation cube

## Usage
1. Run the notebook cells top-to-bottom.
2. Simulate data or load your own CSV (see instructions in the notebook).
3. Adjust tolerance (ε) and lens weights (α₂, α₋₁, α₀) as needed.
4. Read inline commentary for scientific context and transferability.

## Reproducibility
- All dependencies are listed in `requirements.txt`.
- The notebook is self-contained and ready for Colab or Jupyter.

## Citation
If you use this framework, please cite the repository or archive it via Zenodo for a DOI.

## License
Copyright © 2025–2026 Dominik Ortler. Licensed strictly for **Academic & Noncommercial Research Only (Zero Patent Grant; All Commercial Rights Reserved)**, with documentation/text under **CC BY-NC-ND 4.0** — see [`LICENSE`](LICENSE) for full terms. Commercial use requires a separate written license agreement.

---
For questions or contributions, open an issue or pull request on GitHub.
