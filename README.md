# PIRLA

**Physics-Informed Reinforcement Learning Agent**


PIRLA is and experimental framework that combines reinforcement learning with physics-informed learning in a unified engine.

This repository is intended for research and experimental on artificial intelligence systems governed by physical constraints, hierarchical temporal structure, and adaptive learning mechanisms, designed to solve inverse problems and seismic imaging.

> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21305054.svg)](https://doi.org/10.5281/zenodo.21305054)

Collaborators and Copyright Holders:
1. Irfan Said
2. Amin Siddiq Summi
3. Almutahir
4. Ardiansyah
5. Fifiyatma
6. Andi Citra Junopia
7. Rusdin
8. Rundubeli Hasan
9. Indra Rahayu Setiawati
10. Adliyah Safrudin
11. Nur Istiqamah
12. Fauzan Muhammad
13. Sumaya Yulia Putri
14. Hedianto
15. Marsuddin Musa
16. Armadi Chairunnas
17. Marliani
18. Imelda Nurprikhantika
19. Sahrun
20. Muhammad Aswan
21. Muhamad Wahyudin Fadila
22. Muhammad Dafri
23. Muhammad Nur Ahsan Zakir
24. Dityaresmi Suripatty
25. Waode Berlian Ruamiana
26. Milda Mayanti
27. Nisa Rahmawati
28. Salman Indra Bayu
29. Nurhikmatul Jannah
30. Muhammad Riamizar Makkulau
31. Rosniah
32. Wa Ode Kinanti Ayunin Asadih
---

## Overview

PIRLA combines several major paradigms:

1. **Reinforcement Learning (RL)** for reward-based decision making
2. **Physics-Informed Learning** for incorporating physical constraints, PDE residuals, or domain structure into optimization
3. **Adaptive Meta-Learning** for dynamically adjusting temperature, exploration, and epsilon.
4. **Hierarchical Temporal Abstraction** for organizing actions at the option level, feudal policy level, or hybrid schemes.
5. **Experience Replay and Policy Optimization** for storing transitions, sampling experience, and computing policy loss and advantage.
6. **Modular Scientific Engine** for easier integration with geophysical software and data.

---

## Key Features
- Adaptive action selection based on calculation conditions;
- Automatically adjustable global and local temperatures;
- Exploration control that depends on reward variance and entropy, not on a single fixed rule;
- Proximal Policy Optimization style clipped policy loss;
- Kullback-Leibler regularization for stable policy updates;
- Extensible experience replay buffer;
- Hierarchical RL through options and feudal control;
- Integration of PINNs for incorporating physical knowledge;
- CuPy-based implementation for GPU acceleration where available.

---

## Possible Extensions

The framework can be extended for:

- Adaptive control optimization;
- Physics-driven geophysical processing;
- Parameter inference for PDE systems;
- Hybrid learning for scientific simulation.

---

## Project Status

PIRLA is a research and prototype framework currently under development.
It is currently best suited for:

- Concept validation;
- Geophysical experiments;
- Solving inverse problem and seismic imaging

---

## License

PIRLA is distributed under the terms and conditions specified in the `LICENSE` file included in this repository.

An archived release of PIRLA is publicly available through Zenodo and can be cited using the following DOI:

> **Citation:** Johanes_Gedo_Sea. (2026). johanesgedo/PIRLA: First release (Version v1.0.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21305054






