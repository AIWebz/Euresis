# Euresis — top 30 results

Ranked by interest (see `euresis/rank.py`), updated 2026-12-22 09:42 UTC. Known results, results implied by other results, and relations that hold by construction are excluded.

1. **[AI-research finding, score 14.0]** [AI research: small transformers] changing norm = post (layer-normalisation placement (pre-LN, post-LN, none)) improves held-out loss (held-out loss -36.5% in screening, recipe e16957f2e9)
   - status: verified-numeric; replicated on fresh seeds and a second task; holds at 2× width (held-out loss -74.7%); literature: related work exists — read the closest papers before claiming novelty; closest paper: Consistency Training Along the Transformer Stack (https://openalex.org/W7163714912)  `ml-9501e249af86`

2. **[AI-research finding, score 14.0]** [AI research: small transformers] changing batch = 256 (batch size) improves held-out loss (held-out loss -62.4% in screening, recipe 02b1860a09)
   - status: verified-numeric; WITHDRAWN (confounded): at a fixed number of steps the 4x larger batch saw 4x more training examples, and at 2x width the average loss was worse (+5.3%) — retest at equal examples. replicated on fresh seeds and a second task; holds at 2× width (held-out loss +5.3%); literature: related work exists — read the closest papers before claiming novelty; closest paper: Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Ac (https://arxiv.org/abs/2507.07101v4)  `ml-fc9b0b70f469`

3. **[AI-research finding, score 14.0]** [AI research: small transformers] changing schedule = cosine (learning-rate decay after warm-up) hurts held-out loss (held-out loss +213.8% in screening, recipe 0df7763786)
   - status: verified-numeric; PROVISIONAL: measured on the withdrawn batch-256 recipe with short training at a low learning rate; cosine decay usually helps in longer training. replicated on fresh seeds and a second task; holds at 2× width (held-out loss +48.6%); literature: related work exists — read the closest papers before claiming novelty; closest paper: Mapping the Schedule x Bit-Width Boundary in Sub-100M Quantisation-Aware Training (https://arxiv.org/abs/2605.25966v1)  `ml-197122d44f9d`

4. **[AI-research finding, score 14.0]** [AI research: small transformers] changing schedule = linear (learning-rate decay after warm-up) hurts held-out loss (held-out loss +238.1% in screening, recipe 02b1860a09)
   - status: verified-numeric; replicated on fresh seeds and a second task; holds at 2× width (held-out loss +33.9%); literature: related work exists — read the closest papers before claiming novelty; closest paper: Accelerating Vision Transformer Training via a Patch Sampling Schedule (https://arxiv.org/abs/2208.09520v1)  `ml-cc8c427f1fd3`

5. **[proved discovery, score 10.0]** [relativity] relativistic momentum / (mc) ≥ 4 × classical kinetic energy / mc²   for 0 < b < 1 (equality at b ≈ 0.707127)
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; physics literature unchecked (arXiv unreachable from this environment)  `phy-e72aa596c5f7`

6. **[proved discovery, score 9.0]** [economics: insurance and risk] Relative Risk Aversion [model-proposed; physical meaning unverified] ≥ 8 × Expected Utility Deviation [model-proposed; physical meaning unverified]   on p > 0, L > 0, p < 1, L < 1 (equality at (p, L) ≈ (0.5, 0.75))
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; literature: 23 papers searched (arxiv, pubmed, openalex, local index); none states this bound — a topic-level search, so not proof of novelty; closest by topic: 'Risk Aversion for State-Dependent Utility Functions: Measurement and Application'; involves a model-proposed quantity whose physical meaning is unverified  `phy-8a2de0d37a53`

7. **[proved discovery, score 9.0]** [economics: insurance and risk] Expected Utility Deviation [model-proposed; physical meaning unverified] ≥ 27/16 × variance of wealth   on p > 0, L > 0, p < 1, L < 1 (equality at (p, L) ≈ (0.5, 0.888889))
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; literature: 25 papers searched (arxiv, pubmed, openalex, local index); none states this bound — a topic-level search, so not proof of novelty; closest by topic: 'Risk Aversion Heterogeneity, Risky Jobs and Wealth Inequality'; involves a model-proposed quantity whose physical meaning is unverified  `phy-8e5d9380fd92`

8. **[proved discovery, score 9.0]** [economics: insurance and risk] Relative Risk Aversion [model-proposed; physical meaning unverified] ≥ 27 × risk premium   on p > 0, L > 0, p < 1, L < 1 (equality at (p, L) ≈ (0.5, 0.888889))
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; literature: 26 papers searched (arxiv, pubmed, openalex, local index); none states this bound — a topic-level search, so not proof of novelty; closest by topic: 'Climate Risk and Insurance'; involves a model-proposed quantity whose physical meaning is unverified  `phy-b5dc046e9dfe`

9. **[proved discovery, score 9.0]** [economics: insurance and risk] Relative Risk Aversion [model-proposed; physical meaning unverified] ≥ 27/2 × Expected Utility Adjustment Factor [model-proposed; physical meaning unverified]   on p > 0, L > 0, p < 1, L < 1 (equality at (p, L) ≈ (0.9, 0.987654))
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; literature: 26 papers searched (arxiv, pubmed, openalex, local index); none states this bound — a topic-level search, so not proof of novelty; closest by topic: 'Climate Risk and Insurance'; involves a model-proposed quantity whose physical meaning is unverified  `phy-5b1615009c2d`

10. **[proved discovery, score 9.0]** [economics: insurance and risk] Relative Risk Aversion Index Adjusted Squared [model-proposed; physical meaning unverified] ≥ 14245/58 × Expected Utility Adjustment Factor [model-proposed; physical meaning unverified]   on p > 0, L > 0, p < 1, L < 1 (equality at (p, L) ≈ (0.624644, 0.628273))
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; literature: 29 papers searched (arxiv, pubmed, openalex, local index); none states this bound — a topic-level search, so not proof of novelty; closest by topic: 'Optimal Insurance for Index Risk'; involves a model-proposed quantity whose physical meaning is unverified  `phy-eea553c191ec`

11. **[proved discovery, score 7.0]** [Compton scattering] Scattered photon wavelength / Compton wavelength [model-proposed; physical meaning unverified] ≥ 5 × Compton wavelength shift / (initial photon wavelength) [model-proposed; physical meaning unverified]   on x < 2, c < 2 (equality at (x, c) ≈ (1, 1))
   - status: proved; not a known result in Euresis' knowledge; not implied by proved bounds; physics literature unchecked (arXiv unreachable from this environment); involves a model-proposed quantity whose physical meaning is unverified; PHYSICS CHECK (by hand): the model's labels are wrong — scattered wavelength / Compton wavelength is 1/x + c and the wavelength shift / initial wavelength is c·x, so this is a true sharp two-variable inequality but NOT a statement about Compton scattering  `phy-3ee0aeffbd83`

12. **[data finding, score 7.0]** In 'Data for XID+PRIMA, II: Stepping Through Hyperspectral Imaging to Deblend PRIMAger Beyond ' (Figshare, doi 10.25377/sussex.33123632.v2): 'f_xid' is linear in 'f_true' (R² = 0.991 on the discovery half)
   - status: verified-numeric; SAME QUANTITY: recovered vs true flux — a check of the method's accuracy, not a law  `emp-04267b9ceda2`

13. **[data finding, score 7.0]** In 'Data for XID+PRIMA, II: Stepping Through Hyperspectral Imaging to Deblend PRIMAger Beyond ' (Figshare, doi 10.25377/sussex.33123632.v2): 'f_xid_l' is linear in 'f_true' (R² = 0.990 on the discovery half)
   - status: verified-numeric; SAME QUANTITY: recovered vs true flux — a check of the method's accuracy, not a law  `emp-2398361f571f`

14. **[data finding, score 7.0]** In 'Data from: Potential breeding distributions of U.S. birds predicted with both short-term v' (Zenodo, doi 10.5061/dryad.5c84j): 'Short-term Variability Testing AUC' follows a power law in 'Short-term Variability Training AUC' (R² = 0.994 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-7a2e6add24d6`

15. **[data finding, score 7.0]** In 'An estimate of fitness reduction from mutation accumulation in a mammal allows assessment ' (Zenodo, doi 10.5281/zenodo.12783268): 'Mating' grows logarithmically in 'sire' (R² = 0.990 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-916e601e7eeb`

16. **[data finding, score 7.0]** In 'An estimate of fitness reduction from mutation accumulation in a mammal allows assessment ' (Zenodo, doi 10.5281/zenodo.12783268): 'Mating' grows logarithmically in 'dam' (R² = 0.990 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-08bf5702d0cc`

17. **[data finding, score 7.0]** In 'Dataset and code for nematode paper' (Zenodo, doi 10.5281/zenodo.17397723): 'larval_density' follows a power law in 'larvae' (R² = 0.989 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-e7b0d2e05fa4`

18. **[data finding, score 7.0]** In 'Gym Use Behavioral Economics Experiment' (Zenodo, doi 10.5281/zenodo.18866086): 'totalpassed' is linear in 'totaltaken' (R² = 0.990 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-c19327fa544a`

19. **[data finding, score 7.0]** In 'Reproducibility package for Using root economics traits to predict biotic plant soil-feedb' (Zenodo, doi 10.5281/zenodo.7599998): 'AinB mean' is linear in 'AinA mean' (R² = 0.949 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-03a4e9ff2a27`

20. **[data finding, score 7.0]** In 'Locating large insects using automated VHF radio telemetry with a multi-antennae array' (Zenodo, doi 10.5061/dryad.9kd51c5fn): 'L_N' follows a power law in 'L_Lat' (R² = 0.980 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-11aa530fa982`

21. **[data finding, score 7.0]** In 'Data from: Where's Whaledo: a software toolkit for array localization of animal vocalizati' (Zenodo, doi 10.5061/dryad.c866t1gfj): 'DOA_3' is linear in 'Ang_2' (R² = 0.982 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-ed5016687b59`

22. **[data finding, score 7.0]** In 'Data from: Where's Whaledo: a software toolkit for array localization of animal vocalizati' (Zenodo, doi 10.5061/dryad.c866t1gfj): 'TDOA_5' grows logarithmically in 'TDetAll_2' (R² = 0.979 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-57ac78f0830e`

23. **[data finding, score 7.0]** In 'River biofilm bacteria as sentinels of national-scale freshwater ecosystems' (Zenodo, doi 10.5281/zenodo.18668846): 'se.ACE' grows logarithmically in 'Observed' (R² = 0.988 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-1c8c7af0520d`

24. **[data finding, score 7.0]** In 'River biofilm bacteria as sentinels of national-scale freshwater ecosystems' (Zenodo, doi 10.5281/zenodo.18668846): 'se.ACE' grows logarithmically in 'Chao1' (R² = 0.986 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-db7672cb042c`

25. **[data finding, score 7.0]** In 'Temporal changes in nutrients in forest soil and roots and root biomass of Fagus sylvatica' (Zenodo, doi 10.5061/dryad.rn8pk0pdd): 'DW' follows a power law in 'FW' (R² = 0.990 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-4f33f771b2ef`

26. **[data finding, score 7.0]** In 'The forest, the cicadas, and the holey fluxes: Chamber and Cicada Hole Data' (Zenodo, doi 10.5281/zenodo.10150209): 'CO2ABS' is linear in 'Cdry' (R² = 0.985 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-64183204ba5e`

27. **[data finding, score 7.0]** In 'The forest, the cicadas, and the holey fluxes: Chamber and Cicada Hole Data' (Zenodo, doi 10.5281/zenodo.10150209): 'RAWCO2' grows exponentially in 'Cdry' (R² = 0.975 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-97d5df49e4a3`

28. **[data finding, score 7.0]** In 'Dataset from the ground-based TEC and scintillation receiver in Troll station for February' (Zenodo, doi 10.5281/zenodo.3974293): 'TECTOW' follows a power law in 'TEC15' (R² = 0.990 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-f5cd3eb892c3`

29. **[data finding, score 7.0]** In 'Dataset from the ground-based TEC and scintillation receiver in Troll station for February' (Zenodo, doi 10.5281/zenodo.3974293): 'TECTOW' follows a power law in 'TEC30' (R² = 0.994 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-b97f0096e9b4`

30. **[data finding, score 7.0]** In 'Robust High-Throughput Flickering Spectroscopy for Measurement of Red Blood Cell Membrane ' (Zenodo, doi 10.5281/zenodo.21314887): 'psd_filtered' follows a power law in 'filter_response' (R² = 0.978 on the discovery half)
   - status: verified-numeric; empirical regularity in a published dataset; probably known to its authors — check the linked paper; units unknown, so not a law until interpreted  `emp-baa78cf2dfb6`

