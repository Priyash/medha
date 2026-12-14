# Neuroscience and Cognitive Science of Autonomous Lifelong Learning, Mapped to Medha

Scope: how brains choose what to learn, consolidate it, abstract schemas and skills, and monitor themselves, with each mechanism mapped to a computational mechanism for Medha. Medha today: an awake hippocampus-like store of CPS slots (whitened address, hard gate certified not to fire on preserved inputs, subject-slot-first co-allocation) and sleep consolidation into the "cortex" (base weights). Reported: 99.6% retention of 100 sequential facts, 97% held-out old knowledge.

How to read this file:
- Each finding reads: claim — [Source](URL) — ids — **Medha intuition**.
- **Verification status.** Papers marked [OPENED] had their PubMed abstract (or arXiv abstract) opened and read this session. 43 papers are [OPENED]. Papers marked [SEARCH-ONLY] were identified via search-result titles and URLs, but their abstracts were NOT opened, because the web-fetch quota ran out mid-session. Treat their one-line takeaways as background knowledge to be checked. Details marked (unverified detail) come from my background knowledge of the full text, not from the abstract read this session.
- All PubMed links take the form https://pubmed.ncbi.nlm.nih.gov/PMID/.

---

## Systems consolidation and schemas: how many episodes become abstractions and skills

### Takeaway
The brain does not consolidate everything, and it does not consolidate at one speed. The hippocampus stores episodes fast and in a pattern-separated way. The cortex learns slowly through interleaving. Cortical learning becomes fast (about 1 day instead of weeks) when the new item fits an existing schema, and transfer should happen only to the extent that it improves generalization (Go-CLS). Semantisation is a gradual, partial transformation, not a copy. Prefrontal engrams are tagged at encoding and mature over time while hippocampal engrams fall silent. For Medha, CPS is a strong hippocampus, but it lacks two things: (a) a schema-dependent fast path, and (b) a principled gate deciding *which* slots get consolidated into cortex and which stay episodic.

### Cited Findings
- [OPENED] **McClelland, McNaughton & O'Reilly 1995**, Psychol Rev.
  - Finding: the hippocampus stores new memories quickly and reinstates them in neocortex. Slow, interleaved cortical learning discovers structure across experiences. Rapid hippocampal learning avoids disrupting that structure.
  - Source: [PubMed 7624455](https://pubmed.ncbi.nlm.nih.gov/7624455/) — DOI 10.1037/0033-295X.102.3.419
  - **Medha intuition:** CPS slots are the "fast hippocampus". Sleep distillation into weights must be *interleaved* with old-knowledge samples, or the cortex will suffer the catastrophic interference CLS was invented to explain.
- [OPENED] **Kumaran, Hassabis & McClelland 2016**, TiCS ("CLS updated").
  - Finding: hippocampal replay allows *goal-dependent weighting* of experience statistics, and hippocampal recurrence can itself support some generalization. Neocortical learning can be rapid for information consistent with existing structure. The paper discusses the implications for AI agents.
  - Source: [PubMed 27315762](https://pubmed.ncbi.nlm.nih.gov/27315762/) — DOI 10.1016/j.tics.2016.05.004
  - **Medha intuition:** the replay distribution should not be uniform over slots. Weight it by goals and utility (see Mattar & Daw below). Recurrence across slots (slot → slot chaining, as CPS already does with subject → later slots) is itself a generalization substrate.
- [OPENED] **Tse et al. 2007**, Science, "Schemas and memory consolidation".
  - Setup: rats learned a hippocampus-dependent flavour–place paired-associate task.
  - Finding: once a schema had been built over time, new single-trial associations became hippocampus-independent very quickly. Schemas causally supported one-trial learning of lasting associative memories.
  - Unverified detail: the new associations were hippocampus-independent within about 48 h.
  - Source: [PubMed 17412951](https://pubmed.ncbi.nlm.nih.gov/17412951/) — DOI 10.1126/science.1135935
  - **Medha intuition:** a new fact about a known "schema" (e.g., a new person who has the standard relations birthplace, employer, spouse) should need far less sleep and far fewer cortex updates than a schema-novel fact.
- [OPENED] **Tse et al. 2011**, Science.
  - Finding: learning new paired associates into an existing schema strongly upregulated immediate-early genes in the prelimbic mPFC. Blocking mPFC prevented both new learning and recall of remote *and* recent consolidated information. The authors' conclusion: "fast and slow learning systems are not cleanly separated".
  - Source: [PubMed 21737703](https://pubmed.ncbi.nlm.nih.gov/21737703/) — DOI 10.1126/science.1205274
  - **Medha intuition:** the schema itself should be an explicit module (a "prefrontal schema slot") that is engaged at *encoding* time, not only during sleep.
- [OPENED] **McClelland 2013**, J Exp Psychol Gen.
  - Finding: simulations show that schema-*consistent* new information can be learned quickly by the cortex without interference. Schema-*inconsistent* information causes catastrophic interference. The rate of cortical change depends on prior knowledge.
  - Source: [PubMed 23978185](https://pubmed.ncbi.nlm.nih.gov/23978185/) — DOI 10.1037/a0033812
  - **Medha intuition:** this gives a directly testable policy. Measure each new fact's consistency with the current cortex (e.g., how small the weight delta needed to absorb it is, or the gradient alignment with old-knowledge gradients). Consolidate consistent facts quickly. Keep inconsistent facts in CPS slots longer and interleave heavily.
- [OPENED] **Sun, Advani, Spruston, Saxe & Fitzgerald 2023**, Nat Neurosci ("Go-CLS").
  - Finding: unregulated transfer of hippocampal memories to neocortex can cause *overfitting* and harm generalization. Memories should consolidate only when doing so aids generalization. This explains why only some memories consolidate, and only partially.
  - Unverified detail: the framework is teacher (environment) / student (neocortex) / notebook (hippocampus). Environments with unpredictable or noisy components should keep those memories hippocampus-dependent.
  - Source: [PubMed 37474639](https://pubmed.ncbi.nlm.nih.gov/37474639/) — DOI 10.1038/s41593-023-01382-9 — [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2021.10.13.463791v1.full.pdf+html)
  - **Medha intuition:** this is the single most important principle missing from "store in CPS, consolidate to cortex".
    - Some facts are idiosyncratic (arbitrary IDs, one-off events). Distilling them into weights hurts generalization.
    - Those facts should *stay* as CPS slots permanently.
    - Only predictable, structure-bearing content should be distilled.
- [OPENED] **Gilboa & Marlatte 2017**, TiCS.
  - Finding: schemas are abstracted knowledge structures that shape perception, encoding and offline integration. They are supported by vmPFC–hippocampus–angular gyrus–unimodal cortex interactions. vmPFC and hippocampus may compete or synchronise, depending on the model. The authors call for more precise definitions of schemas.
  - Source: [PubMed 28551107](https://pubmed.ncbi.nlm.nih.gov/28551107/) — DOI 10.1016/j.tics.2017.04.013
  - **Medha intuition:** a "schema" in Medha must be operationally defined. One candidate: a shared low-rank address/value subspace across slots with the same relation template. If it is not operationalised, it will become an unfalsifiable label.
- [OPENED] **Kitamura et al. 2017**, Science.
  - Finding: prefrontal engram cells needed for remote memory are generated *during initial learning*. They start immature and mature over time with hippocampal input, while hippocampal engram cells gradually become silent. Amygdala engrams are maintained.
  - Source: [PubMed 28386011](https://pubmed.ncbi.nlm.nih.gov/28386011/) — DOI 10.1126/science.aam6808
  - **Medha intuition:** semantisation as "early-tag, slow-mature, then silence".
    - At write time, also allocate a small cortex-side adapter or placeholder, initialised silent.
    - Across sleeps, grow it by distillation.
    - Once it reproduces the slot's behaviour, *silence* the CPS gate rather than deleting it. Silenced gates are recoverable, mirroring silent engrams.
- [OPENED] **Spens & Burgess 2024**, Nat Hum Behav.
  - Finding: hippocampal replay trains generative models (VAEs) to reconstruct experiences from latents. This reproduces memory-age and lesion effects, and accounts for semantic memory, imagination, episodic future thinking and *schema-based distortions* (e.g., boundary extension).
  - Source: [PubMed 38242925](https://pubmed.ncbi.nlm.nih.gov/38242925/) — DOI 10.1038/s41562-023-01799-z
  - **Medha intuition:**
    - Consolidation is learning to *generate*, not to copy. That is exactly how Medha can create its own experiences: the cortex, trained on replay, becomes a generator of plausible new episodes.
    - Cost: schema distortion. Facts where exactness matters must keep a verbatim CPS slot as ground truth.
- [OPENED] **Liu, Dolan, Kurth-Nelson & Behrens 2019**, Cell.
  - Finding: during rest, human replay reorganised novel objects into a *learned abstract order* rather than the experienced visual order. Replay reversed direction after reward. A factorised code (sequence position × identity) preceded the sensory code by 50 ms, which is argued to support transfer of structure to new objects.
  - Source: [PubMed 31280961](https://pubmed.ncbi.nlm.nih.gov/31280961/) — DOI 10.1016/j.cell.2019.06.012
  - **Medha intuition:** replay should operate in a factorised "role × filler" space (relation template × entity). This is how abstractions transfer to new entities. CPS's subject-slot → later-slot chaining is already a role structure that replay could exploit.
- [SEARCH-ONLY] **Lidayan et al. 2026**, PNAS, "Intrinsically motivated humans and agents in open-world exploration".
  - Seen in a PubMed results listing: PMID 42981032, DOI 10.1073/pnas.2612366123. Preprint [arXiv 2503.23631](https://arxiv.org/abs/2503.23631v1).
  - Abstract not opened. This entry is relevant to the curiosity section; listed here only because it surfaced during the schemas search.

### Inferences
- Taken together (CLS 1995 → McClelland 2013 → Tse 2007/2011 → Go-CLS 2023), the evidence implies a **two-variable consolidation policy**:
  - consolidation *speed* ∝ schema consistency;
  - consolidation *extent* ∝ predicted generalization benefit.
- CPS currently has neither variable. Its strength (zero interference by certified gates) means that keeping idiosyncratic facts in slots forever is cheap, and Go-CLS says that keeping them there is *correct*.
- "Abstraction" in these models arises from (i) overlap across episodes during interleaved cortical learning and (ii) factorised replay (Liu 2019). CPS deliberately *removes* overlap (whitening plus hard gates). So abstraction must come from a second process that reads across slots, such as sleep or a schema module. It cannot come from the slots themselves.

### Gaps
- Moscovitch/Winocur "transformation hypothesis" and multiple-trace theory primary papers were not opened (fetch quota). Semantisation is supported here only via Kitamura 2017, Spens & Burgess 2024 and Sun 2023.
- No 2025–2026 replication or failure-to-replicate of Tse 2007 was checked.
- The exact Go-CLS quantities (signal-to-noise thresholds) were not extracted from the full text.

---

## Sleep: TMR, prioritised and generative replay, insight, synaptic homeostasis, REM vs NREM

### Takeaway
Sleep is an *active, selective* consolidation phase:
- Replay is prioritised by utility (gain × need).
- Replay can be targeted by cues (TMR works during NREM2/SWS, not REM).
- Overlapping replay builds schemas and enables insight.
- NREM and REM appear to do different jobs: NREM gives high-fidelity reinstatement and rule abstraction; REM gives freer exploration of cortical attractors, recombination, and protection of old knowledge.
- SHY adds a global renormalisation/pruning step.

Medha's "sleep" should be a scheduled loop of prioritised NREM-like distillation alternating with REM-like generative recombination, followed by downscaling.

### Cited Findings
- [OPENED] **Rasch & Born 2013**, Physiol Rev.
  - Finding: active systems consolidation. SWS reactivates recently encoded representations and redistributes them to long-term stores. REM may then stabilise them.
  - Source: [PubMed 23589831](https://pubmed.ncbi.nlm.nih.gov/23589831/) — DOI 10.1152/physrev.00032.2012
  - **Medha intuition:** a two-phase sleep: phase 1 redistributes slots → cortex; phase 2 stabilises (e.g., a consolidation-only pass with small LR or weight averaging).
- [OPENED] **Mattar & Daw 2018**, Nat Neurosci, "Prioritized memory access explains planning and hippocampal replay".
  - Finding: a normative theory that accesses memories in order of *utility* (expected improvement in future reward from better choices). It explains many place-cell replay phenomena and unifies planning, learning and consolidation as functions of replay.
  - Unverified detail: utility factorises as gain × need.
  - Source: [PubMed 30349103](https://pubmed.ncbi.nlm.nih.gov/30349103/) — DOI 10.1038/s41593-018-0232-z
  - **Medha intuition:** priority(slot) = gain × need.
    - gain = expected reduction in cortex loss or behaviour error if this slot is replayed/distilled now.
    - need = predicted future access probability (recency, frequency, subject-centrality, query logs).
- [OPENED] **Hu, Cheng, Chiu & Paller 2020**, Psychol Bull (TMR meta-analysis).
  - Finding: 91 experiments, N = 2,004. Overall Hedges' g = 0.29 (95% CI 0.21–0.38). The effect was significant in NREM2 and SWS, *not* in REM or wake. It benefited declarative memory and skill learning.
  - Source: [PubMed 32027149](https://pubmed.ncbi.nlm.nih.gov/32027149/) — DOI 10.1037/bul0000223
  - **Medha intuition:** an external or self-generated "cue" (e.g., a tag on slots flagged important) can bias which slots get replayed during the NREM-like distillation phase. Expect a modest effect, not a magic bullet.
- [OPENED] **Sanders, Osburn, Paller & Beeman 2019**, Psychol Sci.
  - Finding: unsolved puzzles were paired with sounds that were re-played during sleep. Next morning, 31.7% of cued vs 20.5% of uncued puzzles were solved, a 55% relative improvement.
  - Source: [PubMed 31603738](https://pubmed.ncbi.nlm.nih.gov/31603738/) — DOI 10.1177/0956797619873344
  - **Medha intuition:** cue *unsolved problems* (failed queries, contradictions) for sleep replay, not only new facts. Sleep becomes a problem-solving phase.
- [OPENED] **Wagner, Gais, Haider, Verleger & Born 2004**, Nature, "Sleep inspires insight".
  - Finding: after 8 h of sleep, more than twice as many participants discovered a hidden abstract rule as after wake. Sleep did not help without initial training. RT slowing across sleep preceded insight.
  - Source: [PubMed 14737168](https://pubmed.ncbi.nlm.nih.gov/14737168/) — DOI 10.1038/nature02223
  - **Medha intuition:** a concrete benchmark. Train Medha on facts generated by a hidden rule it is never told. Test whether sleep (replay + recombination) produces explicit rule use that an equal-compute awake baseline does not. Note the precondition: sleep needs *prior encoding*.
- [OPENED] **Lewis & Durrant 2011**, TiCS.
  - Finding: overlapping replay of related memories selectively strengthens *shared elements*, gradually building schemas. The authors argue this underlies abstraction, insight and false memories.
  - Source: [PubMed 21764357](https://pubmed.ncbi.nlm.nih.gov/21764357/) — DOI 10.1016/j.tics.2011.06.004
  - **Medha intuition:** co-replay CPS slots that share a subject or relation and distil only their *shared component* into cortex. This is literally a schema extractor. False-memory risk is the predicted failure mode, so it must be monitored.
- [OPENED] **Lewis, Knoblich & Poe 2018**, TiCS.
  - Finding: NREM replay abstracts rules; REM replay promotes novel associations. Alternation across the night builds and restructures knowledge frameworks (creativity). The authors propose a computational model to test this.
  - Source: [PubMed 29776467](https://pubmed.ncbi.nlm.nih.gov/29776467/) — DOI 10.1016/j.tics.2018.03.009
  - **Medha intuition:**
    - NREM-phase: distil shared structure.
    - REM-phase: sample *recombinations* of slots (A-relation-B + B-relation-C → hypothesised A-relation′-C) and keep them only if they pass verification.
- [OPENED] **Singh, Norman & Schapiro 2022**, PNAS.
  - Model: hippocampus and neocortex replay autonomously during simulated sleep, and oscillations drive error-driven learning.
  - NREM: couples hippocampal and neocortical dynamics to reinstate high-fidelity attractors.
  - REM: lets neocortex explore its *existing* attractors more freely.
  - Alternating the two supports continual learning and protects old knowledge.
  - Source: [PubMed 36279437](https://pubmed.ncbi.nlm.nih.gov/36279437/) — DOI 10.1073/pnas.2123432119
  - **Medha intuition:** REM-like free-running *self-generation by the cortex alone* is a built-in source of old-knowledge interleaving. Medha can sample its own prior knowledge and rehearse it, protecting the 97% held-out score with no stored old data. This is the brain's version of generative replay.
- [OPENED] **Stickgold 2013**, Curr Opin Neurobiol.
  - Finding: sleep stages per se do not affect memory. The *neuromodulatory and electrophysiological events within stages* mediate sleep-dependent processing.
  - Source: [PubMed 23618558](https://pubmed.ncbi.nlm.nih.gov/23618558/) — DOI 10.1016/j.conb.2013.04.002
  - **Medha intuition:** do not copy "NREM/REM" literally. Copy the *operating regimes*: clamped/teacher-forced reinstatement vs free-running generation, and high vs low plasticity.
- [OPENED] **Tononi & Cirelli 2014**, Neuron (SHY).
  - Finding: waking learning net-potentiates synapses, which raises energy cost and lowers signal-to-noise. Sleep renormalises net synaptic strength. *Selective* downscaling may explain sleep's benefits for acquisition, consolidation and integration.
  - Source: [PubMed 24411729](https://pubmed.ncbi.nlm.nih.gov/24411729/) — DOI 10.1016/j.neuron.2013.12.025
  - **Medha intuition:** after each sleep, apply a renormalisation:
    - prune or silence slots already absorbed by cortex;
    - shrink adapter/delta norms;
    - re-whiten the CPS address space.
    This keeps the slot store from growing without bound and restores signal-to-noise for the next day's gates.

### Inferences
- The brain literature gives Medha a complete sleep algorithm:
  1. select slots by gain × need, plus cues for unsolved items;
  2. NREM-like teacher-forced distillation of selected slots, *interleaved* with REM-like self-generated old knowledge;
  3. REM-like recombination of overlapping slots to propose abstractions;
  4. verification;
  5. SHY-like downscaling and pruning.
- The TMR evidence (NREM-only effect) and Singh 2022 suggest that the *targeted* part belongs in the high-fidelity phase, and the *exploratory* part in the free-running phase.
- Tension: SHY (global downscaling) vs active systems consolidation (selective strengthening). Tononi & Cirelli themselves frame downscaling as selective, so the two are compatible if Medha's downscaling spares slots tagged high-need.

### Gaps
- Stickgold & Walker 2013 Nat Neurosci "Sleep-dependent memory triage" (future-relevance tagging) was identified ([PMC search hit](https://pmc.ncbi.nlm.nih.gov/articles/PMC3783537)) but the fetched record resolved to a different Stickgold 2013 paper. Its content is not verified here.
- AI prior art for generative replay was identified via search only:
  - [SEARCH-ONLY] Shin et al. 2017, "Continual learning with deep generative replay", [arXiv 1705.08690](https://arxiv.org/abs/1705.08690v3);
  - [SEARCH-ONLY] van de Ven, Siegelmann & Tolias 2020, Nat Commun, "Brain-inspired replay", [PMC7426273](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7426273/), DOI 10.1038/s41467-020-17866-2.
  Abstracts not opened.

---

## Curiosity and information seeking

### Takeaway
Animals and humans value information intrinsically, and dopamine neurons encode it. Curiosity states boost hippocampal encoding, including of incidental material. Infants attend to stimuli of intermediate complexity (Goldilocks). Adults choose tasks by *learning progress* rather than raw novelty or difficulty, which lets them avoid unlearnable tasks. This is the most directly copyable signal for "deciding what to learn".

### Cited Findings
- [OPENED] **Gottlieb, Oudeyer, Lopes & Baranes 2013**, TiCS.
  - Finding: exploration can be driven by mechanisms ranging from automatic novelty/surprise biases to systematic search for *learning progress* and *information gain*. The oculomotor system is proposed as a model of information sampling.
  - Source: [PubMed 24126129](https://pubmed.ncbi.nlm.nih.gov/24126129/) — DOI 10.1016/j.tics.2013.09.001
  - **Medha intuition:** implement a hierarchy of drives:
    - novelty: address-space distance from existing slots;
    - surprise: cortex loss on the item;
    - learning progress: the derivative of loss over successive writes/sleeps in a region;
    - information gain: expected entropy reduction.
    Let the higher-level drives govern the curriculum.
- [OPENED] **Kidd & Hayden 2015**, Neuron.
  - Finding: curiosity is a basic element of cognition driving learning, but it lacks an agreed definition and standard tasks. The authors advise studying information-seeking motives in ethological context rather than defining curiosity first.
  - Source: [PubMed 26539887](https://pubmed.ncbi.nlm.nih.gov/26539887/) — DOI 10.1016/j.neuron.2015.09.010
  - **Medha intuition:** define curiosity operationally by what it optimises in Medha's niche: answer accuracy on future queries per unit of write budget. Do not borrow a vague label.
- [OPENED] **Bromberg-Martin & Hikosaka 2009**, Neuron.
  - Finding: monkeys prefer advance information about reward size. The same midbrain dopamine neurons that encode expected reward also encode expected *information*, scaling with preference strength.
  - Source: [PubMed 19607797](https://pubmed.ncbi.nlm.nih.gov/19607797/) — DOI 10.1016/j.neuron.2009.06.009
  - **Medha intuition:** information value and task reward can share one "currency" (a single scalar used for prioritising replay *and* choosing what to read or ask next).
- [OPENED] **Gruber, Gelman & Ranganath 2014**, Neuron.
  - Finding: high-curiosity states improved memory for target answers *and* for incidental material, at both immediate and 1-day tests. Midbrain and nucleus accumbens activity rose with curiosity. The memory benefit tracked anticipatory midbrain and hippocampal activity and their connectivity.
  - Source: [PubMed 25284006](https://pubmed.ncbi.nlm.nih.gov/25284006/) — DOI 10.1016/j.neuron.2014.08.060
  - **Medha intuition:** a *state-level* write-strength multiplier. When curiosity about a topic is high, raise the priority (need tag) of everything written in that window, including incidental facts. Those slots get replayed preferentially that night.
- [OPENED] **Kidd, Piantadosi & Aslin 2012**, PLoS One, "The Goldilocks effect".
  - Finding: 7–8-month-olds were most likely to look away from sequences that were very simple or very complex under an ideal-learner model. Infants seek intermediate rates of information absorption.
  - Source: [PubMed 22649492](https://pubmed.ncbi.nlm.nih.gov/22649492/) — DOI 10.1371/journal.pone.0036399
  - **Medha intuition:** select self-study material whose surprisal under the cortex is in a middle band, neither already known nor incomprehensible. Adapt the band per domain.
- [OPENED] **Ten, Kaushik, Oudeyer & Gottlieb 2021**, Nat Commun.
  - Finding: in free-choice exploration, people used competence information to avoid easy tasks. Models including a *learning-progress* term best fit task selection. LP lets people avoid unlearnable tasks while still challenging themselves.
  - Source: [PubMed 34645800](https://pubmed.ncbi.nlm.nih.gov/34645800/) — DOI 10.1038/s41467-021-26196-w
  - **Medha intuition:** LP over the hippocampal store, per topic or relation cluster, is the curiosity signal. It is robust to noise (random-label "facts" give zero LP), unlike pure surprise.
- [SEARCH-ONLY] **Gottlieb & Oudeyer 2018**, Nat Rev Neurosci, "Towards a neuroscience of active sampling and curiosity".
  - DOI 10.1038/s41583-018-0078-0 ([link](https://dx.doi.org/10.1038/s41583-018-0078-0)). Abstract not opened.
- [SEARCH-ONLY] **Poli, Serino, Mars & Hunnius 2020**, Science Advances, "Infants tailor their attention to maximize learning".
  - [Oxford record](https://www.ndcn.ox.ac.uk/publications/1133731). Abstract not opened. Background: infants' looking tracked learning progress and information gain.
- [SEARCH-ONLY] **Stahl & Feigenson 2015**, Science, "Observing the unexpected enhances infants' learning and exploration".
  - [PubMed 25838378](https://pubmed.ncbi.nlm.nih.gov/25838378/). Abstract not opened. Background: expectation-violating objects are learned about better and explored, often by hypothesis-testing actions.
- [SEARCH-ONLY] **Lidayan et al. 2026**, PNAS, "Intrinsically motivated humans and agents in open-world exploration".
  - PMID 42981032 / DOI 10.1073/pnas.2612366123 (title seen in a PubMed listing). [arXiv 2503.23631](https://arxiv.org/abs/2503.23631v1). Abstract not opened. This is the most recent (2026) human-vs-agent intrinsic-motivation comparison found.

### Inferences
- "Novelty" alone is a bad drive for Medha: an infinite stream of unlearnable facts (noise, contradictions, random IDs) is maximally novel. LP (Ten 2021) and Goldilocks (Kidd 2012) are both mechanisms against this "noisy-TV" failure.
- Gruber 2014 suggests curiosity should modulate *consolidation priority*, not only selection. That couples this section to the sleep section's gain × need: curiosity sets need.

### Gaps
- No primary dopamine-novelty paper (e.g., the hippocampal–VTA loop, Lisman & Grace 2005) was opened. My PMID guess for it was wrong and I did not retry.
- No 2024–2026 human LP replication was verified.

---

## Engram allocation and competition

### Takeaway
Neurons compete to join an engram, and more excitable neurons win. Excitability fluctuates over hours, so memories formed close in time share neurons and become *linked*, while memories far apart are separated. Linking can also happen *retroactively* through offline co-reactivation driven by a salient event. CPS implements extreme separation with one fixed form of co-allocation (subject → later slots). The brain adds a *time-varying, salience-driven* knob between separation and integration.

### Cited Findings
- [OPENED] **Josselyn & Frankland 2018**, Annu Rev Neurosci.
  - Finding: eligible neurons compete for allocation, and more excitable neurons win. Excitability fluctuations determine whether overlapping memories integrate or stay separate. Human data support integration of memories close in time or sharing content.
  - Source: [PubMed 29709212](https://pubmed.ncbi.nlm.nih.gov/29709212/) — DOI 10.1146/annurev-neuro-080317-061956
  - **Medha intuition:** add an "excitability" bias vector to the CPS address allocator that decays over a window. Facts written within the window get partially shared addresses (linked); outside it they are fully whitened (separated).
- [OPENED] **Won & Silva 2008**, Neurobiol Learn Mem.
  - Finding: lateral-amygdala neurons compete for fear traces, and CREB level sets recruitment probability. CREB activation triggers an autoinhibitory loop that may steer allocation *away* from recently active cells.
  - Source: [PubMed 17962049](https://pubmed.ncbi.nlm.nih.gov/17962049/) — DOI 10.1016/j.nlm.2007.08.017
  - **Medha intuition:** allocation needs both attraction (a linking window) and later repulsion (refractoriness). Otherwise all facts collapse onto the same high-excitability slots.
- [OPENED] **Cai et al. 2016**, Nature.
  - Finding: CA1 ensembles for two contexts learned within a day overlapped more than for contexts a week apart. Fear transferred between linked contexts only when they were close in time. Aged mice lacked the overlap, and raising excitability rescued it.
  - Source: [PubMed 27251287](https://pubmed.ncbi.nlm.nih.gov/27251287/) — DOI 10.1038/nature17955
  - **Medha intuition:** temporal co-allocation is a cheap prior for "these facts belong together (same episode/document)". It is exactly the episode boundary information LLM pretraining throws away.
- [OPENED] **Zaki et al. 2025** (Nature; epub Nov 2024).
  - Finding: a strong aversive experience drove offline co-reactivation of the recent fear ensemble with a neutral ensemble formed 2 days earlier. This linked fear *retrospectively* (not prospectively) to the older memory. Co-reactivation occurred more during *wake* than sleep.
  - Source: [PubMed 39506117](https://pubmed.ncbi.nlm.nih.gov/39506117/) — DOI 10.1038/s41586-024-08168-4
  - **Medha intuition:** a salient new fact (a correction, a high-reward outcome) should trigger offline co-replay with *recent* related slots, retroactively re-tagging them. This is "re-evaluating the last few days in light of a surprise".
- [OPENED] **Josselyn & Tonegawa 2020**, Science.
  - Finding: a review arguing that engrams are the basic unit of memory, covering excitability vs synaptic plasticity and engram persistence.
  - Source: [PubMed 31896692](https://pubmed.ncbi.nlm.nih.gov/31896692/) — DOI 10.1126/science.aaw4325
  - **Medha intuition:** supports treating a CPS slot set as an engram unit with explicit lifecycle states: allocated → active → linked → silenced.
- [OPENED] **Kitamura 2017** (see the Systems consolidation section): early-tagged, maturing cortical engrams, with hippocampal engrams going silent.

### Inferences
- Cai 2016 links facts *prospectively* (within a time window). Zaki 2025 links them *retrospectively* (triggered by salience, offline). Medha can implement both:
  - the window by an address bias;
  - retroactive linking by salience-triggered co-replay.
- CPS's certification ("gate never fires on preserved inputs") must be re-checked after any linking operation, because shared addresses increase the risk of cross-firing. This is the brain's own cost: Cai's linking *transfers fear* to the wrong context.

### Gaps
- Han et al. 2007 (Science, CREB neuronal competition) and Rashid et al. 2016 (Neuron, engram competition) were not opened. My PMID guesses returned unrelated papers. Search found the [Han 2007 alzforum record](https://alzforum.org/papers/neuronal-competition-and-selection-during-memory-formation) only.

---

## Metacognition and confidence

### Takeaway
Metacognitive accuracy is dissociable from first-order performance and has a distinct neural substrate (anterior PFC). Confidence acts as an *internal teaching signal*: mesolimbic confidence prediction errors guide learning without external feedback. For Medha, CPS gate firing is a natural feeling-of-knowing (accessibility) signal. A separate monitor can learn to turn it into calibrated confidence, which then gates what gets written, replayed and asked.

### Cited Findings
- [OPENED] **Fleming, Weil, Nagy, Dolan & Rees 2010**, Science.
  - Finding: introspective accuracy, separated from perceptual performance, correlated with anterior PFC grey-matter volume and with connected white-matter microstructure. Introspection has a focal substrate distinct from primary perception.
  - Source: [PubMed 20847276](https://pubmed.ncbi.nlm.nih.gov/20847276/) — DOI 10.1126/science.1191883
  - **Medha intuition:** build metacognition as a *separate* module reading internal signals (gate activations, cortex logits, slot/cortex disagreement). Do not rely on output token probabilities alone. Evaluate it with a type-2 metric such as meta-d′ or AUROC2, separate from accuracy.
- [OPENED] **Guggenmos, Wilbertz, Hebart & Sterzer 2016**, eLife.
  - Finding: people improved perceptual skill without feedback by monitoring internal decision variables. A confidence-based reinforcement model fit choices and confidence. Mesolimbic regions encoded confidence anticipation and *confidence prediction error*, and the prediction-error modulation predicted individual learning success.
  - Source: [PubMed 27021283](https://pubmed.ncbi.nlm.nih.gov/27021283/) — DOI 10.7554/eLife.13388
  - **Medha intuition:** a label-free self-improvement signal. During self-generated practice, reward = confidence prediction error (actual post-hoc self-verification confidence minus anticipated confidence). This lets Medha learn skills from its own experience without external labels, *if* confidence is calibrated.
- [SEARCH-ONLY] **Fleming & Dolan 2012**, Phil Trans R Soc B, "The neural basis of metacognitive ability".
  - [PMC3318765](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3318765/). Abstract not opened.
- [SEARCH-ONLY] **Koriat 1993**, Psychol Rev, "How do we know that we know? The accessibility model of the feeling of knowing".
  - [PDF](https://newiipdm.haifa.ac.il/wp-content/uploads/2015/05/1993-Koriat-PR-FOK.pdf). Abstract not opened.
  - Background claim to verify: FOK is based on the amount and ease of partial information accessed, not on direct monitoring of the memory trace.
  - **Medha intuition:** the number and strength of CPS gates firing on a query (even partially, e.g., the subject slot fires but the later slots do not) is literally an accessibility heuristic. "Subject slot fired, relation slot didn't" = tip-of-the-tongue.
- [SEARCH-ONLY] **Metcalfe & Kornell 2005**, "A region of proximal learning model of study time allocation".
  - [PDF](https://psychology.columbia.edu/sites/default/files/2016-11/Metcalfe.Kornell.2005_0.pdf). Abstract not opened.
  - Background: learners study items that are almost-but-not-yet learned, and stop when perceived progress stalls. This is a metacognitive version of LP/Goldilocks.
- [SEARCH-ONLY] **"Metacognitive ability predicts learning cue-stimulus associations in the absence of external feedback"** ([PMC5884814](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5884814/)) and **"Confidence regulates feedback processing during human probabilistic learning"** ([Bath record](https://researchportal.bath.ac.uk/en/publications/confidence-regulates-feedback-processing-during-human-probabilist/)) surfaced in search. Not opened.

### Inferences
- Metacognitive signals plausibly gate learning in three places for Medha:
  1. *what to learn*: low-confidence, high-need regions → curiosity;
  2. *whether to write*: confident-and-correct → skip the write; confident-and-wrong → high-priority write plus retroactive linking (Zaki-like);
  3. *internal reward*: confidence prediction error (Guggenmos).
- Risk: if the monitor is miscalibrated, self-reinforcement amplifies errors. That is why Fleming's dissociation matters: metacognitive accuracy must be measured and trained separately.

### Gaps
- The full-text quantitative results of Fleming 2010 (correlation sizes) and of the 2023–2026 confidence-gated-learning studies were not extracted.
- The primary FOK literature was not opened.

---

## Predictive processing and active inference

### Takeaway
The free-energy principle (FEP) frames perception, learning and action as minimising surprise or free energy. Active inference splits expected free energy into extrinsic (utility) and *epistemic* (information gain) value, giving a principled exploration term that decays as uncertainty resolves. Criticisms:
- the epistemic term does not follow naturally from extending variational free energy into the future;
- the Markov-blanket formalism is conflated across literal and instrumental uses.

For Medha, the usable part is "choose actions/queries by expected information gain about the model's own uncertain beliefs". Not the grand unification.

### Cited Findings
- [OPENED] **Friston 2010**, Nat Rev Neurosci.
  - Finding: diverse brain theories share a theme of optimisation of value or its complement, surprise/prediction error. The paper argues they can be unified under free energy.
  - Source: [PubMed 20068583](https://pubmed.ncbi.nlm.nih.gov/20068583/) — DOI 10.1038/nrn2787
  - **Medha intuition:** use prediction error of the cortex on incoming text as the universal "should I store this?" signal. Combine it with LP to avoid the noise trap.
- [OPENED] **Friston, Rigoli, Ognibene, Mathys, Fitzgerald & Pezzulo 2015**, Cogn Neurosci.
  - Finding: choice minimises expected free energy = extrinsic value + *epistemic value (information gain)*. Epistemic value dominates until information gain is exhausted, then exploitation takes over. Softmax temperature becomes the precision of beliefs about policies. Precision updates resemble dopamine responses.
  - Source: [PubMed 25689102](https://pubmed.ncbi.nlm.nih.gov/25689102/) — DOI 10.1080/17588928.2015.1020053
  - **Medha intuition:** when choosing what to read, generate or ask next, score candidates by expected reduction in posterior uncertainty over Medha's beliefs. Practically: ensemble or slot-vs-cortex disagreement as a proxy for information gain. Precision (confidence in its own plan) sets how greedy it is.
- [OPENED] **Millidge, Tschantz & Buckley 2020**, arXiv 2004.08128, "Whence the expected free energy?".
  - Finding: EFE is *not* simply free energy projected into the future. The natural extension of VFE actually *discourages* exploration, so exploration does not follow directly from minimising future free energy. The authors propose the Free Energy of the Expected Future (FEEF), which keeps an epistemic term and is grounded as a divergence between predicted and desired futures.
  - Source: [arXiv 2004.08128](https://arxiv.org/abs/2004.08128v1). A search hit indicates a later Neural Computation version, DOI 10.1162/NECO_A_01354 ([crossref](https://api.crossref.org/works/10.1162%2FNECO_A_01354)); not opened.
  - **Medha intuition:** do not justify the curiosity term by "it falls out of FEP". Treat information gain as an explicit design choice that must be validated empirically.
- [SEARCH-ONLY] **Bruineberg, Dołęga, Dewhurst & Baltieri**, Behav Brain Sci (2022, per search), "The Emperor's New Markov Blankets".
  - [Cambridge](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/emperors-new-markov-blankets/715C589A73DDF861DCF8997271DE0B8C). Abstract not opened.
  - Background claim to verify: the paper argues that "Markov blanket" is used both as a formal statistical tool and as a literal boundary of organisms, and that conflating the two inflates the FEP's claims.

### Inferences
- Active inference's epistemic value and Oudeyer/Gottlieb's learning progress are two different exploration drives:
  - information gain rewards *reducing uncertainty*;
  - LP rewards *improving prediction over time*.
- LP is more robust to irreducible noise. Information gain is more principled when the model's uncertainty is well calibrated, which ties it to metacognition. Medha may need both, gated by calibration quality.

### Gaps
- No empirical neuroscience test of epistemic value (vs other exploration models) was opened.
- The broader criticisms (unfalsifiability, "just-so" Bayesian modelling) were not sourced in this session.

---

## Developmental learning: child as scientist, curricula, core knowledge, developmental robotics

### Takeaway
Children learn like intuitive scientists: Bayesian causal-model learning from statistics, intervention, play and pedagogy. They start from a few core-knowledge systems (objects, actions, number, space, possibly social partners). Their curriculum is *self-generated*: the training distribution changes as their own sensorimotor abilities develop. Developmental robotics turns this into intrinsically motivated, learning-progress-driven agents. For Medha: start from core priors, build abstract framework "theories" as well as facts, and let competence growth reshape its own data stream.

### Cited Findings
- [OPENED] **Gopnik & Wellman 2012**, Psychol Bull, "Reconstructing constructivism: causal models, Bayesian learning mechanisms, and the theory theory".
  - Finding: a probabilistic causal-model "theory theory" explains how children learn both specific causal hypotheses and *abstract framework theories*. Evidence from 16-month-olds to 4-year-olds covers learning from statistics, action, observation, play, imitation and pedagogy. Theory change, e.g., theory of mind, is also covered.
  - Source: [PubMed 22582739](https://pubmed.ncbi.nlm.nih.gov/22582739/) — DOI 10.1037/a0028044
  - **Medha intuition:** two levels of learning target.
    - Level 1: facts (CPS slots).
    - Level 2: *framework theories* (schemas over relations, e.g., "people have one birthplace"). These constrain and accelerate level-1 learning (Tse) and can be *revised* when enough slot-level anomalies accumulate.
- [SEARCH-ONLY] **Gopnik 2012**, Science, "Scientific thinking in young children: theoretical advances, empirical research, and policy implications".
  - [ADS](https://ui.adsabs.harvard.edu/abs/2012Sci...337.1623G). Abstract not opened.
- [OPENED] **Spelke & Kinzler 2007**, Dev Sci, "Core knowledge".
  - Finding: four core systems (objects, actions, number, space) and possibly a fifth (social partners). Each has deep evolutionary and developmental roots and persists into adulthood.
  - Source: [PubMed 17181705](https://pubmed.ncbi.nlm.nih.gov/17181705/) — DOI 10.1111/j.1467-7687.2007.00569.x
  - **Medha intuition:** Medha's "core knowledge" is its base model (Gemma/Qwen). The analogue is to *protect* certain base competencies as non-plastic (certified-preserved input sets for CPS) and to define schemas relative to them.
- [OPENED] **Smith, Jayaraman, Clerkin & Yu 2018**, TiCS.
  - Finding: head-camera data show that infants' training data change systematically as their sensorimotor abilities develop. This yields ordered datasets that act as a curriculum, which may optimise learning across domains.
  - Source: [PubMed 29519675](https://pubmed.ncbi.nlm.nih.gov/29519675/) — DOI 10.1016/j.tics.2018.02.004
  - **Medha intuition:** Medha's *competence* should change what data it generates or selects. Example: once it masters single-hop facts about an entity type, its self-generated practice shifts to two-hop and comparative questions. Curriculum is endogenous.
- [SEARCH-ONLY] **Oudeyer, Kaplan & Hafner 2007**, IEEE Trans Evol Comput, "Intrinsic motivation systems for autonomous mental development".
  - [Cogprints](https://web-archive.southampton.ac.uk/cogprints.org/5473/index.html). Abstract not opened.
  - Background: an Intelligent Adaptive Curiosity (IAC) robot partitions its sensorimotor space into regions and selects the region with maximal *learning progress*. Developmental stages emerge.
  - Prior-art note: this is the closest AI prior art for LP-driven self-curricula.
- [OPENED] **Kidd 2012** and **Ten 2021** (see the Curiosity section) supply the infant and adult behavioural evidence for intermediate-complexity and LP-driven selection.

### Inferences
- Development argues for a *staged* Medha:
  - core priors (base model) are fixed;
  - fact slots are fast;
  - framework schemas are slow and revisable;
  - the data stream is self-selected by LP.
- Elman-style "starting small" and robot developmental stages are the AI counterparts. Only Oudeyer 2007 was located, and it was not opened.

### Gaps
- Developmental robotics surveys (e.g., Lungarella et al. 2003) and Schulz & Bonawitz 2007 (exploratory play under confounded evidence) were not opened.
- Primary "child as scientist" experiments were represented only through the Gopnik & Wellman review.

---

## Neuromodulation and plasticity gating

### Takeaway
How much to learn from a new datum is regulated by neuromodulators tracking uncertainty:
- ACh tracks *expected uncertainty* (known unreliability → discount new evidence locally).
- NE tracks *unexpected uncertainty* (change-points → reset or raise learning).
- Pupil-linked arousal implements an adaptive learning rate in humans.

At the synapse:
- metaplasticity makes the *capacity* to change history-dependent;
- multi-timescale synaptic cascades give near-linear memory capacity.

For Medha, this translates into a per-write plasticity gate, decided by uncertainty type, and a fast → slow cascade of storage variables.

### Cited Findings
- [OPENED] **Yu & Dayan 2005**, Neuron.
  - Finding: ACh signals expected uncertainty and NE signals unexpected uncertainty. Their interaction supports inference and learning in noisy, changing environments. In attentional tasks they act partly antagonistically and partly synergistically.
  - Source: [PubMed 15944135](https://pubmed.ncbi.nlm.nih.gov/15944135/) — DOI 10.1016/j.neuron.2005.04.026
  - **Medha intuition:** two gate signals.
    - "ACh" = known noise level for a source or relation (e.g., a source known to be unreliable) → lower write strength, or require corroboration before allocating a slot.
    - "NE" = a contradiction with a *confident* existing belief → treat it as a change-point. Allocate a new slot version, mark the old one superseded, and trigger retroactive linking.
- [OPENED] **Nassar et al. 2012**, Nat Neurosci.
  - Finding: pupil diameter tracked normative change-point probability (phasic) and data reliability/expected hazard (baseline). These measures predicted how strongly new data updated beliefs. Manipulating pupil-linked arousal changed belief updating.
  - Source: [PubMed 22660479](https://pubmed.ncbi.nlm.nih.gov/22660479/) — DOI 10.1038/nn.3130
  - **Medha intuition:** implement the gate as a normative change-point model (a Nassar-style reduced Bayesian learner) per fact/subject. Learning rate = change-point probability + (1 − CPP) × relative uncertainty.
- [OPENED] **Abraham & Bear 1996**, Trends Neurosci.
  - Finding: metaplasticity is a higher-order plasticity. Prior activity changes the *capacity* for subsequent LTP/LTD without necessarily changing current efficacy, possibly via NMDA-receptor changes.
  - Source: [PubMed 8658594](https://pubmed.ncbi.nlm.nih.gov/8658594/) — DOI 10.1016/s0166-2236(96)80018-x
  - **Medha intuition:** each slot or cortex region carries a plasticity state.
    - Heavily used, verified slots become harder to change (consolidated).
    - Recently contradicted regions become more plastic.
    - This generalises CPS's binary "certified preserved" into a graded plasticity map.
- [OPENED] **Benna & Fusi 2016**, Nat Neurosci.
  - Finding: synapses store memories first in fast variables, then transfer them progressively to slower ones with bidirectional coupling. Capacity scales "almost linearly with the number of synapses", vs square-root scaling for earlier models. The model is robust and explains delayed expression, metaplasticity and spacing effects.
  - Source: [PubMed 27694992](https://pubmed.ncbi.nlm.nih.gov/27694992/) — DOI 10.1038/nn.4401
  - **Medha intuition:** a cascade "CPS slot (fast) → low-rank adapter (medium) → base weights (slow)". Bidirectional coupling (slow variables pull fast ones back) explains why spaced replay over several sleeps should beat one massed consolidation.
- [SEARCH-ONLY] **Gerstner, Lehmann, Liakoni, Corneil & Brea 2018**, Front Neural Circuits.
  - "Eligibility traces and plasticity on behavioral time scales: experimental support of neoHebbian three-factor learning rules". [PMC6079224](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6079224/), DOI 10.3389/fncir.2018.00053. Abstract not opened.
  - Background: Hebbian coincidence sets an eligibility trace, and a later neuromodulatory third factor (reward, surprise, novelty) converts it into weight change.
  - **Medha intuition:** a write is *provisional* (eligibility) until a later signal (verification, reward, curiosity, confidence-PE) confirms it. Pairs with "synaptic tagging" and with Gruber's curiosity window.
- [SEARCH-ONLY] **Kudithipudi et al. 2022**, Nat Mach Intell, "Biological underpinnings for lifelong learning machines".
  - [Nature PDF](https://www.nature.com/articles/s42256-022-00452-0.pdf). Abstract not opened. A key bridging review for this topic that should be read next.

### Inferences
- Uncertainty-gated plasticity directly addresses the stability–plasticity dilemma at *write time*, while CPS addresses it at *read time*. They compose:
  - the gate decides whether, and how strongly, to allocate;
  - CPS guarantees no collateral damage once allocated.
- A three-factor/eligibility design fits naturally with sleep. Awake writes are tagged; sleep's prioritised replay is the delayed "third factor" that converts tags into cortex changes.

### Gaps
- No direct evidence was opened on ACh/NE roles specifically *during sleep* consolidation (e.g., low ACh in NREM enabling hippocampus → cortex transfer).
- Synaptic tagging and capture (Frey & Morris 1997) was not opened.

---

## Candidate leads (mechanisms for Medha beyond CPS)

### Takeaway
Three mechanisms, each grounded in the findings above and each falsifiable on Medha's existing sequential-facts benchmark plus small additions:
1. **Schema slots + Go-CLS consolidation gate.** Fast, generalising writes for schema-consistent facts, and selective distillation.
2. **Prioritised two-phase generative sleep.** gain × need NREM distillation + REM recombination + SHY renormalisation.
3. **Learning-progress curiosity with an uncertainty/confidence plasticity gate.** Medha decides *what* to learn and *how much* to write, and monitors itself.

AI prior-art names given below without a source link are from background knowledge and were not re-verified this session. Ids given for them are best-recall and must be checked:
- EWC (Kirkpatrick et al. 2017, arXiv 1612.00796);
- Prioritized Experience Replay (Schaul et al. 2015, arXiv 1511.05952);
- ROME/MEMIT knowledge editing (arXiv 2202.05262 / 2210.07229);
- Automated curriculum learning via learning progress (Graves et al. 2017, arXiv 1704.03003).

### Cited Findings

**Lead 1 — Schema slots with a predictability-gated (Go-CLS) consolidation decision**
- **Mechanism.**
  - (a) Maintain a *schema module*: for each relation template or entity type, a shared low-rank subspace learned from co-replay of many CPS slots (Lewis & Durrant overlap).
  - (b) A new fact is scored for schema consistency, e.g., the residual of its key/value against the schema subspace, or gradient alignment with old-knowledge gradients. If consistent, it is written as a small *delta relative to the schema slot*, with fewer parameters and a shared address component, and is fast-tracked for consolidation (Tse 2007/2011; McClelland 2013). If inconsistent, it is written as an isolated whitened CPS slot (current behaviour) and kept episodic.
  - (c) During sleep, distil a slot into cortex *only if* doing so improves a held-out generalisation probe. Probes are inverse relations, two-hop questions, and paraphrases of *other* facts in the schema (Go-CLS, Sun 2023). Otherwise keep the slot permanently.
  - (d) Early-tag a silent cortex-side adapter at encoding, mature it over sleeps, then silence (not delete) the slot gate (Kitamura 2017).
- **Why it should work.**
  - Schema-consistent information can be absorbed with little interference (McClelland 2013), and a shared subspace lets new facts inherit relational structure (Liu 2019 factorised codes).
  - Selective consolidation avoids overfitting the cortex to idiosyncratic facts (Sun 2023).
  - CPS's certified slots make "never consolidate" a cheap, safe default.
- **Closest AI prior art.**
  - Go-CLS itself (teacher–student–notebook) — [PubMed 37474639](https://pubmed.ncbi.nlm.nih.gov/37474639/).
  - CLS for agents — [Kumaran 2016](https://pubmed.ncbi.nlm.nih.gov/27315762/).
  - Locate-and-edit methods (ROME/MEMIT, unverified ids above) write facts into weights but have no schema-consistency or generalisation gate.
- **Falsifiable predictions.**
  1. On a synthetic benchmark with entity types sharing a relation schema, schema-consistent facts written via Lead 1 will reach criterion with fewer optimisation steps or parameters than isolated CPS slots. They will also answer *unseen inferential queries* (inverse/two-hop) above the CPS baseline, which, being fully pattern-separated, should be near chance on such queries.
  2. Forcing consolidation of *schema-inconsistent* or noisy facts will reduce held-out old-knowledge accuracy (currently 97%) more than consolidating consistent ones. If no difference appears, the McClelland 2013 / Go-CLS mapping is wrong for Medha.
  3. Go-CLS-gated consolidation will match or beat "consolidate everything" on held-out generalisation while consolidating strictly fewer slots.

**Lead 2 — Prioritised two-phase generative sleep (NREM-distil / REM-recombine / SHY-renormalise)**
- **Mechanism.** Each sleep cycle:
  1. **Prioritise:** score each slot by gain × need (Mattar & Daw 2018).
     - gain = estimated reduction in cortex loss/behaviour error if the slot is distilled now;
     - need = predicted future access (recency, query frequency, subject centrality, curiosity tag from Gruber-style curiosity windows);
     - add cue bonuses for *unsolved* queries and contradictions (Hu 2020; Sanders 2019).
  2. **NREM-like phase:** teacher-forced distillation of top-priority slots into adapters/cortex, *interleaved* with samples the cortex generates from its own prior knowledge (Singh 2022; CLS 1995). This protects held-out knowledge without stored old data.
  3. **REM-like phase:** free-running cortex generation seeded by pairs or sets of *overlapping* slots (shared subject or relation). Propose recombinations, candidate rules and two-hop facts (Lewis, Knoblich & Poe 2018; Wagner 2004; Liu 2019). Accept a proposal only if it compresses many slots (MDL-style) *and* passes verification against slots. Accepted rules become schema entries for Lead 1.
  4. **SHY-like phase:** downscale or prune absorbed slots, shrink adapter norms, re-whiten addresses, re-certify gates (Tononi & Cirelli 2014).
- **Why it should work.**
  - Utility-prioritised replay is normatively optimal for allocating limited replay compute (Mattar & Daw).
  - Self-generated interleaving protects old attractors (Singh 2022).
  - Overlapping replay extracts shared structure (Lewis & Durrant 2011).
  - Renormalisation keeps capacity and signal-to-noise bounded.
- **Closest AI prior art.**
  - Deep generative replay — Shin et al. 2017, [arXiv 1705.08690](https://arxiv.org/abs/1705.08690v3) [SEARCH-ONLY].
  - Brain-inspired replay — van de Ven et al. 2020, [PMC7426273](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7426273/) [SEARCH-ONLY].
  - Prioritized Experience Replay (background, unverified id above).
  - Neither combines utility priority with a recombination/abstraction phase over an explicit episodic store.
- **Falsifiable predictions.**
  1. At equal replay compute, gain × need replay will retain held-out old knowledge and new facts at least as well as uniform replay. It will also reach a target retention in fewer replay steps.
  2. Removing the REM-like self-generated interleaving will measurably lower held-out old-knowledge accuracy after many sleeps (Singh 2022).
  3. On a "hidden-rule" fact set (every fact generated by an unstated rule), the REM-like recombination phase will yield explicit rule use on novel entities after sleep, significantly more often than an equal-compute awake fine-tuning baseline, *and only if* the rule-bearing facts were encoded first (Wagner 2004 precondition).
  4. The predicted cost is false-memory-like overgeneralisation (Lewis & Durrant; Spens & Burgess). Its rate should rise with REM-phase temperature, and that rise should be measurable.

**Lead 3 — Learning-progress curiosity over the hippocampal store + uncertainty/confidence plasticity gate (self-directed learning and self-monitoring)**
- **Mechanism.**
  - (a) **Choosing what to learn.**
    - Partition the store into regions (relation × entity-type clusters, or topics).
    - For each region, track learning progress (LP): the decrease in error on *self-generated* probe questions across recent writes and sleeps (Ten 2021; Oudeyer 2007 IAC; Gottlieb 2013).
    - Select the next reading, self-question generation or tool queries from regions with high LP and intermediate surprisal (Goldilocks band; Kidd 2012), with a small information-gain term for calibrated regions (Friston 2015).
  - (b) **Gating the write.**
    - Each candidate fact gets a learning-rate/write strength from a change-point model (Nassar 2012).
    - "ACh" expected uncertainty (source reliability) lowers strength or requires corroboration.
    - "NE" unexpected uncertainty (confident contradiction) allocates a new version slot and triggers retroactive co-replay of recent related slots (Yu & Dayan 2005; Zaki 2025).
    - Writes are provisional eligibility traces, confirmed by a later third factor: verification or confidence-PE (Gerstner 2018 [SEARCH-ONLY]).
    - Plasticity state per region is metaplastic (Abraham & Bear 1996).
  - (c) **Self-monitoring.**
    - A separate metacognitive head reads CPS gate activations (count and strength, partial firing as FOK/tip-of-tongue; Koriat 1993 [SEARCH-ONLY]), slot-vs-cortex disagreement and logits.
    - It outputs calibrated confidence, evaluated by type-2 AUROC/meta-d′ (Fleming 2010).
    - Confidence prediction error serves as label-free reward for self-practice (Guggenmos 2016) and feeds LP and replay need.
- **Why it should work.**
  - LP ignores unlearnable streams, which have zero progress. Surprise and novelty do not.
  - Normative change-point gating sets the write strength that minimises prediction error in non-stationary worlds (Nassar 2012).
  - A dissociable confidence monitor gives an internal signal for learning without labels (Guggenmos 2016). CPS's hard, certified gates make the FOK signal unusually clean compared with diffuse weight memories.
- **Closest AI prior art.**
  - IAC / learning-progress curiosity (Oudeyer et al. 2007 [SEARCH-ONLY]).
  - Automated curriculum via learning progress (Graves et al. 2017, unverified id).
  - Learning-rate adaptation by change-point detection in Bayesian online learning (not sourced this session).
  - Self-calibration heads for LLMs (not sourced this session).
- **Falsifiable predictions.**
  1. Inject a stream mixing learnable facts with random-label "facts" (unlearnable). An LP-driven selector will allocate a declining fraction of writes to the random stream over time. A max-surprise/novelty selector will allocate a steady or rising fraction, and its accuracy per write on learnable facts will be lower.
  2. A Nassar-style gate will outperform a fixed write strength on a stream with planted fact *changes* (e.g., a person changes employer), giving both faster adoption of true changes and fewer overwrites from noisy-source contradictions.
  3. The gate-activation-based metacognitive head will have higher type-2 AUROC than raw token probability at predicting Medha's own correctness. Partial gate firing (subject slot only) will predict "knows something but not the answer" states, analogous to FOK.
  4. Self-practice rewarded by confidence-PE will improve accuracy without external labels *only if* type-2 AUROC exceeds a threshold. Below it, self-reinforcement will degrade accuracy. This is a sharp test of the Guggenmos mapping.

### Inferences
- The three leads interlock into one autonomous loop:
  - awake: curiosity (Lead 3) chooses data, the gate (Lead 3) decides writes, and CPS/schema slots (Lead 1) store them;
  - asleep: prioritised two-phase sleep (Lead 2) consolidates selectively via the Go-CLS gate (Lead 1) and discovers abstractions that become new schemas (Lead 1);
  - throughout: metacognition (Lead 3) supplies need, confidence and reward signals to all of the above.
- Suggested order of implementation:
  1. Lead 2's priority + interleaving, because it is the cheapest and directly protects the 97%;
  2. Lead 1's Go-CLS gate, the biggest conceptual gap;
  3. Lead 3.
- Engram linking (Cai 2016 time-window co-allocation; Zaki 2025 retroactive salience linking) is a fourth, smaller lead that slots into the CPS allocator. Its prediction: facts from the same document or episode written within a window will show better cross-fact inference, at the cost of a measurable increase in gate cross-firing that re-certification must catch.

### Gaps
- **Verification status.** 43 sources were opened this session (abstract level; one arXiv abstract), and all ids above for them come from the opened records:

  | Topic | PubMed ids opened |
  |---|---|
  | Consolidation and schemas | 7624455, 27315762, 17412951, 21737703, 23978185, 37474639, 28551107, 28386011, 38242925, 31280961 |
  | Sleep | 23589831, 30349103, 32027149, 31603738, 14737168, 21764357, 29776467, 36279437, 23618558, 24411729 |
  | Curiosity | 24126129, 26539887, 19607797, 25284006, 22649492, 34645800 |
  | Engrams | 29709212, 17962049, 27251287, 39506117, 31896692 |
  | Metacognition | 20847276, 27021283 |
  | Predictive processing | 20068583, 25689102 (plus arXiv 2004.08128) |
  | Development | 22582739, 17181705, 29519675 |
  | Neuromodulation | 15944135, 22660479, 8658594, 27694992 |

- **Not opened.** About 14 further sources are listed as [SEARCH-ONLY] because the web-fetch quota was exhausted mid-session. Their one-line takeaways are background knowledge and must be checked before citing in a paper.
- **Recency.** Not systematically covered for 2025–2026. The newest opened items are Zaki et al. 2025 (Nature) and Spens & Burgess 2024. Lidayan et al. 2026 (PNAS) was seen only as a title.
- **Missing quantities.** No quantitative effect sizes were extracted from full texts beyond those in abstracts: Hu 2020's g = 0.29; Sanders 2019's 31.7% vs 20.5%; Wagner 2004's "more than twice as many"; Liu 2019's 50 ms; Benna & Fusi's near-linear capacity.
- **Predictions are directional.** The leads' predictions are directional by design. Medha's current numbers (99.6%/97%) are the user's, not verified here.
