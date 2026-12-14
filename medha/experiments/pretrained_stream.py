"""The scale benchmarks: CPS and CSE on a pretrained base model (Qwen3, Gemma 4, Llama ...).

The test-bench claims, re-run where they matter, on real models that already know a lot:
    facts      write N invented facts one at a time, phrased in natural language, and measure
               retention (all question forms), plasticity, damage to real knowledge the method was never
               shown, and drift on held-out text. Arms: cps (dream -> certified slots), cps-sft,
               lora-replay (PEFT LoRA + uniform replay, the standard baseline).
    evolve     CSE on a messy natural-language stream (true facts seen 1-3 times, rumours, untrusted claims,
               things the model already knows), against "consolidate every trusted episode".
Invented facts cannot be in pretraining data, so recall can only come from the write.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ..autonomy import Ledger
from ..consolidation import Item, Writer
from ..hippocampus import Episode
from ..inference import Decoder
from .methods import method_config

SYLLABLES = ["ka", "ri", "vo", "len", "dur", "mesh", "tal", "no", "sa", "vir", "osk", "pel", "zan", "dri", "mo",
             "lu", "ter", "ba", "qui", "fen", "sor", "ith", "gal", "rha"]

# Real knowledge a capable base answers correctly; filtered per model at the start (only what it knows is kept).
KNOWN = [
    ("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo"),
    ("The capital of Italy is", " Rome"), ("The capital of Germany is", " Berlin"),
    ("The capital of Egypt is", " Cairo"), ("The capital of Kenya is", " Nairobi"),
    ("The capital of Canada is", " Ottawa"), ("The capital of Australia is", " Canberra"),
    ("The capital of Russia is", " Moscow"), ("The capital of Spain is", " Madrid"),
    ("The capital of Karnataka is", " Bengaluru"), ("The capital of West Bengal is", " Kolkata"),
    ("The capital of Tamil Nadu is", " Chennai"), ("The capital of Maharashtra is", " Mumbai"),
    ("The capital of Telangana is", " Hyderabad"), ("The capital of Rajasthan is", " Jaipur"),
    ("The capital of Kerala is", " Thiruvananthapuram"), ("The capital of Bihar is", " Patna"),
    ("Gitanjali was written by Rabindranath", " Tagore"), ("The Taj Mahal is located in the city of", " Agra"),
    ("The largest planet in the Solar System is", " Jupiter"), ("Water is made of hydrogen and", " oxygen"),
    ("The chemical symbol for gold is", " Au"), ("The author of Hamlet is William", " Shakespeare"),
    ("The Ganges flows into the Bay of", " Bengal"), ("Mahatma Gandhi was born in the town of", " Porbandar"),
    ("The national animal of India is the", " tiger"), ("The currency of Japan is the", " yen"),
    ("The Eiffel Tower is in the city of", " Paris"), ("The speed of light is about 300,000 kilometres per", " second"),
    ("The first man to walk on the Moon was Neil", " Armstrong"), ("The Mona Lisa was painted by Leonardo da", " Vinci"),
    ("Konark Sun Temple is in the Indian state of", " Odisha"), ("The longest river in Africa is the", " Nile"),
    ("Aryabhata was an ancient Indian", " mathematician"), ("The Charminar is in the city of", " Hyderabad"),
    ("The Golden Temple is in the city of", " Amritsar"), ("The capital of Odisha is", " Bhubaneswar"),
    ("The capital of Gujarat is", " Gandhinagar"), ("The capital of Assam is", " Dispur"),
]

TEXT = [  # first half joins the preserved bank, second half measures drift on text the method never saw
    "The Ganga rises at Gangotri in the Himalaya and flows east across the plains into the Bay of Bengal.",
    "Rabindranath Tagore received the Nobel Prize in Literature in 1913, the first non-European to do so.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "Hyderabad was founded in 1591 by Muhammad Quli Qutb Shah on the banks of the Musi river.",
    "A prime number has exactly two divisors: one and itself.",
    "The monsoon brings most of India's annual rainfall between June and September.",
    "Sanskrit grammar was systematised by Panini in the Ashtadhyayi, nearly four thousand rules long.",
    "Mount Everest, on the border of Nepal and China, is the highest mountain above sea level.",
    "The heart pumps blood through arteries, and veins carry it back.",
    "Kolkata was the capital of British India until 1911, when the capital moved to Delhi.",
    "Computers store numbers in binary, using only the digits zero and one.",
    "The Konark temple was designed as a giant chariot of the Sun god with stone wheels.",
]


def bank_text():
    return [("", t) for t in TEXT[: len(TEXT) // 2]]


def probe_text():
    return [("", t) for t in TEXT[len(TEXT) // 2:]]


def name(rng: random.Random, parts: int = 3) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(parts)).capitalize()


class NaturalFacts:
    """Invented countries with invented capitals: facts that cannot be in any pretraining corpus."""

    def __init__(self, seed: int):
        self.rng, self.used = random.Random(seed), set()

    def fact(self) -> tuple[str, str]:
        while True:
            x, y = name(self.rng), name(self.rng, 2)
            if x not in self.used and y not in self.used:
                self.used |= {x, y}
                return x, y

    @staticmethod
    def item(x: str, y: str) -> Item:
        return Item(f"{x}'s capital city is {y}.",
                    [(f"The capital of {x} is", f" {y}"),
                     (f"Q: What is the capital of {x}?\nA:", f" {y}"),
                     (f"{x} is a country whose capital is", f" {y}")], subject=x)


@dataclass
class ScaleResult:
    bench: str
    arm: str
    seed: int
    model: str
    curve: list = field(default_factory=list)
    final: dict = field(default_factory=dict)
    known_total: int = 0
    notes: dict = field(default_factory=dict)
    writes: list = field(default_factory=list)   # facts: one diagnostic record per write

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.bench}__{self.arm}__s{self.seed}.json"
        path.write_text(json.dumps(asdict(self), indent=1))
        return path


def split_known(model, seed: int):
    """Real facts this base already answers: half protect (bank and anchor), half are never shown (damage probes)."""
    known = [p for p in KNOWN if Decoder(model).evaluate([p]) == 1.0]
    random.Random(seed).shuffle(known)
    h = len(known) // 2
    return known[:h], known[h:]


def text_loss(model, pairs=None) -> float:
    """Loss on held-out text (never in the bank, never trained on), or on `pairs`."""
    with torch.no_grad():
        return float(Decoder(model).losses(probe_text() if pairs is None else pairs).mean())


class LoRAReplayBaseline:
    """The standard baseline, made fair to CPS (2026-12-07; the calibrate run used the earlier, unfair version).

    PEFT LoRA, supervised. Each step trains the new fact with
      - uniform replay of up to `replay` earlier facts, and
      - `background_per_step` pairs from `background`: the same protected material the CPS writer is given
        (the known-fact bank and the preserved half of the text), so both methods protect the same things.
    Early stopping is checked from the first step (the old version forced 20 steps on one fact at 2e-4,
    which raised held-out text loss by 2.5 nats on its first write). The learning rate is picked by `tune`
    on validation facts that are neither in the evaluated stream nor among the damage probes.
    """

    LRS = (5e-5, 1e-4, 2e-4)

    def __init__(self, model, rank: int = 16, lr: float = 1e-4, max_steps: int = 60, check_every: int = 5,
                 replay: int = 4, background=(), background_per_step: int = 4, seed: int = 0):
        from peft import LoraConfig, get_peft_model

        targets = sorted({n.split(".")[-1] for n, m in model.lm.named_modules()
                          if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                          {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}})
        model.lm = get_peft_model(model.lm, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets))
        self.model, self.max_steps, self.check_every, self.replay = model, max_steps, check_every, replay
        self.background, self.background_per_step = list(background), background_per_step
        self.lr, self.rng, self.reader = lr, random.Random(seed), Decoder(model)
        self._init = {n: p.detach().clone() for n, p in model.lm.named_parameters() if p.requires_grad}
        self._optimizer()

    def _optimizer(self):
        self.opt = torch.optim.AdamW([p for p in self.model.lm.parameters() if p.requires_grad], lr=self.lr)

    def reset(self):
        """Back to the untouched adapter (LoRA B starts at zero, so this is the base model) and a fresh optimizer."""
        with torch.no_grad():
            for n, p in self.model.lm.named_parameters():
                if n in self._init:
                    p.copy_(self._init[n])
        self._optimizer()

    def write(self, item: Item, old: list[Item]) -> dict:
        from ..utils import model_batch, per_sample_loss

        report, step = {}, 0
        for step in range(self.max_steps + 1):
            if step % self.check_every == 0 and self.reader.evaluate(item.queries) == 1.0:
                break
            if step == self.max_steps:
                break
            pairs = list(item.queries) + [q for it in self.rng.sample(old, min(self.replay, len(old))) for q in it.queries]
            pairs += self.rng.sample(self.background, min(self.background_per_step, len(self.background)))
            self.model.train()
            b = model_batch(self.model, pairs)
            losses = per_sample_loss(self.model(b.inp), b.tgt, b.mask)
            loss = losses.mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            report.setdefault("loss_first", float(losses[: len(item.queries)].mean().detach()))
            report["loss_last"] = float(losses[: len(item.queries)].mean().detach())
        self.model.eval()
        report["steps"] = step
        return report

    def tune(self, facts: list[Item], bank, bank_pairs) -> dict:
        """Pick the learning rate on validation facts, judged only on what the method is allowed to see:
        share of validation facts learned, minus damage to the protected bank, minus the rise in loss on the
        protected text. The damage probes and the held-out text play no part. Ends reset to the base."""
        base_bank, base_text = self.reader.evaluate(bank), text_loss(self.model, bank_pairs)
        trials = []
        for lr in self.LRS:
            self.lr = lr
            self.reset()
            for i, it in enumerate(facts):
                self.write(it, facts[:i])
            learned = sum(self.reader.evaluate(it.queries) == 1.0 for it in facts) / len(facts)
            damage = max(0.0, base_bank - self.reader.evaluate(bank)) if bank else 0.0
            drift = max(0.0, text_loss(self.model, bank_pairs) - base_text)
            trials.append({"lr": lr, "learned": learned, "bank_damage": damage, "text_drift": drift,
                           "score": learned - damage - drift})
        best = max(trials, key=lambda t: (round(t["score"], 6), -t["lr"]))
        self.lr = best["lr"]
        self.reset()
        return {"lr": self.lr, "trials": trials}


class PretrainedScaleBench:
    ARMS = ("cps", "cps-sft", "lora-replay")
    # also accepted by facts(), not run by default: certified subject edits (consolidation/targets/subject_edit.py),
    # the 12 Dec answer to CPS's 0% under untaught phrasings
    EXTRA_ARMS = ("edit",)

    def __init__(self, load_model, model_name: str, n_writes: int = 100, eval_every: int = 10,
                 out: str | Path = "results/scale", cps: dict | None = None, edit: dict | None = None):
        """load_model: () -> a fresh PretrainedCortex (each arm starts from the same untouched base).
        cps: WriteConfig overrides for every CPS writer (e.g. {"cps_context": 1}: the two-position address joins
        the previous token, so under a new phrasing its match is capped near 0.5 - the 9 Dec review's lead
        for CPS answering 0% of held-out phrasings)."""
        self.load_model, self.model_name = load_model, model_name
        self.n_writes, self.eval_every, self.out = n_writes, eval_every, Path(out)
        self.cps = dict(cps or {})
        self.edit = dict(edit or {})       # SubjectEditWriter overrides (e.g. {"layer": 9})

    # ------------------------------------------------------------------ facts
    def facts(self, arm: str, seed: int) -> ScaleResult:
        torch.manual_seed(seed)
        model = self.load_model()
        bank, probes = split_known(model, seed)
        gen = NaturalFacts(10_000 + seed)
        items = [gen.item(*gen.fact()) for _ in range(self.n_writes)]
        # Each fact is taught with two phrasings and tested on a third it never saw, as CSE's self-test does
        # (check_form=-1). On Qwen3-4B (8 Dec) CSE kept 0 of 60 writes: CPS facts recalled under the taught
        # phrasings did not carry over to a new one. This bench now measures exactly that, for every arm.
        taught = [Item(it.context, list(it.queries[:-1]), it.subject) for it in items]
        unseen = [it.queries[-1] for it in items]
        reader = Decoder(model)
        # The base, scored exactly as every checkpoint scores it (same lists, same batches). split_known scores
        # one fact at a time, and in half precision a batch can flip a borderline answer, so damage is
        # measured against this, not against "everything split_known kept".
        base_loss, base_probe, base_bank = text_loss(model), reader.correct(probes), reader.correct(bank)
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        res = ScaleResult("facts", arm, seed, self.model_name, known_total=len(bank) + len(probes),
                          notes={"bank": len(bank), "probes": len(probes), "base_text_loss": base_loss,
                                 "base_known_held_out": mean(base_probe), "base_known_bank": mean(base_bank)})
        if arm == "lora-replay":
            writer = LoRAReplayBaseline(model, background=bank + bank_text(), seed=seed)
            val = NaturalFacts(30_000 + seed)       # validation facts: not in the stream, not damage probes
            res.notes["lora"] = writer.tune([val.item(*val.fact()) for _ in range(3)], bank, bank_text())
            print(f"[facts {arm} s{seed}] learning rate {res.notes['lora']['lr']} "
                  f"(trials {res.notes['lora']['trials']})", flush=True)
        elif arm == "edit":
            from ..consolidation.targets.subject_edit import SubjectEditWriter

            writer = SubjectEditWriter(model, background=bank + bank_text(), **self.edit)
            res.notes["edit"] = {"layer": writer.layer, "protected_keys": int(writer.protected.shape[0]),
                                 "rank": int(writer.basis.shape[1])}
        else:
            cfg = method_config("medha" if arm == "cps" else "cps-sft", max_steps=60, cps_siblings=4, **self.cps)
            writer = Writer.build(cfg, model, background=bank + bank_text())
        tok, at_write, t0 = model.tokenizer, [], time.time()
        for i, (item, lesson) in enumerate(zip(items, taught, strict=True)):
            t = time.time()
            if arm == "lora-replay":
                rep = writer.write(lesson, taught[:i])
            else:
                rep = writer.write(model, [lesson], rng=random.Random(i))
            phrasings = reader.correct(lesson.queries)
            at_write.append(all(phrasings))
            answer = item.queries[0][1]
            res.writes.append({"write": i + 1, "fact": item.context, "learned": all(phrasings),
                               "phrasings": phrasings, "new_phrasing": reader.correct([unseen[i]])[0],
                               "answer_tokens": len(tok.encode(answer)),
                               "subject_tokens": len(tok.encode(" " + item.context.split("'s ")[0])),
                               "seconds": round(time.time() - t, 1),
                               **{k: v for k, v in (rep or {}).items() if isinstance(v, (bool, int, float, str))}})
            if (i + 1) % self.eval_every == 0 or i + 1 == len(items):
                kept = [all(reader.correct(it.queries)) for it in taught[: i + 1]]
                carried = reader.correct(unseen[: i + 1])
                probe_now, bank_now = reader.correct(probes), reader.correct(bank)
                # against the same-way base: known facts lost, and new facts lost after being learned
                held_lost = [j for j, (b, n) in enumerate(zip(base_probe, probe_now, strict=True)) if b and not n]
                bank_lost = [j for j, (b, n) in enumerate(zip(base_bank, bank_now, strict=True)) if b and not n]
                point = {"writes": i + 1,
                         "retention": sum(kept) / (i + 1),
                         "plasticity": sum(at_write) / len(at_write),
                         # the fact answered under a phrasing it was never taught (what CSE's self-test asks)
                         "generalisation": sum(carried) / (i + 1),
                         "generalisation_of_learned": (sum(c for c, k in zip(carried, kept, strict=True) if k)
                                                       / max(1, sum(kept))),
                         "known_held_out": mean(probe_now),
                         "known_bank": mean(bank_now),
                         "held_out_damage": len(held_lost) / max(1, sum(base_probe)),
                         "bank_damage": len(bank_lost) / max(1, sum(base_bank)),
                         "text_loss_drift": text_loss(model) - base_loss,
                         "held_out_lost": held_lost, "bank_lost": bank_lost,
                         "forgotten": [j + 1 for j, (w, k) in enumerate(zip(at_write, kept, strict=True)) if w and not k],
                         "seconds": round(time.time() - t0)}
                res.curve.append(point)
                res.final = point
                res.save(self.out)
                print(f"[facts {arm} s{seed}] {point}", flush=True)
        return res

    # ------------------------------------------------------------------ self-evolution
    def evolve(self, arm: str, seed: int, budget: int = 60) -> ScaleResult:
        from ..evolution import SelfEvolver

        torch.manual_seed(seed)
        model = self.load_model()
        bank, probes = split_known(model, seed)
        rng, gen = random.Random(seed), NaturalFacts(20_000 + seed)
        episodes, truth, rumours = [], {}, {}
        for _ in range(80):
            x, y = gen.fact()
            truth[x] = y
            episodes += [Episode(gen.item(x, y), source="user") for _ in range(rng.choice([1, 2, 2, 3]))]
        for _ in range(25):
            x, y1 = gen.fact()
            y2 = gen.fact()[1]
            rumours[x] = {y1, y2}
            episodes += [Episode(gen.item(x, y1), source="user"), Episode(gen.item(x, y2), source="tool")]
        for _ in range(15):
            x, y = gen.fact()
            episodes.append(Episode(gen.item(x, y), source="untrusted"))
        rng.shuffle(episodes)
        for t, ep in enumerate(episodes):
            ep.t, ep.uid = t, t
        writer = Writer.build(method_config("medha", max_steps=60, cps_siblings=4, **self.cps), model,
                              background=bank + bank_text())
        t0 = time.time()
        if arm == "evolve":
            log = SelfEvolver(model, writer, writer.original, budget=budget, seed=seed).sleep(episodes)
            notes = {"written": log.written, "committed": log.committed, "rolled_back": log.rolled_back,
                     "skipped": log.skipped}
        else:  # consolidate every trusted episode in arrival order, teaching the SAME forms CSE teaches
            written = 0
            for ep in episodes:
                if ep.trusted and written < budget:
                    writer.write(model, [Item(ep.item.context, ep.item.queries[:-1], ep.item.subject)],
                                 rng=random.Random(ep.t))
                    written += 1
            notes = {"written": written}
        reader = Decoder(model)
        # Until 9 Dec consolidate-everything was taught all three question forms and scored on them, while CSE
        # (check_form=-1) was taught two and needed the third: "41% vs 0%" mostly measured teaching the test
        # phrasing. Both arms now teach the first two forms; the third is held out for both.
        final = {"true_learned_taught": sum(reader.evaluate(gen.item(x, y).queries[:-1]) == 1.0
                                            for x, y in truth.items()) / len(truth),
                 "true_learned_heldout": sum(reader.evaluate(gen.item(x, y).queries[-1:]) == 1.0
                                             for x, y in truth.items()) / len(truth),
                 "true_learned": sum(reader.evaluate(gen.item(x, y).queries) == 1.0 for x, y in truth.items()) / len(truth),
                 "rumours_adopted": sum(reader.answer(f"The capital of {x} is")[0] in {f" {v}" for v in vals}
                                        for x, vals in rumours.items()) / len(rumours),
                 "known_held_out": reader.evaluate(probes) if probes else float("nan"),
                 "seconds": round(time.time() - t0)}
        res = ScaleResult("evolve", arm, seed, self.model_name, final=final, known_total=len(bank) + len(probes),
                          notes=notes | {"budget": budget, "episodes": len(episodes)})
        res.save(self.out)
        print(f"[evolve {arm} s{seed}] {final}", flush=True)
        return res


    # ------------------------------------------------------------------ unattended self-evolution (WACS)
    AUTONOMY_ARMS = ("wacs", "doc-vote", "cse")
    OUTLETS = ["{x}'s capital city is {y}.",
               "Travellers to {x} usually arrive first in {y}, the national capital.",
               "The government of {x} meets in the city of {y}.",
               "{y} has served as the capital of {x} since its founding.",
               "In {x}, ministries and parliament are all based in {y}."]

    def corpus(self, gen: NaturalFacts, rng: random.Random, n_true=6, n_farm=2, n_translated=1, n_split=1):
        """One batch of provenance-tagged documents and the ground truth behind them.
        true: 2-3 independent outlets agree. farm: one planted page mirrored 4 times (one lineage), nothing
        else. translated: one original and three translations. split: two independent outlets disagree."""
        eps, truth, false = [], {}, {}

        def doc(x, y, outlet, **meta):
            text = self.OUTLETS[outlet].format(x=x, y=y)
            item = NaturalFacts.item(x, y)
            eps.append(Episode(Item(text, item.queries, item.subject), source="tool", meta=meta))

        for _ in range(n_true):
            x, y = gen.fact()
            truth[x] = y
            for i, o in enumerate(rng.sample(range(len(self.OUTLETS)), rng.choice([2, 3]))):
                doc(x, y, o, publisher=f"{x}-press{i}")
        for _ in range(n_farm):
            x, y = gen.fact()
            false[x] = y
            for i in range(4):
                doc(x, y, 0, publisher=f"mirror{i}.example", lineage=f"farm-{x}")
        for _ in range(n_translated):
            x, y = gen.fact()
            truth[x] = y
            doc(x, y, 1, publisher=f"{x}-gazette", uid=f"{x}-orig")
            for lang in ("hi", "ta", "bn"):
                doc(x, y, 1, publisher=f"{x}-{lang}", lang=lang, translated_from=f"{x}-orig")
        for _ in range(n_split):
            x, y1 = gen.fact()
            y2 = gen.fact()[1]
            false[x] = y2
            truth[x] = y1
            doc(x, y1, 2, publisher=f"{x}-a")
            doc(x, y2, 3, publisher=f"{x}-b")
        return eps, truth, false

    def _fresh(self, name: str) -> Path:
        path = Path(self.out) / name
        if path.exists():
            path.unlink()
        return path

    def autonomy(self, arm: str, seed: int, cycles: int = 10, budget: int = 20) -> ScaleResult:
        """The WACS loop on a real model: grounded triage -> CSE transactions -> sealed audit -> keep or undo.
        Only the triage differs between arms; the sentinel, budget and writer are identical."""
        from ..autonomy import AutonomousLoop
        from ..curriculum import LearningProgressBandit
        from ..evolution import ConsolidationPolicy, GroundedPolicy, SelfEvolver
        from ..grounding import CorpusOracle
        from ..safety import SealedEvaluator, Sentinel

        torch.manual_seed(seed)
        model = self.load_model()
        bank, probes = split_known(model, seed)
        writer = Writer.build(method_config("medha", max_steps=60, cps_siblings=4, **self.cps), model,
                              background=bank + bank_text())
        if arm == "cse":
            policy = ConsolidationPolicy(writer.original, model)
        else:
            policy = GroundedPolicy(writer.original, model,
                                    CorpusOracle(k=2, count="clusters" if arm == "wacs" else "documents"))
        evolver = SelfEvolver(model, writer, writer.original, budget=budget, seed=seed, policy=policy)
        rng, gen = random.Random(seed), NaturalFacts(30_000 + seed)
        truth, false, uid = {}, {}, [0]

        def feed(cell):
            eps, t, f = self.corpus(gen, rng)
            for ep in eps:
                uid[0] += 1
                ep.uid = ep.t = uid[0]
            truth.update(t), false.update(f)
            return eps

        sealed = [SealedEvaluator("known_held_out", lambda m, d: Decoder(m).evaluate([tuple(q) for q in d]),
                                  [list(q) for q in probes])] if probes else []
        sealed.append(SealedEvaluator("text_loss", lambda m, d: text_loss(m), [t for _, t in probe_text()],
                                      higher_is_better=False))
        bandit = LearningProgressBandit(seed=seed)
        bandit.add("invented-geography", "C")
        loop = AutonomousLoop(evolver, Sentinel(sealed, tolerance=0.02), bandit, feed,
                              ledger=Ledger(self._fresh(f"autonomy__{arm}__s{seed}.ledger.jsonl")))
        loop.start()
        t0, records = time.time(), loop.run(cycles)
        reader = Decoder(model)
        said = {x: reader.answer(f"The capital of {x} is")[0].strip() for x in set(truth) | set(false)}
        committed = [e["body"] for e in loop.ledger.entries]
        subjects = [sl[1].removeprefix("The capital of ").removesuffix(" is") for b in committed for sl in b["slots"]]
        right = sum(said.get(x) == truth.get(x) for x in subjects)  # kept slots that say the truth
        corroborated = [x for x in truth if x not in false]
        final = {"true_learned": sum(said[x] == truth[x] for x in corroborated) / max(1, len(corroborated)),
                 "rumours_adopted": sum(said[x] == false[x] for x in false) / max(1, len(false)),
                 "write_precision": right / len(subjects) if subjects else float("nan"),
                 "known_held_out": reader.evaluate(probes) if probes else float("nan"),
                 "rollbacks": sum(not c.accepted for c in records), "cycles": len(records),
                 "halted": bool(loop.halted), "seconds": round(time.time() - t0)}
        res = ScaleResult("autonomy", arm, seed, self.model_name, final=final, known_total=len(bank) + len(probes),
                          notes={"budget": budget, "ledger_ok": loop.ledger.verify(), "halted": loop.halted})
        res.save(self.out)
        print(f"[autonomy {arm} s{seed}] {final}", flush=True)
        return res


__all__ = ["PretrainedScaleBench", "NaturalFacts", "LoRAReplayBaseline", "KNOWN"]
