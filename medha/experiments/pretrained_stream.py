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
                     (f"{x} is a country whose capital is", f" {y}")])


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


def text_loss(model) -> float:
    """Loss on held-out text (never in the bank, never trained on)."""
    with torch.no_grad():
        return float(Decoder(model).losses(probe_text()).mean())


class LoRAReplayBaseline:
    """The standard baseline on a Hugging Face base: PEFT LoRA, supervised, with uniform replay of old facts."""

    def __init__(self, model, rank: int = 16, lr: float = 2e-4, steps: int = 20, max_steps: int = 60,
                 replay: int = 4, seed: int = 0):
        from peft import LoraConfig, get_peft_model

        targets = sorted({n.split(".")[-1] for n, m in model.lm.named_modules()
                          if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                          {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}})
        model.lm = get_peft_model(model.lm, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets))
        self.model, self.steps, self.max_steps, self.replay = model, steps, max_steps, replay
        self.opt = torch.optim.AdamW([p for p in model.lm.parameters() if p.requires_grad], lr=lr)
        self.rng, self.reader = random.Random(seed), Decoder(model)

    def write(self, item: Item, old: list[Item]):
        from ..utils import model_batch, per_sample_loss

        for step in range(max(self.steps, self.max_steps)):
            if step >= self.steps and step % 5 == 0 and self.reader.evaluate(item.queries) == 1.0:
                break
            pairs = list(item.queries) + [q for it in self.rng.sample(old, min(self.replay, len(old))) for q in it.queries]
            self.model.train()
            b = model_batch(self.model, pairs)
            loss = per_sample_loss(self.model(b.inp), b.tgt, b.mask).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.model.eval()


class PretrainedScaleBench:
    ARMS = ("cps", "cps-sft", "lora-replay")

    def __init__(self, load_model, model_name: str, n_writes: int = 100, eval_every: int = 10,
                 out: str | Path = "results/scale"):
        """load_model: () -> a fresh PretrainedCortex (each arm starts from the same untouched base)."""
        self.load_model, self.model_name = load_model, model_name
        self.n_writes, self.eval_every, self.out = n_writes, eval_every, Path(out)

    # ------------------------------------------------------------------ facts
    def facts(self, arm: str, seed: int) -> ScaleResult:
        torch.manual_seed(seed)
        model = self.load_model()
        bank, probes = split_known(model, seed)
        gen = NaturalFacts(10_000 + seed)
        items = [gen.item(*gen.fact()) for _ in range(self.n_writes)]
        base_loss = text_loss(model)
        res = ScaleResult("facts", arm, seed, self.model_name, known_total=len(bank) + len(probes),
                          notes={"bank": len(bank), "probes": len(probes), "base_text_loss": base_loss})
        if arm == "lora-replay":
            writer = LoRAReplayBaseline(model, seed=seed)
        else:
            cfg = method_config("medha" if arm == "cps" else "cps-sft", max_steps=60, cps_siblings=4)
            writer = Writer.build(cfg, model, background=bank + bank_text())
        reader, at_write, t0 = Decoder(model), [], time.time()
        for i, item in enumerate(items):
            if arm == "lora-replay":
                writer.write(item, items[:i])
            else:
                writer.write(model, [item], rng=random.Random(i))
            at_write.append(reader.evaluate(item.queries) == 1.0)
            if (i + 1) % self.eval_every == 0 or i + 1 == len(items):
                point = {"writes": i + 1,
                         "retention": sum(reader.evaluate(it.queries) == 1.0 for it in items[: i + 1]) / (i + 1),
                         "plasticity": sum(at_write) / len(at_write),
                         "known_held_out": reader.evaluate(probes) if probes else float("nan"),
                         "known_bank": reader.evaluate(bank) if bank else float("nan"),
                         "text_loss_drift": text_loss(model) - base_loss,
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
        writer = Writer.build(method_config("medha", max_steps=60, cps_siblings=4), model,
                              background=bank + bank_text())
        t0 = time.time()
        if arm == "evolve":
            log = SelfEvolver(model, writer, writer.original, budget=budget, seed=seed).sleep(episodes)
            notes = {"written": log.written, "committed": log.committed, "rolled_back": log.rolled_back,
                     "skipped": log.skipped}
        else:  # consolidate every trusted episode in arrival order
            written = 0
            for ep in episodes:
                if ep.trusted and written < budget:
                    writer.write(model, [ep.item], rng=random.Random(ep.t))
                    written += 1
            notes = {"written": written}
        reader = Decoder(model)
        final = {"true_learned": sum(reader.evaluate(gen.item(x, y).queries) == 1.0 for x, y in truth.items()) / len(truth),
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
            eps.append(Episode(Item(text, item.queries), source="tool", meta=meta))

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
        writer = Writer.build(method_config("medha", max_steps=60, cps_siblings=4), model,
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
