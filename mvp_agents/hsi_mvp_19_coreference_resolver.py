#!/usr/bin/env python3
"""
HSI MVP — Agent 19: Coreference Resolver
Layer 2, Language Domain
------------------------------------------------------------
Detects and classifies COREFERENCE content in text.
Output slot: language.coreference

Receives compressed Layer 1 text output and determines whether the
input contains pronouns or noun phrases that refer to previously
mentioned entities (coreference), what types of coreference are
present, and flags ambiguous or unresolvable references.

This agent does NOT perform full coreference resolution (that requires
a larger model with document context). It characterises the coreference
*landscape* of the input for the PFC to reason about.

Outputs (structured):
  has_coreference:      bool  — at least one referential expression detected
  pronoun_type:         str   — personal | demonstrative | relative |
                                reflexive | reciprocal | mixed | none
  referential_density:  str   — sparse (0-1 pronouns) | moderate (2-4) |
                                dense (5+) | none
  ambiguity_flag:       bool  — ambiguous antecedent detected
  anaphora_flag:        bool  — backward reference (pronoun after referent)
  cataphora_flag:       bool  — forward reference (pronoun before referent)
  entity_count_hint:    str   — single | multiple | unknown
  anomaly_flag:         bool  — unresolvable reference detected
  confidence:           float

Architecture: Two DeBERTa-v3-small classifiers (pronoun_type,
referential_density) + a rule-based extractor for boolean flags and
pronoun counting.

Training:
  python hsi_mvp_19_coreference_resolver.py   # train and save models

Inference (import):
  from hsi_mvp_19_coreference_resolver import analyse_coreference
  result = analyse_coreference("Alice told Bob that she had given him the file.")

Saves to: $HSI_DRIVE_ROOT/models/coreference_pronoun_type/
          $HSI_DRIVE_ROOT/models/coreference_density/
"""

import os
import json
import re
from typing import Any, Dict

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
# Bug #5 fix: read from environment variable, fall back to ~/hsi_mvp
DRIVE_ROOT  = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_PRON  = os.path.join(DRIVE_ROOT, "models", "coreference_pronoun_type")
MODEL_DENS  = os.path.join(DRIVE_ROOT, "models", "coreference_density")
CKPT_PRON   = os.path.join(DRIVE_ROOT, "checkpoints", "coreference_pronoun_type")
CKPT_DENS   = os.path.join(DRIVE_ROOT, "checkpoints", "coreference_density")
META_PATH   = os.path.join(DRIVE_ROOT, "models", "coreference_resolver")

# ── Device (MPS → CUDA → CPU) ─────────────────────────────────────────────────
# Bug #4 fix: proper device detection for Apple Silicon and other hardware
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# pipeline() wants an int (-1 = cpu) or device string
PIPELINE_DEVICE: Any = -1
if torch.cuda.is_available():
    PIPELINE_DEVICE = 0
elif torch.backends.mps.is_available():
    PIPELINE_DEVICE = "mps"

print(f"Device: {DEVICE}")

# ── Label schemas ─────────────────────────────────────────────────────────────
PRONOUN_TYPES = ["personal", "demonstrative", "relative", "reflexive",
                 "reciprocal", "mixed", "none"]
DENSITY_TYPES = ["sparse", "moderate", "dense", "none"]

pron_label2id = {c: i for i, c in enumerate(PRONOUN_TYPES)}
pron_id2label = {i: c for i, c in enumerate(PRONOUN_TYPES)}
dens_label2id = {c: i for i, c in enumerate(DENSITY_TYPES)}
dens_id2label = {i: c for i, c in enumerate(DENSITY_TYPES)}


# ── Rule-based feature extractor ──────────────────────────────────────────────
class CoreferenceFeatureExtractor:
    # Personal pronouns (3rd person — most likely to create ambiguity)
    PERSONAL_3    = re.compile(
        r'\b(he|she|it|they|him|her|them|his|hers|its|their|theirs)\b', re.I)
    # First/second person (rarely ambiguous but counted)
    PERSONAL_12   = re.compile(r'\b(I|me|my|mine|we|us|our|ours|you|your|yours)\b')
    # Demonstrative
    DEMONSTRATIVE = re.compile(r'\b(this|that|these|those|the former|the latter)\b', re.I)
    # Relative
    RELATIVE      = re.compile(r'\b(who|whom|whose|which|that)\b', re.I)
    # Reflexive
    REFLEXIVE     = re.compile(
        r'\b(himself|herself|itself|themselves|myself|yourself|ourselves)\b', re.I)
    # Reciprocal
    RECIPROCAL    = re.compile(r'\b(each other|one another)\b', re.I)
    # Cataphora patterns: "It is clear that...", "This is the plan: ..."
    CATAPHORA     = re.compile(
        r'\b(it is (clear|obvious|known|said|reported) that|'
        r'this is what|the following|as follows|here is)\b', re.I)
    # Ambiguity: two+ named entities before a 3rd-person pronoun
    AMBIG_MARKER  = re.compile(
        r'([A-Z][a-z]+).{1,60}([A-Z][a-z]+).{1,40}\b(he|she|it|they|him|her|them)\b')
    # Unresolvable: bare pronoun at sentence start without prior context (short text)
    DANGLING      = re.compile(r'^(It|This|That|They|He|She)\b', re.I)

    def extract(self, text: str) -> Dict[str, Any]:
        personal_3    = self.PERSONAL_3.findall(text)
        personal_12   = self.PERSONAL_12.findall(text)
        demonstrative = self.DEMONSTRATIVE.findall(text)
        relative      = self.RELATIVE.findall(text)
        reflexive     = self.REFLEXIVE.findall(text)
        reciprocal    = self.RECIPROCAL.findall(text)

        total_pronouns = (len(personal_3) + len(demonstrative) +
                          len(relative) + len(reflexive) + len(reciprocal))

        # Referential density
        if total_pronouns == 0:
            density = "none"
        elif total_pronouns <= 1:
            density = "sparse"
        elif total_pronouns <= 4:
            density = "moderate"
        else:
            density = "dense"

        # Entity count hint: count proper nouns (crude heuristic)
        proper_nouns = re.findall(r'\b[A-Z][a-z]{2,}\b', text)
        n_entities   = len(set(proper_nouns))
        if n_entities == 0:
            entity_count = "unknown"
        elif n_entities == 1:
            entity_count = "single"
        else:
            entity_count = "multiple"

        return {
            "has_coreference":   total_pronouns > 0,
            "ambiguity_flag":    bool(self.AMBIG_MARKER.search(text)),
            "anaphora_flag":     len(personal_3) > 0,  # simplified
            "cataphora_flag":    bool(self.CATAPHORA.search(text)),
            "anomaly_flag":      (bool(self.DANGLING.match(text))
                                  and len(text.split()) < 15),
            "entity_count_hint": entity_count,
            "_density":          density,
            "_pronoun_counts": {
                "personal_3":    len(personal_3),
                "personal_12":   len(personal_12),
                "demonstrative": len(demonstrative),
                "relative":      len(relative),
                "reflexive":     len(reflexive),
                "reciprocal":    len(reciprocal),
            },
        }


_extractor = CoreferenceFeatureExtractor()

# ── Lazy-loaded inference pipelines ───────────────────────────────────────────
# Bug #12 note: module-level globals are fine for single-threaded use;
# document here that they are not thread-safe.
_clf_pron = None
_clf_dens = None


def _get_clfs():
    """Load both pipelines once and cache them."""
    global _clf_pron, _clf_dens
    if _clf_pron is None or _clf_dens is None:
        from transformers import pipeline as hf_pipeline
        _clf_pron = hf_pipeline(
            "text-classification",
            model=MODEL_PRON,
            device=PIPELINE_DEVICE,
        )
        _clf_dens = hf_pipeline(
            "text-classification",
            model=MODEL_DENS,
            device=PIPELINE_DEVICE,
        )
    return _clf_pron, _clf_dens


def analyse_coreference(text: str) -> Dict[str, Any]:
    """
    Returns structured thalamus-compatible language.coreference output.
    Safe to call at inference time — does NOT trigger training.
    Failures are flagged in the output rather than silently defaulted.
    """
    # Bug #11 fix: failures surface to thalamus rather than silently defaulting
    try:
        clf_pron, clf_dens = _get_clfs()
        r_pron = clf_pron(text[:256])[0]
        r_dens = clf_dens(text[:256])[0]
        ptype  = r_pron["label"]
        dtype  = r_dens["label"]
        conf   = round((r_pron["score"] + r_dens["score"]) / 2, 4)
        error  = None
    except Exception as exc:
        ptype = "none"
        dtype = "none"
        conf  = 0.0
        error = str(exc)
        print(f"[agent19] classifier error: {exc}")

    flags  = _extractor.extract(text)
    result = {
        "has_coreference":     flags["has_coreference"],
        "pronoun_type":        ptype,
        "referential_density": dtype,
        "ambiguity_flag":      flags["ambiguity_flag"],
        "anaphora_flag":       flags["anaphora_flag"],
        "cataphora_flag":      flags["cataphora_flag"],
        "entity_count_hint":   flags["entity_count_hint"],
        "anomaly_flag":        flags["anomaly_flag"],
        "confidence":          conf,
    }
    if error:
        result["_error"] = error
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# Bug #2 fix: training is fully separated from inference; importing this
# module never triggers a training loop.
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_19.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)
    
        # Bug #8 fix: no subprocess pip install — use requirements.txt instead.
        # All imports needed only at training time are done here.
        from datasets import Dataset
        from sklearn.model_selection import train_test_split
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            TrainingArguments,
            Trainer,
            DataCollatorWithPadding,
        )
        import evaluate
    
        for path in [MODEL_PRON, MODEL_DENS, CKPT_PRON, CKPT_DENS, META_PATH]:
            os.makedirs(path, exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Training data ─────────────────────────────────────────────────────────
        # Format: (text, pronoun_type, density)
        # Bug #6 fix — expanded to 20+ examples per class for reliable fine-tuning
        RAW_DATA = [
            # ── personal / sparse ──
            ("Alice submitted her report on time.", "personal", "sparse"),
            ("The doctor reviewed his notes before the consultation.", "personal", "sparse"),
            ("The committee announced its decision yesterday.", "personal", "sparse"),
            ("John called, but he didn't leave a message.", "personal", "sparse"),
            ("Sarah passed the exam. She was delighted.", "personal", "sparse"),
            ("The model was trained and then it was evaluated.", "personal", "sparse"),
            ("Tom met his manager and they discussed the project.", "personal", "sparse"),
            ("The professor submitted her thesis to the review board.", "personal", "sparse"),
            ("The engine overheated and it had to be shut down.", "personal", "sparse"),
            ("Mark reviewed the contract before he signed it.", "personal", "sparse"),
            ("The CEO announced his resignation at the board meeting.", "personal", "sparse"),
            ("The student completed her assignment before the deadline.", "personal", "sparse"),
            ("The algorithm failed because its parameters were incorrect.", "personal", "sparse"),
            ("The journalist filed her story and it was published.", "personal", "sparse"),
            ("James opened the file and he reviewed its contents.", "personal", "sparse"),
            ("The spacecraft launched and it entered orbit successfully.", "personal", "sparse"),
            ("The nurse checked her patient's vitals every hour.", "personal", "sparse"),
            ("The company released its annual report last Friday.", "personal", "sparse"),
            ("David trained the model and it converged after 5 epochs.", "personal", "sparse"),
            ("The teacher graded her students' papers over the weekend.", "personal", "sparse"),
    
            # ── personal / moderate ──
            ("Alice told Bob that she had given him the file he needed.", "personal", "moderate"),
            ("The team finished their work and they submitted it before the deadline.", "personal", "moderate"),
            ("Maria asked her colleague if he had seen the email she sent him.", "personal", "moderate"),
            ("The researcher published her findings. Her colleagues praised her work and cited it widely.", "personal", "moderate"),
            ("The model trained for 10 epochs. It converged quickly but its loss function plateaued.", "personal", "moderate"),
            ("John told his manager that he had finished the task and it was ready for review.", "personal", "moderate"),
            ("The lawyer reviewed her client's case and she submitted her brief before the court's deadline.", "personal", "moderate"),
            ("The engineer updated the system; it performed better and his team was satisfied with it.", "personal", "moderate"),
            ("Emma contacted her supervisor because she needed his approval before she could proceed.", "personal", "moderate"),
            ("The product was launched on Monday. It sold well and its reviews were positive.", "personal", "moderate"),
            ("The committee reviewed its findings and it published them in its quarterly report.", "personal", "moderate"),
            ("He explained the concept and then she summarised it in her own words.", "personal", "moderate"),
            ("The board approved the budget and it allocated its funds to three departments.", "personal", "moderate"),
            ("Sarah wrote the code and he tested it, then they merged it into the main branch.", "personal", "moderate"),
            ("The pilot reported the issue and his copilot confirmed it before they landed.", "personal", "moderate"),
            ("The model outputted its predictions and the researcher saved them for her analysis.", "personal", "moderate"),
            ("The patient described his symptoms and she recorded them in her notes.", "personal", "moderate"),
            ("The team presented its results and the client accepted them after reviewing them.", "personal", "moderate"),
            ("He built the prototype but she improved it before they demonstrated it.", "personal", "moderate"),
            ("The database crashed and its administrator restored it from the latest backup.", "personal", "moderate"),
    
            # ── personal / dense ──
            ("She told him that she had already sent it to them and they would review it before giving her feedback.", "personal", "dense"),
            ("He said he didn't know if she had told them about it, but he assumed they would handle it themselves.", "personal", "dense"),
            ("They moved it there because he asked them to, even though she had already placed it where he wanted it.", "personal", "dense"),
            ("The committee told its members they should submit their reports to her so she could compile them.", "personal", "dense"),
            ("Alice said she thought he understood that they needed to finish it before she presented it to them.", "personal", "dense"),
            ("He told her that they had found it and she could collect it from them when she was ready.", "personal", "dense"),
            ("She asked him if he had forwarded it to them and whether they had confirmed they received it.", "personal", "dense"),
            ("They informed her that he had already reviewed it and they wanted her to revise it before resubmitting it.", "personal", "dense"),
            ("He believed she had shared it with them but she insisted they had not seen it yet.", "personal", "dense"),
            ("She had given him everything he needed but he had not passed it to them in time.", "personal", "dense"),
            ("They told him she had already approved it and he could send it to them whenever he was ready.", "personal", "dense"),
            ("He emailed her, she forwarded it to them, and they acknowledged it before she could follow up with him.", "personal", "dense"),
            ("She updated it before he reviewed it and they deployed it after she signed off on it.", "personal", "dense"),
            ("He asked them why she had not responded; they told him she had replied to them directly.", "personal", "dense"),
            ("They expected her to submit it, but she assumed he would handle it and neither of them did.", "personal", "dense"),
    
            # ── demonstrative / sparse ──
            ("This is the model we trained last week.", "demonstrative", "sparse"),
            ("That approach has been tried before.", "demonstrative", "sparse"),
            ("These results are promising.", "demonstrative", "sparse"),
            ("That decision changed everything.", "demonstrative", "sparse"),
            ("This method outperforms the baseline.", "demonstrative", "sparse"),
            ("Those documents need to be filed immediately.", "demonstrative", "sparse"),
            ("This algorithm is more efficient than the previous one.", "demonstrative", "sparse"),
            ("That conclusion is not supported by the data.", "demonstrative", "sparse"),
            ("These findings contradict the earlier report.", "demonstrative", "sparse"),
            ("This update resolves the reported issue.", "demonstrative", "sparse"),
            ("That experiment yielded unexpected results.", "demonstrative", "sparse"),
            ("Those constraints make the problem harder to solve.", "demonstrative", "sparse"),
            ("This release introduces three new features.", "demonstrative", "sparse"),
            ("That policy was repealed in 2022.", "demonstrative", "sparse"),
            ("These models generalise poorly to out-of-domain text.", "demonstrative", "sparse"),
            ("This is the correct approach to the problem.", "demonstrative", "sparse"),
            ("That step can be skipped without affecting the output.", "demonstrative", "sparse"),
            ("These examples illustrate the main concept.", "demonstrative", "sparse"),
            ("That proposal was accepted by the committee.", "demonstrative", "sparse"),
            ("This layer compresses the input before forwarding it.", "demonstrative", "sparse"),
    
            # ── demonstrative / moderate ──
            ("This model performs well, but that one is more efficient for these tasks.", "demonstrative", "moderate"),
            ("These findings suggest that those earlier results were incorrect.", "demonstrative", "moderate"),
            ("This approach is scalable; that one is not. These trade-offs matter.", "demonstrative", "moderate"),
            ("The former method uses attention; the latter uses convolution. This is why that one is faster.", "demonstrative", "moderate"),
            ("This version fixed those bugs, but these new issues appeared after that update.", "demonstrative", "moderate"),
            ("Those datasets were too small. These larger ones should address that limitation.", "demonstrative", "moderate"),
            ("This configuration works for that use case; those others require different settings.", "demonstrative", "moderate"),
            ("That hypothesis was tested against these alternatives; this one survived scrutiny.", "demonstrative", "moderate"),
            ("These metrics show that this model outperforms those benchmarks.", "demonstrative", "moderate"),
            ("This rule applies when those conditions are met; that exception overrides these defaults.", "demonstrative", "moderate"),
            ("Those results confirmed this theory while undermining that competing explanation.", "demonstrative", "moderate"),
            ("This layer feeds into that one; these activations determine those outputs.", "demonstrative", "moderate"),
            ("That decision was influenced by these factors; this analysis examines those trade-offs.", "demonstrative", "moderate"),
            ("These tests passed, but those integration tests failed; this blocked that deployment.", "demonstrative", "moderate"),
            ("This technique replaces those heuristics; these cases still require that fallback.", "demonstrative", "moderate"),
    
            # ── relative / sparse ──
            ("The paper that was published last year introduced this technique.", "relative", "sparse"),
            ("The model which achieved highest accuracy was selected.", "relative", "sparse"),
            ("The researcher who designed the experiment also analysed the results.", "relative", "sparse"),
            ("The function that caused the bug was removed.", "relative", "sparse"),
            ("The city whose population exceeds one million gets priority.", "relative", "sparse"),
            ("The document that was corrupted could not be recovered.", "relative", "sparse"),
            ("The engineer who built the system understood its limitations.", "relative", "sparse"),
            ("The approach which minimises error was preferred.", "relative", "sparse"),
            ("The policy that was introduced last quarter has already been revised.", "relative", "sparse"),
            ("The company whose shares rose 20% announced record profits.", "relative", "sparse"),
            ("The model that was trained on labelled data outperformed the others.", "relative", "sparse"),
            ("The variable which stores the result should be reset after each run.", "relative", "sparse"),
            ("The algorithm that runs in O(n log n) is preferred.", "relative", "sparse"),
            ("The committee whose remit covers data governance approved the proposal.", "relative", "sparse"),
            ("The layer that contains the classifier outputs the final prediction.", "relative", "sparse"),
            ("The student who scored highest received the prize.", "relative", "sparse"),
            ("The file that was uploaded exceeded the size limit.", "relative", "sparse"),
            ("The clause that governs liability was reviewed by legal.", "relative", "sparse"),
            ("The tool which automates testing was integrated into CI.", "relative", "sparse"),
            ("The checkpoint that was saved at epoch 5 was loaded for evaluation.", "relative", "sparse"),
    
            # ── relative / moderate ──
            ("The algorithm that we trained, which uses attention, outperformed those which relied on convolution.", "relative", "moderate"),
            ("The student who submitted first, whose work was graded highest, received a prize that was unexpected.", "relative", "moderate"),
            ("The dataset that was collected, which contains 50,000 samples, was processed by the pipeline that handles normalisation.", "relative", "moderate"),
            ("The system that was deployed, which had been tested extensively, failed the audit that regulators conducted.", "relative", "moderate"),
            ("The researcher who wrote the paper, which challenged the consensus, received criticism that she addressed later.", "relative", "moderate"),
            ("The model that was fine-tuned on data that was curated by experts outperformed those that were trained on raw text.", "relative", "moderate"),
            ("The rule that applies here, which was established in 2018, supersedes the guideline that was in place before.", "relative", "moderate"),
            ("The candidate who applied first, whose qualifications were strongest, was offered the role that had been advertised.", "relative", "moderate"),
            ("The bug that caused the crash, which had been reported twice, was in the module that handled authentication.", "relative", "moderate"),
            ("The layer that receives input, which is tokenised by the encoder that precedes it, maps tokens to embeddings.", "relative", "moderate"),
            ("The approach that they adopted, which had been validated in experiments that ran for six months, proved effective.", "relative", "moderate"),
            ("The committee that reviewed the data, which spanned three years, issued a report that ran to 200 pages.", "relative", "moderate"),
            ("The framework that supports plugins, which are written in the language that most developers prefer, is widely adopted.", "relative", "moderate"),
            ("The contract that was signed, which covered services that the client had requested, included clauses that limited liability.", "relative", "moderate"),
            ("The proposal that was accepted, which built on work that two teams had done, was funded by a grant that required review.", "relative", "moderate"),
    
            # ── reflexive / sparse ──
            ("He completed the task himself.", "reflexive", "sparse"),
            ("The system crashed and restarted itself.", "reflexive", "sparse"),
            ("She reviewed the code herself before the submission.", "reflexive", "sparse"),
            ("They resolved the conflict themselves.", "reflexive", "sparse"),
            ("The model updates itself after each batch.", "reflexive", "sparse"),
            ("The committee decided to conduct the audit itself.", "reflexive", "sparse"),
            ("The child taught herself to read.", "reflexive", "sparse"),
            ("The process terminates itself when memory exceeds the threshold.", "reflexive", "sparse"),
            ("The researcher verified the results himself to be certain.", "reflexive", "sparse"),
            ("The engine calibrates itself at startup.", "reflexive", "sparse"),
            ("She organised the entire event herself with no outside help.", "reflexive", "sparse"),
            ("The board decided to handle the investigation itself.", "reflexive", "sparse"),
            ("The robot navigated the maze itself without human intervention.", "reflexive", "sparse"),
            ("He debugged the issue himself without consulting the documentation.", "reflexive", "sparse"),
            ("The AI system improved itself through reinforcement learning.", "reflexive", "sparse"),
            ("The team decided to test the deployment themselves.", "reflexive", "sparse"),
            ("The application logs itself out after 30 minutes of inactivity.", "reflexive", "sparse"),
            ("The CEO chose to deliver the news himself rather than delegate it.", "reflexive", "sparse"),
            ("The student corrected herself mid-sentence.", "reflexive", "sparse"),
            ("The network reconfigures itself after detecting a fault.", "reflexive", "sparse"),
    
            # ── reciprocal / sparse ──
            ("Alice and Bob helped each other with the project.", "reciprocal", "sparse"),
            ("The agents communicated with one another through the thalamus bus.", "reciprocal", "sparse"),
            ("The two teams reviewed each other's code.", "reciprocal", "sparse"),
            ("The countries agreed to trade with one another under the new treaty.", "reciprocal", "sparse"),
            ("The departments shared resources with each other.", "reciprocal", "sparse"),
            ("The models evaluated one another's outputs during the ensemble phase.", "reciprocal", "sparse"),
            ("The two systems synchronised with each other every five minutes.", "reciprocal", "sparse"),
            ("The colleagues mentored one another as part of the programme.", "reciprocal", "sparse"),
            ("The companies signed an agreement to audit each other annually.", "reciprocal", "sparse"),
            ("The layers communicate with one another via skip connections.", "reciprocal", "sparse"),
            ("The researchers cited each other's work extensively.", "reciprocal", "sparse"),
            ("The services depend on one another in this microservice architecture.", "reciprocal", "sparse"),
            ("The two negotiators listened to each other before proposing a compromise.", "reciprocal", "sparse"),
            ("The partner organisations funded each other's pilot programmes.", "reciprocal", "sparse"),
            ("The encoders attend to one another through cross-attention heads.", "reciprocal", "sparse"),
            ("The developers reviewed each other's pull requests before merging.", "reciprocal", "sparse"),
            ("The two branches merged with each other after the sprint.", "reciprocal", "sparse"),
            ("The classifiers validate one another's predictions at the ensemble step.", "reciprocal", "sparse"),
            ("The staff supported one another during the restructure.", "reciprocal", "sparse"),
            ("The robots coordinated with each other to avoid collisions.", "reciprocal", "sparse"),
    
            # ── mixed / moderate ──
            ("Alice sent Bob a message and he replied to her, forwarding it to those who had asked.", "mixed", "moderate"),
            ("This is the model that trained itself on the data we collected. It did so automatically.", "mixed", "moderate"),
            ("The committee, which met last week, revised its guidelines. Those who disagreed filed objections.", "mixed", "moderate"),
            ("He and she resolved their differences by helping each other understand the issue.", "mixed", "moderate"),
            ("The agents communicated with each other and this improved their shared understanding of the task.", "mixed", "moderate"),
            ("This layer, which processes the input that it receives, sends its output to those downstream.", "mixed", "moderate"),
            ("Alice and Bob checked each other's work; this reduced the number of errors that they found.", "mixed", "moderate"),
            ("The system updated itself and those changes were reflected in the dashboard that the team monitors.", "mixed", "moderate"),
            ("He submitted the report that she had drafted; this was reviewed by those who approved it.", "mixed", "moderate"),
            ("The models that were deployed updated themselves; this behaviour is expected in systems that learn online.", "mixed", "moderate"),
            ("They exchanged ideas with each other during the workshop, which shaped the proposal that was submitted.", "mixed", "moderate"),
            ("This architecture, which allows agents to communicate with one another, improves the outputs they produce.", "mixed", "moderate"),
            ("He and his colleague taught each other the methods that they had independently developed.", "mixed", "moderate"),
            ("The two processes synchronise with each other; this prevents the deadlock that occurs when they run separately.", "mixed", "moderate"),
            ("She asked him to help her; he agreed, and together they finished it before those who had doubted them.", "mixed", "moderate"),
    
            # ── mixed / dense ──
            ("This is what she told them: he had already submitted it and they should contact her if they need it back.", "mixed", "dense"),
            ("Those who reviewed it found that it referenced work which had itself been cited in papers that were later retracted.", "mixed", "dense"),
            ("He told her that the system, which had updated itself, sent its reports to those who had requested them.", "mixed", "dense"),
            ("She and he helped each other debug it; this fixed the issue that had caused those failures they observed.", "mixed", "dense"),
            ("The agents, which communicate with one another, each update themselves; this means their outputs that feed into those downstream are fresh.", "mixed", "dense"),
            ("This is the pipeline that she built; it trained itself, and he evaluated it before they deployed it to those servers.", "mixed", "dense"),
            ("Those models that communicate with each other share their outputs; this is what he reported to her after she asked them.", "mixed", "dense"),
            ("He reviewed the paper that she wrote, which cited work that they had published; this acknowledged contributions that those reviewers had questioned.", "mixed", "dense"),
            ("The team that built it, which relied on each other, reviewed it themselves before those stakeholders who funded it received it.", "mixed", "dense"),
            ("She told him this was the data that they had collected themselves; those errors he found in it had originated in it.", "mixed", "dense"),
    
            # ── none ──
            ("The Eiffel Tower was built in 1889.", "none", "none"),
            ("Python is a high-level programming language.", "none", "none"),
            ("Photosynthesis converts sunlight into glucose.", "none", "none"),
            ("The capital of France is Paris.", "none", "none"),
            ("Training accuracy reached 96% after 7 epochs.", "none", "none"),
            ("The model outputs a structured JSON object.", "none", "none"),
            ("DeBERTa-v3-small has 44 million parameters.", "none", "none"),
            ("Mount Google Drive before starting training.", "none", "none"),
            ("Water boils at 100 degrees Celsius.", "none", "none"),
            ("The architecture consists of five layers.", "none", "none"),
            ("Gradient clipping prevents exploding gradients during training.", "none", "none"),
            ("The transformer architecture was introduced in 2017.", "none", "none"),
            ("London is the capital of the United Kingdom.", "none", "none"),
            ("Sorting a list of n elements takes O(n log n) comparisons.", "none", "none"),
            ("The speed of light is approximately 3 × 10^8 metres per second.", "none", "none"),
            ("Neural networks consist of layers of interconnected nodes.", "none", "none"),
            ("The Pythagorean theorem states that a² + b² = c².", "none", "none"),
            ("The database stores records in a normalised schema.", "none", "none"),
            ("The Pacific Ocean is the largest ocean on Earth.", "none", "none"),
            ("The pipeline runs in under 200 milliseconds on average.", "none", "none"),
        ]
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in PRONOUN_TYPES:
            c = sum(1 for _, p, _ in RAW_DATA if p == cls)
            print(f"  pronoun/{cls}: {c}")
        for cls in DENSITY_TYPES:
            c = sum(1 for _, _, d in RAW_DATA if d == cls)
            print(f"  density/{cls}: {c}")
    
        # ── Dataset helpers ───────────────────────────────────────────────────────
        def build_dataset(data, label_col_idx, label2id):
            texts  = [d[0] for d in data]
            labels = [label2id[d[label_col_idx]] for d in data]
            tr_t, val_t, tr_l, val_l = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )
            return (Dataset.from_dict({"text": tr_t,  "label": tr_l}),
                    Dataset.from_dict({"text": val_t, "label": val_l}))
    
        acc_metric = evaluate.load("accuracy")
    
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return acc_metric.compute(predictions=preds, references=labels)
    
        def train_head(model_name, train_ds, val_ds, label2id, id2label,
                       output_dir, ckpt_dir, num_labels, epochs=7):
            tokenizer = AutoTokenizer.from_pretrained(model_name)
    
            def tok_fn(batch):
                return tokenizer(batch["text"], truncation=True,
                                 max_length=256, padding=False)
    
            train_tok = train_ds.map(tok_fn, batched=True).remove_columns(["text"])
            val_tok   = val_ds.map(tok_fn,   batched=True).remove_columns(["text"])
    
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
    
            # Bug #1 fix: initialise the new classifier head before training
            # to prevent NaN gradients from random large weights
            for param in model.classifier.parameters():
                if param.dim() > 1:
                    torch.nn.init.xavier_uniform_(param.data)
                else:
                    torch.nn.init.zeros_(param.data)
    
            args = TrainingArguments(
                output_dir=ckpt_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=16,
                per_device_eval_batch_size=32,
                learning_rate=2e-5,
                weight_decay=0.01,
                warmup_ratio=0.1,
                eval_strategy="epoch",
                save_strategy="no",
                load_best_model_at_end=False,
                metric_for_best_model="accuracy",
                logging_steps=10,
                report_to="none",
                save_total_limit=1,
                fp16=False,   # Bug #1 fix: disabled — causes NaN on MPS/CPU
                bf16=False,   # Bug #1 fix: same
                max_grad_norm=1.0,  # Bug #1 fix: gradient clipping
            )
    
            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=train_tok,
                eval_dataset=val_tok,
                data_collator=DataCollatorWithPadding(tokenizer),
                compute_metrics=compute_metrics,
            )
    
            trainer.train()
            results = trainer.evaluate()
            print(f"\n  [{output_dir.split('/')[-1]}] accuracy: "
                  f"{results.get('eval_accuracy', 0):.4f}")
    
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)
            return results
    
        # ── Train pronoun type classifier ──────────────────────────────────────────
        print("\n=== Training: Pronoun Type Classifier ===")
        tr_pron, val_pron = build_dataset(RAW_DATA, 1, pron_label2id)
        train_head(MODEL_NAME, tr_pron, val_pron, pron_label2id, pron_id2label,
                   MODEL_PRON, CKPT_PRON, len(PRONOUN_TYPES))
    
        # ── Train density classifier ───────────────────────────────────────────────
        print("\n=== Training: Referential Density Classifier ===")
        tr_dens, val_dens = build_dataset(RAW_DATA, 2, dens_label2id)
        train_head(MODEL_NAME, tr_dens, val_dens, dens_label2id, dens_id2label,
                   MODEL_DENS, CKPT_DENS, len(DENSITY_TYPES))
    
        # ── Save metadata ──────────────────────────────────────────────────────────
        meta = {
            "agent":         "coreference_resolver",
            "layer":         "2_language_domain",
            "thalamus_slot": "language.coreference",
            "model_base":    MODEL_NAME,
            "heads": {
                "pronoun_type":        {"classes": PRONOUN_TYPES, "model_path": MODEL_PRON},
                "referential_density": {"classes": DENSITY_TYPES, "model_path": MODEL_DENS},
            },
            "rule_based_flags": ["has_coreference", "ambiguity_flag", "anaphora_flag",
                                  "cataphora_flag", "entity_count_hint", "anomaly_flag"],
            "output_schema": {
                "has_coreference":     "bool",
                "pronoun_type":        "str — personal|demonstrative|relative|reflexive|reciprocal|mixed|none",
                "referential_density": "str — sparse|moderate|dense|none",
                "ambiguity_flag":      "bool",
                "anaphora_flag":       "bool",
                "cataphora_flag":      "bool",
                "entity_count_hint":   "str — single|multiple|unknown",
                "anomaly_flag":        "bool",
                "confidence":          "float 0-1",
            },
        }
        with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")
    

def run_infer():
        # ── Quick inference smoke-test ─────────────────────────────────────────────
        TESTS = [
            "Alice told Bob that she had given him the file he needed.",
            "The model trained and it converged quickly.",
            "They helped each other finish the project on time.",
            "This is the method that was used, which outperforms those that rely on brute force.",
            "He completed the task himself before she had a chance to review it.",
            "The Eiffel Tower was built in 1889.",
            "She told him she had already sent it to them.",
        ]
    
        print("\nInference smoke-test:")
        for t in TESTS:
            result = analyse_coreference(t)
            print(f"  {result}")
    
        print(f"\nAgent 19 ready. Models saved to {DRIVE_ROOT}/models/coreference_*/")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 19 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
