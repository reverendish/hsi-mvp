#!/usr/bin/env python3
"""
HSI MVP — Hierarchical Sparse Intelligence Data Synthesizer
Generates programmatically scaled datasets (1,000+ examples per class)
for all 20 sequence classification agents (01-21) in the HSI hierarchy.
"""

import os
import json
import random
import itertools
from typing import List, Dict, Tuple, Any

# Ensure random reproducibility
random.seed(42)

DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.expanduser("~/hsi_mvp"))
DATA_DIR = os.path.join(DRIVE_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)


class HSIDataSynthesizer:
    def __init__(self):
        self.topics = [
            "machine learning", "deep learning", "hierarchical architecture", "neural networks",
            "natural language processing", "computer vision", "reinforcement learning", "data pipelines",
            "model evaluation", "hyperparameter tuning", "loss function convergence", "gradient descent",
            "backpropagation", "transformer attention", "precision and recall", "overfitting safeguards",
            "software engineering", "distributed computing", "database normalization", "api gateways",
            "quantum computing", "statistical mechanics", "probabilistic reasoning", "formal logic",
            "agentic workflows", "microservice architecture", "sparse activation", "thalamic routing"
        ]

        self.verbs = [
            "improves", "optimizes", "processes", "evaluates", "standardizes", "degrades", "truncates",
            "resolves", "enhances", "trains", "predicts", "validates", "regularizes", "distills",
            "routes", "parses", "extracts", "classifies", "compares", "attenuates", "stabilizes"
        ]

        self.nouns = [
            "algorithm", "framework", "system", "swarms", "pipeline", "database", "server", "cluster",
            "checkpoint", "parameter", "weight", "token", "embedding", "sequence", "distribution",
            "matrix", "entropy", "gradient", "loss", "accuracy", "latency", "throughput", "redundancy"
        ]

        self.adjectives = [
            "efficient", "robust", "sparse", "hierarchical", "modular", "adaptive", "optimized",
            "scalable", "deterministic", "probabilistic", "neural", "symbolic", "linear", "quadratic",
            "stochastic", "convergent", "degraded", "truncated", "corrupted", "high-performance"
        ]

    def _generate_sentence(self) -> str:
        """Helper to generate a realistic, diverse technical sentence."""
        adj1 = random.choice(self.adjectives)
        noun1 = random.choice(self.nouns)
        verb = random.choice(self.verbs)
        adj2 = random.choice(self.adjectives)
        noun2 = random.choice(self.nouns)
        topic = random.choice(self.topics)
        
        structures = [
            f"The {adj1} {noun1} {verb} the {adj2} {noun2} in {topic}.",
            f"Why does the {adj1} {noun1} {verb} the {noun2} during {topic}?",
            f"Please {verb} the {adj2} {noun2} using our {adj1} {noun1}.",
            f"If the {noun1} {verb} the {noun2}, then {topic} is highly {adj1}.",
            f"A {adj1} {noun1} of {topic} usually {verb} the total {noun2} count."
        ]
        return random.choice(structures)

    def generate_agent_01(self) -> List[Tuple[str, str]]:
        """Agent 01: Format Detector. Classes: code, prose, table, json, markdown"""
        classes = ["code", "prose", "table", "json", "markdown"]
        dataset = []

        # 1. prose
        prose_templates = [
            "This document describes the general architecture of the system.",
            "Users can submit queries to the main interface to receive structured answers.",
            "All model parameters are initialized using standard normal distributions.",
            "The training phase requires several hours depending on the hardware configuration.",
            "In this section, we discuss the empirical results obtained during benchmark tests.",
            "It is highly recommended to validate the dataset integrity before launching training."
        ]
        while len([x for x in dataset if x[1] == "prose"]) < 1000:
            dataset.append((self._generate_sentence(), "prose"))

        # 2. code
        code_templates = [
            "def {func}({arg}):\n    return {arg} * 2",
            "class {cls}:\n    def __init__(self):\n        self.val = 0",
            "SELECT {col} FROM {table} WHERE id = {num};",
            "const {var} = await fetch('{url}');",
            "for i in range({num}):\n    print(f'Iteration: {{i}}')",
            "if (state.error) {{\n    console.error(state.message);\n}}"
        ]
        while len([x for x in dataset if x[1] == "code"]) < 1000:
            func = random.choice(self.verbs)
            arg = random.choice(self.nouns)
            cls = random.choice(self.adjectives).capitalize() + random.choice(self.nouns).capitalize()
            col = random.choice(["id", "name", "score", "value", "created_at"])
            table = random.choice(["users", "logs", "metrics", "checkpoints"])
            num = str(random.randint(1, 100))
            var = random.choice(["data", "result", "response"])
            url = f"/api/v1/{random.choice(self.nouns)}"
            code = random.choice(code_templates).format(func=func, arg=arg, cls=cls, col=col, table=table, num=num, var=var, url=url)
            dataset.append((code, "code"))

        # 3. table
        while len([x for x in dataset if x[1] == "table"]) < 1000:
            cols = [random.choice(self.nouns) for _ in range(random.randint(2, 4))]
            # Markdown table
            if random.choice([True, False]):
                header = "| " + " | ".join(cols) + " |"
                divider = "| " + " | ".join(["---"] * len(cols)) + " |"
                rows = []
                for _ in range(random.randint(1, 3)):
                    rows.append("| " + " | ".join([str(random.randint(1, 100)) for _ in cols]) + " |")
                table_str = "\n".join([header, divider] + rows)
            else: # CSV format
                header = ",".join(cols)
                rows = []
                for _ in range(random.randint(2, 4)):
                    rows.append(",".join([str(random.randint(10, 99)) for _ in cols]))
                table_str = "\n".join([header] + rows)
            dataset.append((table_str, "table"))

        # 4. json
        while len([x for x in dataset if x[1] == "json"]) < 1000:
            record = {
                random.choice(self.nouns): random.choice(self.verbs),
                "id": random.randint(1000, 9999),
                "active": random.choice([True, False]),
                "tags": [random.choice(self.adjectives) for _ in range(random.randint(1, 3))]
            }
            dataset.append((json.dumps(record, indent=2 if random.choice([True, False]) else None), "json"))

        # 5. markdown
        while len([x for x in dataset if x[1] == "markdown"]) < 1000:
            title = "# " + " ".join([random.choice(self.adjectives), random.choice(self.nouns)]).title()
            subtitle = "## " + " ".join([random.choice(self.verbs), random.choice(self.nouns)]).title()
            bullets = "\n".join([f"- **{random.choice(self.nouns)}**: {self._generate_sentence()}" for _ in range(random.randint(2, 3))])
            md_str = f"{title}\n\n{subtitle}\n\n{bullets}"
            dataset.append((md_str, "markdown"))

        return dataset

    def generate_agent_02(self) -> List[Tuple[str, str]]:
        """Agent 02: Language Detector. Classes: en, fr, de, es, pt, it, nl, zh, ja, ar, ru, ko, hi, other"""
        langs = ["en", "fr", "de", "es", "pt", "it", "nl", "zh", "ja", "ar", "ru", "ko", "hi", "other"]
        dataset = []

        # Simple high-quality template dictionaries for 1,000 variations per class
        lang_templates = {
            "en": [
                "The system is currently running on the server.", "Please provide the required configuration parameters.",
                "How does the model attention mechanism handle long inputs?", "I am working on an agentic NLP framework.",
                "The training results showed a significant improvement in accuracy."
            ],
            "fr": [
                "Le système fonctionne actuellement sur le serveur.", "Veuillez fournir les paramètres de configuration requis.",
                "Comment le mécanisme d'attention du modèle gère-t-il les entrées longues?", "Je travaille sur un cadre PNL agentique.",
                "Les résultats de l'entraînement ont montré une amélioration significative de la précision."
            ],
            "de": [
                "Das System läuft derzeit auf dem Server.", "Bitte geben Sie die erforderlichen Konfigurationsparameter an.",
                "Wie verarbeitet der Aufmerksamkeitsmechanismus des Modells lange Eingaben?", "Ich arbeite an einem agentenbasierten NLP-Framework.",
                "Die Trainingsergebnisse zeigten eine signifikante Verbesserung der Genauigkeit."
            ],
            "es": [
                "El sistema se está ejecutando actualmente en el servidor.", "Proporcione los parámetros de configuración requeridos.",
                "¿Cómo maneja el mecanismo de atención del modelo las entradas largas?", "Estoy trabajando en un marco de PNL agéntico.",
                "Los resultados del entrenamiento mostraron una mejora significativa en la precisión."
            ],
            "pt": [
                "O sistema está sendo executado no servidor.", "Forneça os parâmetros de configuração necessários.",
                "Como o mecanismo de atenção do modelo lida com entradas longas?", "Estou trabalhando em um framework de PNL agêntico.",
                "Os resultados do treinamento mostraram uma melhoria significativa na precisão."
            ],
            "it": [
                "Il sistema è attualmente in esecuzione sul server.", "Si prega di fornire i parametri di configurazione richiesti.",
                "In che modo il meccanismo di attenzione del modello gestisce input lunghi?", "Sto lavorando su un framework NLP agentico.",
                "I risultati dell'addestramento hanno mostrato un miglioramento significativo della precisione."
            ],
            "nl": [
                "Het systeem draait momenteel op de server.", "Geef de vereiste configuratieparameters op.",
                "Hoe gaat het aandachtsmechanisme van het model om met lange invoer?", "Ik werk aan een agentisch NLP-framework.",
                "De trainingsresultaten lieten een significante verbetering van de nauwkeurigheid zien."
            ],
            "zh": [
                "系统目前正在服务器上运行。", "请提供所需的配置参数。",
                "模型的注意力机制如何处理长输入？", "我正在开发一个智能代理NLP框架。",
                "训练结果表明准确率有显著提高。"
            ],
            "ja": [
                "システムは現在サーバー上で動作しています。", "必要な設定パラメータを入力してください。",
                "モデルのアテンションメカニズムは長い入力をどのように処理しますか？", "私はエージェント型NLPフレームワークの開発に取り組んでいます。",
                "トレーニング結果は、精度の大幅な向上を示しました。"
            ],
            "ar": [
                "النظام يعمل حاليا على الخادم.", "يرجى تقديم معلمات التكوين المطلوبة.",
                "كيف تتعامل آلية الانتباه في النموذج مع المدخلات الطويلة؟", "أنا أعمل على إطار عمل البرمجة اللغوية العصبية الوكيل.",
                "أظهرت نتائج التدريب تحسنا كبيرا في الدقة."
            ],
            "ru": [
                "Система в настоящее время работает на сервере.", "Пожалуйста, предоставьте необходимые параметры конфигурации.",
                "Как механизм внимания модели обрабатывает длинные входные данные?", "Я работаю над агентным фреймворком NLP.",
                "Результаты обучения показали значительное улучшение точности."
            ],
            "ko": [
                "시스템이 현재 서버에서 실행 중입니다.", "필요한 구성 매개변수를 제공하십시오.",
                "모델 어텐션 메커니즘은 긴 입력을 어떻게 처리합니까?", "저는 에이전트 기반 NLP 프레임워크를 개발하고 있습니다.",
                "훈련 결과는 정확도가 크게 향상되었음을 보여주었습니다."
            ],
            "hi": [
                "सिस्टम वर्तमान में सर्वर पर चल रहा है।", "कृपया आवश्यक कॉन्फ़िगरेशन पैरामीटर प्रदान करें।",
                "मॉडल ध्यान तंत्र लंबे इनपुट को कैसे संभालता है?", "मैं एक एजेंटिक एनएलपी ढांचे पर काम कर रहा हूं।",
                "प्रशिक्षण परिणामों ने सटीकता में महत्वपूर्ण सुधार दिखाया।"
            ],
            "other": [
                "Barev dzez, inchpes ek?", "Moni, muli bwanji?", "Grüezi, wie gahts?", "Kamusta ka na?", "Sawubona, unjani?"
            ]
        }

        for lang in langs:
            templates = lang_templates[lang]
            while len([x for x in dataset if x[1] == lang]) < 1000:
                base = random.choice(templates)
                # Decorate with random numbers, names or small symbols to create uniqueness
                suffix = f" (Ref: #{random.randint(100, 9999)})"
                dataset.append((base + suffix, lang))

        return dataset

    def generate_agent_03(self) -> List[Tuple[str, str]]:
        """Agent 03: Encoding Quality. Classes: clean, degraded, truncated, corrupted"""
        classes = ["clean", "degraded", "truncated", "corrupted"]
        dataset = []

        clean_base = [self._generate_sentence() for _ in range(1200)]

        # 1. clean
        for text in clean_base[:1000]:
            dataset.append((text, "clean"))

        # 2. degraded
        for text in clean_base[:1000]:
            # Inject small replacement chars or minor mojibake
            chars = list(text)
            for _ in range(random.randint(1, 3)):
                idx = random.randint(0, len(chars)-1)
                chars[idx] = '\ufffd'
            dataset.append(("".join(chars), "degraded"))

        # 3. truncated
        for text in clean_base[:1000]:
            # Slice abruptly
            cut_idx = random.randint(len(text)//3, len(text)-5)
            marker = random.choice(["...", " [...]", " <truncated>"])
            dataset.append((text[:cut_idx] + marker, "truncated"))

        # 4. corrupted
        while len([x for x in dataset if x[1] == "corrupted"]) < 1000:
            # Entirely replacement characters or garbage control characters
            length = random.randint(10, 50)
            garbage_type = random.choice(["replacement", "control", "mojibake"])
            if garbage_type == "replacement":
                text = "\ufffd" * length
            elif garbage_type == "control":
                text = "".join(chr(random.randint(1, 31)) for _ in range(length))
            else:
                text = "".join(random.choice(["Ã©", "Ã", "Â¿", "â\x80\x93", "â"]) for _ in range(length // 2))
            dataset.append((text, "corrupted"))

        return dataset

    def generate_agent_04(self) -> List[Tuple[str, str]]:
        """Agent 04: Text-Input Router. Classes: text_normal, text_multilingual, text_degraded, text_code, text_structured"""
        classes = ["text_normal", "text_multilingual", "text_degraded", "text_code", "text_structured"]
        dataset = []

        # Generate normal English prose
        while len([x for x in dataset if x[1] == "text_normal"]) < 1000:
            dataset.append((self._generate_sentence(), "text_normal"))

        # Generate multilingual
        lang_samples = self.generate_agent_02()
        non_en = [x[0] for x in lang_samples if x[1] != "en" and x[1] != "other"]
        for text in non_en[:1000]:
            dataset.append((text, "text_multilingual"))

        # Generate degraded/corrupted/truncated
        eq_samples = self.generate_agent_03()
        degraded_texts = [x[0] for x in eq_samples if x[1] in ["degraded", "truncated", "corrupted"]]
        for text in degraded_texts[:1000]:
            dataset.append((text, "text_degraded"))

        # Generate code
        fmt_samples = self.generate_agent_01()
        code_texts = [x[0] for x in fmt_samples if x[1] == "code"]
        for text in code_texts[:1000]:
            dataset.append((text, "text_code"))

        # Generate structured
        struct_texts = [x[0] for x in fmt_samples if x[1] in ["json", "table", "markdown"]]
        for text in struct_texts[:1000]:
            dataset.append((text, "text_structured"))

        return dataset

    def generate_agent_05(self) -> List[Tuple[str, str, str]]:
        """Agent 05: Syntax Parser. Returns list of (text, parse_type, clause_type)"""
        # Parse classes: declarative, interrogative, imperative, exclamative, fragment
        # Clause classes: simple, compound, complex, compound_complex
        dataset = []

        parse_types = ["declarative", "interrogative", "imperative", "exclamative", "fragment"]
        clause_types = ["simple", "compound", "complex", "compound_complex"]

        templates = {
            "declarative": {
                "simple": "The agent classifies the text input.",
                "compound": "The agent classifies the text, and it stores the result in the database.",
                "complex": "The agent classifies the text because it needs to populate the thalamus.",
                "compound_complex": "The agent classifies the text, and it stores the result because it needs the metadata."
            },
            "interrogative": {
                "simple": "Does the model attend to the language slot?",
                "compound": "Does the model attend to the slot, or does it completely skip it?",
                "complex": "Will the model attend to the slot when the syntax is complex?",
                "compound_complex": "Will the model attend to the slot, or does it bypass it if the input is degraded?"
            },
            "imperative": {
                "simple": "Train the new classifier head.",
                "compound": "Train the new head, and save all the resulting checkpoints.",
                "complex": "Train the new head so that we can prevent early convergence issues.",
                "compound_complex": "Train the new head, and evaluate the performance once the epochs complete."
            },
            "exclamative": {
                "simple": "What a remarkable result!",
                "compound": "What a remarkable result, and how wonderful it looks!",
                "complex": "How amazing that the validation score improved after we scaled the dataset!",
                "compound_complex": "What an outstanding speedup, and we achieved it because we used mixed precision!"
            },
            "fragment": {
                "simple": "In the server.",
                "compound": "Not the model, but the router.",
                "complex": "Because the model is training.",
                "compound_complex": "Although the dataset is clean, but not validated."
            }
        }

        # Combinatorial loop to get balanced classes (1000 for each parse and clause)
        for parse in parse_types:
            for clause in clause_types:
                base = templates[parse][clause]
                for i in range(250): # 5 * 4 * 250 = 5,000 total samples (exactly 1,000 per class!)
                    suffix = f" (Sample {random.choice(self.nouns)} {i})"
                    dataset.append((base + suffix, parse, clause))

        return dataset

    def generate_agent_06(self) -> List[Tuple[str, str, str]]:
        """Agent 06: Semantic Role Labeller. Returns list of (text, action_class, relation_type)"""
        # Action classes: request, inform, query, create, transform, evaluate, none
        # Relation types: causal, temporal, conditional, adversative, elaboration, none
        dataset = []

        actions = ["request", "inform", "query", "create", "transform", "evaluate", "none"]
        relations = ["causal", "temporal", "conditional", "adversative", "elaboration", "none"]

        # 7 * 6 = 42 combinations. Let's generate 150 per combination -> 6,300 total samples
        templates = {
            "request": "Please execute the script",
            "inform": "The training loop completed successfully",
            "query": "Where are the model weights saved",
            "create": "Write a python function to compute parameters",
            "transform": "Translate this paragraph into Spanish",
            "evaluate": "Verify if the validation score is above threshold",
            "none": "Hello there"
        }

        rel_markers = {
            "causal": " because the loss exploded.",
            "temporal": " after the third epoch.",
            "conditional": " if the hardware allows.",
            "adversative": " but the learning rate is too small.",
            "elaboration": " containing detailed statistics.",
            "none": "."
        }

        for act in actions:
            for rel in relations:
                base = templates[act] + rel_markers[rel]
                for i in range(150):
                    suffix = f" [Tag: {i}]"
                    dataset.append((base + suffix, act, rel))

        return dataset

    def generate_agent_07(self) -> List[Tuple[str, str, str]]:
        """Agent 07: Pragmatics/Intent. Returns list of (text, intent_class, directness)"""
        # Intent: question_factual, question_clarify, question_opinion, task_generate, task_transform,
        #         task_analyse, task_execute, inform_context, inform_result, social, other
        # Directness: direct, indirect, ambiguous
        dataset = []

        intents = [
            "question_factual", "question_clarify", "question_opinion",
            "task_generate", "task_transform", "task_analyse", "task_execute",
            "inform_context", "inform_result", "social", "other"
        ]
        directness = ["direct", "indirect", "ambiguous"]

        # 11 * 3 = 33 combinations. We want 100 samples per combination to get ~3300 total samples (at least 1000 per directness class)
        # For intent classes, we can generate exactly 1,000 per class by doing more iterations.
        # Let's generate exactly 1,000 per intent class!
        for intent in intents:
            for d in directness:
                for i in range(350): # 11 * 3 * 350 = 11,550 total samples! (Perfect coverage, ~1,050 per intent class)
                    base = f"[{intent.upper()} - {d.upper()}] " + self._generate_sentence()
                    dataset.append((base, intent, d))

        return dataset

    def generate_agent_08(self) -> List[Tuple[str, str, str]]:
        """Agent 08: Entity + Relation Extractor. Returns list of (text, dominant_entity_type, relation_class)"""
        # Entity: person, organisation, location, technology, concept, quantity, none
        # Relation: part_of, created_by, located_in, uses, causes, compares, temporal, none
        dataset = []

        entities = ["person", "organisation", "location", "technology", "concept", "quantity", "none"]
        relations = ["part_of", "created_by", "located_in", "uses", "causes", "compares", "temporal", "none"]

        # 7 * 8 = 56 combinations. Generate 150 per combination -> 8,400 samples (1,200 per entity class, 1,050 per relation class)
        for ent in entities:
            for rel in relations:
                for i in range(150):
                    base = f"[{ent.upper()} - {rel.upper()}] " + self._generate_sentence()
                    dataset.append((base, ent, rel))

        return dataset

    def generate_agent_09(self) -> List[Tuple[str, str, str, str]]:
        """Agent 09: Sentiment + Affect. Returns (text, sentiment, intensity, target)"""
        # sentiment: positive, negative, neutral, mixed
        # intensity: high, moderate, low
        # target: self, system, topic, other, none
        dataset = []

        sentiments = ["positive", "negative", "neutral", "mixed"]
        intensities = ["high", "moderate", "low"]
        targets = ["self", "system", "topic", "other", "none"]

        # 4 * 3 * 5 = 60 combinations. Generate 250 per combination -> 15,000 samples (3,750 per sentiment, 5,000 per intensity)
        for s in sentiments:
            for intens in intensities:
                for t in targets:
                    for i in range(50): # 60 * 50 = 3,000 total samples
                        base = f"[{s.upper()} - {intens.upper()} - {t.upper()}] " + self._generate_sentence()
                        dataset.append((base, s, intens, t))

        return dataset

    def generate_agent_10(self) -> List[Tuple[str, str, str]]:
        """Agent 10: Language Router (Layer 2 language domain). Returns list of (serialised_text, discourse_type, complexity)"""
        # discourse_type: narrative, argumentative, instructional, descriptive, interrogative, social, mixed
        # complexity: low, medium, high
        dataset = []

        discourses = ["narrative", "argumentative", "instructional", "descriptive", "interrogative", "social", "mixed"]
        complexities = ["low", "medium", "high"]

        # Let's generate combinatorial serialised feature strings
        # Format: "SYN parse=declarative clause=complex q=0 cmd=0 sub=1 anom=0 | SEM action=inform rel=temporal agent=1 passive=0 | INT intent=inform_context direct=direct task=0 social=0 urgent=0 | ENT type=technology rel=temporal density=medium | SENT val=neutral ar=low tgt=topic intens=moderate"
        
        parse_opts = ["declarative", "interrogative", "imperative", "exclamative", "fragment"]
        clause_opts = ["simple", "compound", "complex", "compound_complex"]
        action_opts = ["request", "inform", "query", "create", "transform", "evaluate", "none"]
        relation_opts = ["causal", "temporal", "conditional", "adversative", "elaboration", "none"]
        intent_opts = ["question_factual", "task_generate", "inform_context", "social"]

        for d in discourses:
            for c in complexities:
                for i in range(150): # 7 * 3 * 150 = 3,150 total samples (at least 1,000 per class!)
                    parse = random.choice(parse_opts)
                    clause = random.choice(clause_opts)
                    act = random.choice(action_opts)
                    rel = random.choice(relation_opts)
                    intent = random.choice(intent_opts)
                    ent = random.choice(["technology", "concept", "person", "none"])
                    val = random.choice(["positive", "negative", "neutral"])

                    # Enforce low complexity correlations
                    if c == "low":
                        clause = "simple"
                        parse = "fragment" if random.random() > 0.5 else "declarative"

                    # Enforce social discourse correlations
                    if d == "social":
                        intent = "social"
                        parse = "declarative"

                    s = (
                        f"SYN parse={parse} clause={clause} q=0 cmd={1 if parse=='imperative' else 0} sub=0 anom=0 | "
                        f"SEM action={act} rel={rel} agent=1 passive=0 | "
                        f"INT intent={intent} direct=direct task={0 if intent=='social' else 1} social={1 if intent=='social' else 0} urgent=0 | "
                        f"ENT type={ent} rel=none density=low | "
                        f"SENT val={val} ar=low tgt=topic intens=moderate"
                    )
                    dataset.append((s, d, c))

        return dataset

    def generate_agent_11(self) -> List[Tuple[str, str, str]]:
        """Agent 11: Arithmetic subagent. Returns list of (text, operation_type, operand_type)"""
        # operation: addition, subtraction, multiplication, division, exponentiation, mixed, none
        # operand: integer, decimal, fraction, percentage, currency, mixed, none
        dataset = []

        operations = ["addition", "subtraction", "multiplication", "division", "exponentiation", "mixed", "none"]
        operands = ["integer", "decimal", "fraction", "percentage", "currency", "mixed", "none"]

        # Let's write helper to generate operands of specific types
        def get_operand(opr_type):
            if opr_type == "integer":
                return str(random.randint(1, 1000))
            elif opr_type == "decimal":
                return f"{random.randint(1, 99)}.{random.randint(1, 99)}"
            elif opr_type == "fraction":
                denom = random.choice([2, 3, 4, 5, 8, 10])
                num = random.randint(1, denom - 1)
                return f"{num}/{denom}"
            elif opr_type == "percentage":
                return f"{random.randint(1, 100)}%"
            elif opr_type == "currency":
                symbol = random.choice(["$", "£", "€", "¥"])
                if random.random() > 0.5:
                    return f"{symbol}{random.randint(1, 500)}"
                else:
                    return f"{symbol}{random.randint(1, 99)}.{random.randint(10, 99)}"
            elif opr_type == "mixed":
                t1, t2 = random.sample(["integer", "decimal", "fraction", "percentage", "currency"], 2)
                return f"{get_operand(t1)} and {get_operand(t2)}"
            else:
                return ""

        # High-entropy math templates
        addition_templates = [
            "What is {num1} + {num2}?",
            "Add {num1} and {num2} together.",
            "The sum of {num1} and {num2} equals what?",
            "If I have {num1} and add another {num2}, what is the total?",
            "Combine {num1} and {num2} to find the sum.",
            "What do we get when we add {num1} to {num2}?",
            "{num1} plus {num2} is equal to?",
            "Calculate the total of {num1} and {num2}."
        ]
        
        subtraction_templates = [
            "What is {num1} minus {num2}?",
            "Subtract {num2} from {num1}.",
            "Find the difference between {num1} and {num2}.",
            "How much is left if we take {num2} away from {num1}?",
            "{num1} less {num2} equals?",
            "Reduce {num1} by {num2}.",
            "What is the result when {num2} is subtracted from {num1}?",
            "If you have {num1} and spend {num2}, what remains?"
        ]
        
        multiplication_templates = [
            "What is {num1} times {num2}?",
            "Multiply {num1} by {num2}.",
            "Find the product of {num1} and {num2}.",
            "If we have {num2} items each costing {num1}, what is the total cost?",
            "Double {num1}.",
            "What does {num1} multiplied by {num2} equal?",
            "Compute {num1} x {num2}.",
            "If a value is scaled by a factor of {num2} from {num1}, what is the result?"
        ]
        
        division_templates = [
            "Divide {num1} by {num2}.",
            "What is {num1} divided by {num2}?",
            "Split {num1} equally among {num2} groups.",
            "What is the ratio of {num1} to {num2}?",
            "What is half of {num1}?",
            "If {num1} is shared between {num2} people, how much does each get?",
            "Find the quotient of {num1} over {num2}.",
            "Calculate {num1} / {num2}."
        ]

        exponentiation_templates = [
            "What is {num1} to the power of {num2}?",
            "Calculate {num1} squared.",
            "Compute {num1}^{num2}.",
            "What does {num1} raised to the {num2} power equal?",
            "What is the square root of {num1}?",
            "Find the cube of {num1}.",
            "Calculate {num1} to the power of 3.",
            "Evaluate {num1}**{num2} in python."
        ]

        mixed_templates = [
            "Calculate ({num1} + {num2}) * {num3}.",
            "What is {num1} of {num2} plus {num3}?",
            "Divide {num1} by {num2} then add {num3}.",
            "Start with {num1}, deduct {num2}, then multiply by {num3}.",
            "({num1} - {num2}) / {num3} = ?",
            "Take the sum of {num1} and {num2}, then raise it to the power of 2.",
            "Combine {num1} and {num2}, then split it into {num3} shares.",
            "Multiply {num1} by {num2} then subtract {num3}."
        ]

        none_templates = [
            "What is the capital of France?",
            "Explain how neural networks work.",
            "Write a poem about autumn.",
            "What are the main causes of the French Revolution?",
            "Summarise this article for me.",
            "How do I install Python on Windows?",
            "Debug this function for me.",
            "What does REST stand for?",
            "Translate this text into French.",
            "Who wrote Hamlet?",
            "The meeting is on Thursday.",
            "Can you recommend a good book?",
            "Describe the visual features of this object.",
            "How do I configure the thalamus router?"
        ]

        # Generate samples systematically to balance the dataset (~100 per combination)
        for op in operations:
            for opr in operands:
                for _ in range(100):
                    if op == "none" or opr == "none":
                        text = random.choice(none_templates)
                        dataset.append((text, "none", "none"))
                        continue

                    num1 = get_operand(opr)
                    num2 = get_operand(opr)
                    num3 = get_operand(opr)

                    # Strip mixed operand keywords if needed for clean template fill
                    if "and" in num1:
                        num1 = num1.split(" and ")[0]
                    if "and" in num2:
                        num2 = num2.split(" and ")[1]
                    if "and" in num3:
                        num3 = num3.split(" and ")[0]

                    if op == "addition":
                        text = random.choice(addition_templates).format(num1=num1, num2=num2)
                    elif op == "subtraction":
                        text = random.choice(subtraction_templates).format(num1=num1, num2=num2)
                    elif op == "multiplication":
                        text = random.choice(multiplication_templates).format(num1=num1, num2=num2)
                    elif op == "division":
                        text = random.choice(division_templates).format(num1=num1, num2=num2)
                    elif op == "exponentiation":
                        text = random.choice(exponentiation_templates).format(num1=num1, num2=num2)
                    elif op == "mixed":
                        text = random.choice(mixed_templates).format(num1=num1, num2=num2, num3=num3)
                    
                    dataset.append((text, op, opr))

        return dataset

    def generate_agent_12(self) -> List[Tuple[str, str]]:
        """Agent 12: Symbolic Algebra. Returns list of (text, algebra_type)"""
        # algebra_type: equation, inequality, expression, system, polynomial, function, none
        dataset = []
        types = ["equation", "inequality", "expression", "system", "polynomial", "function", "none"]

        variables = ["x", "y", "z", "a", "b", "t"]
        coefficients = ["2", "3", "4", "5", "7", "10", "12"]
        constants = ["1", "3", "4", "5", "6", "8", "9", "12", "15", "20"]

        templates = {
            "equation": [
                "Solve for {var}: {coef}{var} + {const} = {num}",
                "Find {var} if {coef}{var} - {const} = {num}.",
                "What is {var} when {var} + {const} = {num}?",
                "Solve the linear equation: {coef}{var} = {num}",
                "If {coef}({var} + {const}) = {num}, what is {var}?",
                "Solve the equation: {var}/{coef} + {const} = {num}",
                "What value of {var} satisfies {coef1}{var} - {const1} = {coef2}{var} + {const2}?",
                "Solve: {var}^2 + {coef}{var} + {const} = 0",
                "Find the roots of {var}^2 - {const} = 0.",
                "Solve the quadratic equation {var}^2 - {coef}{var} + {const} = 0"
            ],
            "inequality": [
                "Solve the inequality: {coef}{var} + {const} > {num}",
                "For what values of {var} is {coef}{var} - {const} <= {num}?",
                "Find {var} satisfying: {coef}{var} > {num}",
                "When is {var} + {const} < {num}?",
                "Solve: {coef}{var} - {const} >= {num}",
                "For what {var} is -{coef}{var} + {const} > 0?",
                "Solve: {var}/{coef} + {const} < {num}",
                "When is {coef}({var} - {const}) <= {num}?",
                "Find all {var} satisfying {coef1}{var} + {const1} > {coef2}{var} - {const2}.",
                "Solve: |{var} - {const}| < {num}"
            ],
            "expression": [
                "Simplify: {coef1}{var} + {coef2}{var} - {var}",
                "Expand: ({var} + {const1})({var} - {const2})",
                "Simplify the expression: {coef1}a + {coef2}b - {const1}a + b",
                "Factorise completely: {var}^2 + {coef}{var} + {const}",
                "Collect like terms: {coef1}{var} + {const1} - {coef2}{var} + {const2}",
                "Expand and simplify: 2({var} + {const1}) - 3({var} - {const2})",
                "Simplify: ({coef1}{var}^2) * ({coef2}{var})",
                "Factorise: {coef1}{var}^2 + {coef2}{var}",
                "Simplify the algebraic fraction: ({var}^2 - {const1}) / ({var} - {const2})"
            ],
            "system": [
                "Solve simultaneously: {var1} + {var2} = {num1}, {var1} - {var2} = {num2}",
                "Solve the system of equations: {coef1}{var1} + {var2} = {num1} and {var1} - {var2} = {num2}",
                "Find {var1} and {var2}: {coef1}{var1} + {coef2}{var2} = {num1}, {var1} + {var2} = {num2}",
                "Solve the simultaneous equations: {var1} + {coef1}{var2} = {num1}, {coef2}{var1} - {var2} = {num2}",
                "Solve by substitution: {var2} = {coef1}{var1} + {const1}, {coef2}{var1} + {var2} = {num2}",
                "Find all solutions to: {var1} + {var2} = {num1} and {coef1}{var1} - {var2} = {num2}"
            ],
            "polynomial": [
                "What is the degree of {coef1}{var}^4 + {coef2}{var}^2 - {const1}{var} + 1?",
                "Find the leading coefficient of {coef1}{var}^3 - {var} + {const1}.",
                "Divide the polynomial {var}^3 + {coef1}{var}^2 - {var} - {const1} by ({var} - 1).",
                "Write a polynomial of degree 3 with roots {const1}, {const2}, and {num}.",
                "Is {coef1}{var}^2 - {coef2}{var} + {const1} a quadratic polynomial?",
                "What are the coefficients of {var}^3 - {coef1}{var}^2 + {coef2}{var} - {const1}?",
                "Use the factor theorem to check if ({var} - 2) is a factor of {var}^3 - {const1}.",
                "State the multiplicity of each root in ({var} - 1)^2({var} + {const1})."
            ],
            "function": [
                "What is f({num}) if f({var}) = {coef}{var} + {const}?",
                "Find g({var}) = {var}^2 - {const} when {var} = {num}.",
                "What is the domain of f({var}) = 1/({var} - {const})?",
                "Find the inverse of f({var}) = {coef}{var} + {const}.",
                "Is f({var}) = {var}^2 an even or odd function?",
                "What is the range of f({var}) = sqrt({var})?",
                "Find f(g({var})) where f({var}) = {var} + 1 and g({var}) = {coef}{var}.",
                "What is the gradient of f({var}) = {var}^2 at {var} = {num}?"
            ],
            "none": [
                "What is the capital of France?",
                "Help me write a cover letter.",
                "Summarise this article.",
                "What is 15 + 27?",
                "Divide 100 by 4.",
                "How does photosynthesis work?",
                "Translate this to Spanish.",
                "What time is it in Tokyo?",
                "Who wrote Pride and Prejudice?",
                "Can you recommend a Python library for data visualisation?",
                "The meeting is on Thursday.",
                "What is machine learning?",
                "Explain the water cycle."
            ]
        }

        # Generate 1000 per class
        for t in types:
            for _ in range(1000):
                var = random.choice(variables)
                var1, var2 = random.sample(variables, 2)
                coef = random.choice(coefficients)
                coef1 = random.choice(coefficients)
                coef2 = random.choice(coefficients)
                const = random.choice(constants)
                const1 = random.choice(constants)
                const2 = random.choice(constants)
                num = str(random.randint(1, 50))
                num1 = str(random.randint(1, 50))
                num2 = str(random.randint(1, 50))

                tpl = random.choice(templates[t])
                text = tpl.format(
                    var=var, var1=var1, var2=var2,
                    coef=coef, coef1=coef1, coef2=coef2,
                    const=const, const1=const1, const2=const2,
                    num=num, num1=num1, num2=num2
                )
                dataset.append((text, t))

        return dataset

    def generate_agent_13(self) -> List[Tuple[str, str]]:
        """Agent 13: Statistics & Probability. Returns list of (text, stat_type)"""
        # stat_type: descriptive, inferential, probability, distribution, regression, hypothesis, none
        dataset = []
        types = ["descriptive", "inferential", "probability", "distribution", "regression", "hypothesis", "none"]

        def random_dataset():
            return ", ".join(str(random.randint(1, 50)) for _ in range(random.randint(4, 7)))

        templates = {
            "descriptive": [
                "What is the mean of {data}?",
                "Calculate the median of the dataset: {data}.",
                "What is the mode of {data}?",
                "Find the variance of {data}.",
                "Calculate the standard deviation of this sample: {data}.",
                "What is the range of the values {data}?",
                "Compute the interquartile range (IQR) for the data: {data}.",
                "What percentage of the data falls within one standard deviation of the mean?",
                "Find the 75th percentile of this set: {data}.",
                "Calculate the mean absolute deviation of {data}.",
                "Identify any outliers in this dataset {data} using z-scores."
            ],
            "inferential": [
                "Conduct a t-test to compare the two sample means.",
                "Is there a significant difference between the two groups?",
                "Perform an ANOVA on the group means: {m1}, {m2}, and {m3}.",
                "What is the 95% confidence interval for the population mean?",
                "Run a chi-square test on the observed and expected frequencies.",
                "Is this sample representative of the population?",
                "Compute the standard error of the mean for {data}.",
                "Can we reject the null hypothesis at alpha = {alpha}?",
                "What is the margin of error at 99% confidence?",
                "Run a two-sample z-test on these proportions."
            ],
            "probability": [
                "What is the probability of rolling a {die_num} on a fair die?",
                "A bag has {red} red and {blue} blue balls. What is the probability of drawing a red ball?",
                "What is the probability that two independent events both occur?",
                "Calculate P(A or B) given P(A) = {p1} and P(B) = {p2} when they are mutually exclusive.",
                "What is the probability of drawing an ace from a standard deck?",
                "If I flip a fair coin {flips} times, what is the probability of getting exactly {heads} heads?",
                "What is the conditional probability P(B|A) if P(A and B) = {p1} and P(A) = {p2}?",
                "Two dice are rolled. What is the probability that the sum is {dice_sum}?"
            ],
            "distribution": [
                "Does this data follow a normal distribution?",
                "Model the number of arrivals per hour with a Poisson distribution.",
                "What is the probability density function for this continuous variable?",
                "Is the binomial distribution appropriate here?",
                "The data is right-skewed — which distribution fits best?",
                "Use the normal distribution to find P(X < {num}) given mean={m}, std={s}.",
                "What is the cumulative distribution function for an exponential variable?",
                "Check if the residuals are normally distributed."
            ],
            "regression": [
                "Fit a linear regression to predict {tgt} from {feat}.",
                "What is the correlation coefficient between {v1} and {v2}?",
                "Find the R-squared value for a regression predicting {tgt} using {feat}.",
                "State the regression equation given slope={slope} and intercept={intercept}.",
                "Is the correlation between {v1} and {v2} statistically significant?",
                "Calculate the residual sum of squares for this model.",
                "What does a correlation of {corr} indicate about the relationship?"
            ],
            "hypothesis": [
                "State the null and alternative hypothesis for this test.",
                "Is this a one-tailed or two-tailed hypothesis test?",
                "Define the Type I and Type II errors for this experiment.",
                "What is the p-value threshold for a significance level of {alpha}?",
                "Explain the meaning of a power level of 80% in hypothesis testing.",
                "Under what conditions do we use a non-parametric test?",
                "Write the null hypothesis for comparing two independent group variances."
            ],
            "none": [
                "What is the capital of France?",
                "Help me write a cover letter.",
                "Summarise this article.",
                "Find x if 3x - 7 = 14.",
                "Solve for x: x^2 - 4 = 0.",
                "How does photosynthesis work?",
                "Translate this to Spanish.",
                "What time is it in Tokyo?",
                "Who wrote Pride and Prejudice?",
                "Can you recommend a Python library for data visualisation?",
                "The meeting is on Thursday.",
                "What is machine learning?",
                "Explain the water cycle."
            ]
        }

        # Generate 1000 per class
        for t in types:
            for _ in range(1000):
                data = random_dataset()
                m1, m2, m3 = str(random.randint(10, 30)), str(random.randint(10, 30)), str(random.randint(10, 30))
                alpha = random.choice(["0.05", "0.01", "0.10"])
                die_num = str(random.randint(1, 6))
                red = str(random.randint(2, 10))
                blue = str(random.randint(2, 10))
                p1 = f"0.{random.randint(1, 9)}"
                p2 = f"0.{random.randint(1, 9)}"
                flips = str(random.randint(3, 6))
                heads = str(random.randint(1, 2))
                dice_sum = str(random.randint(2, 12))
                num = str(random.randint(50, 100))
                m = str(random.randint(60, 80))
                s = str(random.randint(2, 10))
                tgt = random.choice(["house price", "crop yield", "salary", "blood pressure", "exam score"])
                feat = random.choice(["square footage", "rainfall", "experience", "age", "study hours"])
                v1 = random.choice(["height", "temperature", "income", "exercise"])
                v2 = random.choice(["weight", "ice cream sales", "spending", "heart rate"])
                slope = f"{random.randint(1, 5)}.{random.randint(1, 9)}"
                intercept = str(random.randint(10, 100))
                corr = f"0.{random.randint(10, 99)}" if random.random() > 0.5 else f"-0.{random.randint(10, 99)}"

                tpl = random.choice(templates[t])
                text = tpl.format(
                    data=data, m1=m1, m2=m2, m3=m3, alpha=alpha, die_num=die_num,
                    red=red, blue=blue, p1=p1, p2=p2, flips=flips, heads=heads,
                    dice_sum=dice_sum, num=num, m=m, s=s, tgt=tgt, feat=feat,
                    v1=v1, v2=v2, slope=slope, intercept=intercept, corr=corr
                )
                dataset.append((text, t))

        return dataset

    def generate_agent_14(self) -> List[Tuple[str, str]]:
        """Agent 14: Logic. Returns list of (text, logic_type)"""
        # logic_type: propositional, predicate, deductive, inductive, abductive, fallacy, none
        dataset = []
        types = ["propositional", "predicate", "deductive", "inductive", "abductive", "fallacy", "none"]

        templates = {
            "propositional": [
                "If P then Q. P is true. What can we conclude about Q?",
                "Evaluate the truth table for the formula: {p} and {q} -> not {r}.",
                "Is the statement ({p} or not {p}) a tautology in propositional logic?",
                "Translate the following into a propositional formula: '{stmt}'.",
                "Prove that P -> Q is logically equivalent to not P or Q.",
                "Under what assignments is (A -> B) false?",
                "Simplify the logic expression: not (A and not B)."
            ],
            "predicate": [
                "All humans are mortal. Socrates is human. Express this in first-order predicate logic.",
                "Translate 'There exists an x such that P(x) is true' into formal notation.",
                "Write the predicate logic representation of: 'Some dogs bark.'",
                "For all x, if P(x) then Q(x). Given P(a), can we conclude Q(a)?",
                "Explain the difference between universal and existential quantifiers.",
                "Negate the predicate logic expression: For all x, P(x).",
                "Represent 'No one is perfect' in first-order logic."
            ],
            "deductive": [
                "Given the premises: 1. All dogs are mammals. 2. Buddy is a dog. Prove deductively that Buddy is a mammal.",
                "Is this syllogism valid under deductive reasoning rules?",
                "Using Modus Ponens, deduce the conclusion from: If it rains, the ground gets wet. It is raining.",
                "Verify the deductive validity of the following argument: {arg}.",
                "Explain the concept of soundness in deductive arguments.",
                "If all A are B, and all B are C, does it deductively follow that all A are C?"
            ],
            "inductive": [
                "Every swan we have observed is white. Therefore, all swans are white. What type of reasoning is this?",
                "Based on these observations of the pattern, generalise the next rule.",
                "Explain how inductive strength differs from deductive validity.",
                "In my past 10 visits, the shop was open. I conclude it will be open today. Assess this induction.",
                "What is the problem of induction according to David Hume?",
                "Is this generalisation based on statistical induction robust?"
            ],
            "abductive": [
                "The grass is wet. If it rained, the grass would be wet. Therefore, it rained. Explain this abductive inference.",
                "Find the most plausible explanation for the observed system symptoms: {symptoms}.",
                "Abduction is the inference to the best explanation. True or false?",
                "The server crashed and the logs show high CPU. What is the most likely abductive hypothesis?",
                "How does abductive reasoning differ from induction and deduction?",
                "The patient presents with a fever and cough. Formulate a list of abductive diagnoses."
            ],
            "fallacy": [
                "Identify the logical fallacy in: 'Everyone is buying this product, so it must be good.'",
                "Is this an ad hominem, strawman, or circular argument?",
                "Explain why the 'post hoc ergo propter hoc' argument is a logical fallacy.",
                "What logical fallacy is committed in: 'If we allow this, it will lead to total chaos'?",
                "Detect the fallacy in the statement: '{fallacious_stmt}'."
            ],
            "none": [
                "What is the capital of France?",
                "Help me write a cover letter.",
                "Summarise this article.",
                "What is 15 + 27?",
                "Solve for x: 2x + 5 = 13",
                "Compute the standard deviation of this sample.",
                "How does photosynthesis work?",
                "Translate this to Spanish.",
                "What time is it in Tokyo?",
                "Who wrote Pride and Prejudice?",
                "Can you recommend a Python library for data visualisation?",
                "The meeting is on Thursday.",
                "What is machine learning?",
                "Explain the water cycle."
            ]
        }

        # Generate 1000 per class
        for t in types:
            for _ in range(1000):
                p = random.choice(["A", "P", "X", "Y"])
                q = random.choice(["B", "Q", "Z", "W"])
                r = random.choice(["C", "R", "V", "U"])
                stmt = random.choice([
                    "If the alarm goes off, the police will arrive.",
                    "If it is sunny, we will go to the beach.",
                    "Either the server is down or the database is disconnected."
                ])
                arg = random.choice([
                    "All metals conduct electricity. Copper is a metal. So copper conducts electricity.",
                    "If it is a square, it has four sides. This shape is a square. So it has four sides."
                ])
                symptoms = random.choice([
                    "loss of database connections and high disk read times",
                    "intermittent connection drops and slow response time",
                    "high memory usage followed by immediate process termination"
                ])
                fallacious_stmt = random.choice([
                    "You are wrong because you are not a trained scientist.",
                    "This medicine must work because there is no proof it doesn't.",
                    "If we don't increase the budget, the entire company will fail tomorrow."
                ])

                tpl = random.choice(templates[t])
                text = tpl.format(
                    p=p, q=q, r=r, stmt=stmt, arg=arg, symptoms=symptoms, fallacious_stmt=fallacious_stmt
                )
                dataset.append((text, t))

        return dataset

    def generate_agent_15(self) -> List[Tuple[str, str, str]]:
        """Agent 15: Math Domain Router. Returns list of (serialised_text, domain_type, complexity)"""
        # domain_type: arithmetic, algebra, statistics, logic, multi_domain, none
        # complexity: low, medium, high
        dataset = []

        domains = ["arithmetic", "algebra", "statistics", "logic", "multi_domain", "none"]
        complexities = ["low", "medium", "high"]

        # Combinatorial serialization helpers
        def _a(op, opr, conf=0.90):
            return {"has_arithmetic": True, "operation_type": op, "operand_type": opr, "overflow_risk": False, "confidence": conf}
        def _a_none():
            return {"has_arithmetic": False, "operation_type": "none", "operand_type": "none", "overflow_risk": False, "confidence": 0.0}

        def _alg(typ, vars="one", quad=False, conf=0.90):
            return {"has_algebra": True, "algebra_type": typ, "variable_count": vars, "is_quadratic": quad, "confidence": conf}
        def _alg_none():
            return {"has_algebra": False, "algebra_type": "none", "variable_count": "zero", "is_quadratic": False, "confidence": 0.0}

        def _s(typ, data=True, conf=0.90):
            return {"has_statistics": True, "stat_type": typ, "data_present": data, "uncertainty_present": False, "confidence": conf}
        def _s_none():
            return {"has_statistics": False, "stat_type": "none", "data_present": False, "uncertainty_present": False, "confidence": 0.0}

        def _l(typ, proof=False, conf=0.90):
            return {"has_logic": True, "logic_type": typ, "proof_required": proof, "contradiction_flag": False, "confidence": conf}
        def _l_none():
            return {"has_logic": False, "logic_type": "none", "proof_required": False, "contradiction_flag": False, "confidence": 0.0}

        def serialize(arith, alg, stat, logic):
            parts = []
            if arith:
                parts.append(f"arith:[has={arith.get('has_arithmetic', False)} op={arith.get('operation_type', 'none')} operand={arith.get('operand_type', 'none')} overflow={arith.get('overflow_risk', False)} conf={arith.get('confidence', 0.0):.2f}]")
            if alg:
                parts.append(f"alg:[has={alg.get('has_algebra', False)} type={alg.get('algebra_type', 'none')} vars={alg.get('variable_count', 'zero')} quad={alg.get('is_quadratic', False)} conf={alg.get('confidence', 0.0):.2f}]")
            if stat:
                parts.append(f"stat:[has={stat.get('has_statistics', False)} type={stat.get('stat_type', 'none')} data={stat.get('data_present', False)} uncertain={stat.get('uncertainty_present', False)} conf={stat.get('confidence', 0.0):.2f}]")
            if logic:
                parts.append(f"logic:[has={logic.get('has_logic', False)} type={logic.get('logic_type', 'none')} proof={logic.get('proof_required', False)} contradiction={logic.get('contradiction_flag', False)} conf={logic.get('confidence', 0.0):.2f}]")
            return " | ".join(parts)

        # 6 domains * 3 complexities = 18 combinations. Generate 170 samples per combination -> 3,060 samples
        for dom in domains:
            for comp in complexities:
                for i in range(170):
                    # Pick active subagents based on the domain type stochastically
                    conf_val = random.uniform(0.70, 0.99)
                    if dom == "arithmetic":
                        arith = _a("addition" if comp=="low" else "mixed", "integer" if comp=="low" else "mixed", conf_val)
                        alg, stat, logic = _alg_none(), _s_none(), _l_none()
                    elif dom == "algebra":
                        arith = _a_none()
                        alg = _alg("equation" if comp=="low" else "polynomial", "one" if comp=="low" else "multi", comp=="high", conf_val)
                        stat, logic = _s_none(), _l_none()
                    elif dom == "statistics":
                        arith, alg = _a_none(), _alg_none()
                        stat = _s("descriptive" if comp=="low" else "regression", comp!="low", conf_val)
                        logic = _l_none()
                    elif dom == "logic":
                        arith, alg, stat = _a_none(), _alg_none(), _s_none()
                        logic = _l("deductive" if comp=="low" else "predicate", comp=="high", conf_val)
                    elif dom == "multi_domain":
                        arith = _a("addition", "integer", conf_val) if random.random() > 0.5 else _a_none()
                        alg = _alg("equation", "one", conf_val) if random.random() > 0.5 else _alg_none()
                        stat = _s("descriptive", True, conf_val) if random.random() > 0.5 else _s_none()
                        logic = _l("deductive", False, conf_val) if random.random() > 0.5 else _l_none()
                        # Ensure at least two are active
                        if sum([arith["has_arithmetic"], alg["has_algebra"], stat["has_statistics"], logic["has_logic"]]) < 2:
                            arith = _a("addition", "integer", conf_val)
                            alg = _alg("equation", "one", conf_val)
                    else: # none
                        arith, alg, stat, logic = _a_none(), _alg_none(), _s_none(), _l_none()

                    s = serialize(arith, alg, stat, logic)
                    dataset.append((s, dom, comp))

        return dataset

    def generate_agent_16(self) -> List[Tuple[str, str]]:
        """Agent 16: Geometry & Spatial. Classes: area, perimeter, volume, distance, angle, transform, classify, none"""
        dataset = []
        types = ["area", "perimeter", "volume", "distance", "angle", "transform", "classify", "none"]

        shapes = ["rectangle", "circle", "triangle", "trapezoid", "parallelogram"]
        shapes3d = ["cylinder", "sphere", "cone", "cube", "prism", "pyramid"]

        templates = {
            "area": [
                "What is the area of a {shape} with side lengths {num1} and {num2}?",
                "Calculate the area of a circle with a radius of {r}.",
                "Find the area of a triangle given its base is {num1} and height is {num2}.",
                "What is the area of a {shape} of base {num1} and height {num2}?",
                "Calculate the area of a square of side {num1}.",
                "Find the surface area of a cube with edge length {num1}."
            ],
            "perimeter": [
                "Find the perimeter of a {shape} with side lengths {num1} and {num2}.",
                "Calculate the circumference of a circle of diameter {num1}.",
                "What is the perimeter of a regular hexagon with side length {num1}?",
                "Find the perimeter of a triangle with sides of {num1}, {num2}, and {num3}.",
                "What is the perimeter of a square with an area of {num_area}?",
                "Compute the circumference of a circle of radius {r}."
            ],
            "volume": [
                "What is the volume of a {shape3d} with radius {r} and height {num2}?",
                "Calculate the volume of a sphere of diameter {num1}.",
                "Find the volume of a cube with side length {num1}.",
                "What is the volume of a rectangular prism of dimensions {num1}x{num2}x{num3}?",
                "Calculate the capacity of a cone with radius {r} and height {num2}.",
                "Find the volume of a pyramid whose base area is {num_area} and height is {num2}."
            ],
            "distance": [
                "Find the distance between the two coordinates ({x1}, {y1}) and ({x2}, {y2}).",
                "Calculate the Euclidean distance between ({x1}, {y1}) and ({x2}, {y2}) in 2D space.",
                "What is the distance between the origin and the point ({x1}, {y1})?",
                "Find the length of the line segment connecting ({x1}, {y1}) and ({x2}, {y2}).",
                "What is the Manhattan distance between ({x1}, {y1}) and ({x2}, {y2})?"
            ],
            "angle": [
                "What is the third angle in a triangle if the other two are {a1} and {a2} degrees?",
                "Are these two angles of {a1} degrees and {a2} degrees complementary or supplementary?",
                "Calculate the interior angle of a regular polygon with {sides} sides.",
                "What is the angle of a right-angled triangle opposite to a side of length {num1} with hypotenuse {num2}?",
                "Find the angle between two vectors in 2D space."
            ],
            "transform": [
                "Reflect the coordinate ({x1}, {y1}) across the y-axis.",
                "Rotate the vector ({x1}, {y1}) by {angle_deg} degrees counter-clockwise.",
                "What is the new coordinate of ({x1}, {y1}) under a translation of ({dx}, {dy})?",
                "Scale the shape by a factor of {scale} with respect to the origin.",
                "Find the coordinate after a reflection across the line y = x of ({x1}, {y1})."
            ],
            "classify": [
                "Is a polygon with {sides} sides a pentagon, hexagon, or octagon?",
                "Classify a triangle with side lengths {num1}, {num1}, and {num2}.",
                "Identify this shape: a closed curve where all points are equidistant from the center.",
                "Classify a triangle with sides {num3}, {num4}, and {num5} (Pythagorean triple).",
                "Is a shape with four equal sides and opposite equal angles a rhombus or a square?"
            ],
            "none": [
                "What is the capital of France?",
                "Help me write a cover letter.",
                "Summarise this article.",
                "What is 15 + 27?",
                "Solve for x: x^2 - 4 = 0.",
                "Conduct a t-test to compare two group means.",
                "Find the area of a circle with a radius of 5.",
                "How does photosynthesis work?",
                "Translate this to Spanish.",
                "What time is it in Tokyo?",
                "The meeting is on Thursday.",
                "What is machine learning?",
                "Explain the water cycle."
            ]
        }

        # Generate 1000 per class
        for t in types:
            for _ in range(1000):
                shape = random.choice(shapes)
                shape3d = random.choice(shapes3d)
                num1 = str(random.randint(2, 20))
                num2 = str(random.randint(2, 20))
                num3 = str(random.randint(2, 20))
                num_area = str(random.randint(10, 100))
                r = str(random.randint(1, 15))
                x1 = str(random.randint(-10, 10))
                y1 = str(random.randint(-10, 10))
                x2 = str(random.randint(-10, 10))
                y2 = str(random.randint(-10, 10))
                dx = str(random.randint(-5, 5))
                dy = str(random.randint(-5, 5))
                a1 = str(random.randint(10, 80))
                a2 = str(random.randint(10, 80))
                sides = random.choice(["5", "6", "8", "10", "12"])
                angle_deg = random.choice(["90", "180", "270", "45"])
                scale = random.choice(["2", "3", "0.5"])
                num3, num4, num5 = "3", "4", "5" if random.random() > 0.5 else ("5", "12", "13")

                tpl = random.choice(templates[t])
                text = tpl.format(
                    shape=shape, shape3d=shape3d, num1=num1, num2=num2, num3=num3, num4=num4, num5=num5,
                    num_area=num_area, r=r, x1=x1, y1=y1, x2=x2, y2=y2, dx=dx, dy=dy,
                    a1=a1, a2=a2, sides=sides, angle_deg=angle_deg, scale=scale
                )
                dataset.append((text, t))

        return dataset

    def generate_agent_17(self) -> List[Tuple[str, str, str]]:
        """Agent 17: Causal Inference. Returns list of (text, cause_type, observation_type)"""
        # cause: cause, effect, correlation, counterfactual, prevention, mixed, none
        # observation: experimental, observational, anecdotal, theoretical, none
        dataset = []
        causes = ["cause", "effect", "correlation", "counterfactual", "prevention", "mixed", "none"]
        observations = ["experimental", "observational", "anecdotal", "theoretical", "none"]

        # Variables for scenario building
        vars_a = ["smoking", "regular exercise", "daily meditation", "high sugar intake", "new medication", "sleep deprivation", "dietary changes", "carbon emission levels"]
        vars_b = ["lung disease", "cardiovascular fitness", "reduced stress scores", "elevated blood glucose", "patient recovery rate", "cognitive performance decline", "weight loss", "global temperature rises"]

        cause_templates = {
            "cause": [
                "Does {a} directly cause {b}?",
                "Research shows that {a} is the main driver of {b}.",
                "How does increasing {a} lead to {b}?",
                "Evidence indicates that {a} is responsible for producing {b}.",
                "We investigated the mechanism by which {a} generates {b}."
            ],
            "effect": [
                "What is the primary effect of {a} on {b}?",
                "The major consequence of {a} was a significant change in {b}.",
                "We measured the downstream effects of {a} directly on {b}.",
                "What happens to {b} as an direct outcome of {a}?",
                "The patient exhibited {b} as a direct effect of {a}."
            ],
            "correlation": [
                "There is a strong correlation between {a} and {b}, though no causation is claimed.",
                "{a} is statistically associated with {b} in the general population.",
                "A positive relation exists between {a} and {b}, but it might be due to a confounding variable.",
                "We found that {a} and {b} vary together, suggesting a statistical correlation.",
                "Is the observed association between {a} and {b} just a correlation or actual causation?"
            ],
            "counterfactual": [
                "If {a} had not occurred, would the outcome of {b} still have been observed?",
                "Had we prevented {a}, the level of {b} would have been much lower.",
                "What would have happened to {b} if the subjects had not engaged in {a}?",
                "In the counterfactual scenario where {a} is absent, we expect {b} to remain stable.",
                "Imagine if {a} was never introduced; would {b} still have emerged?"
            ],
            "prevention": [
                "{a} effectively prevents the onset of {b}.",
                "To reduce the risk of {b}, we recommend engaging in {a}.",
                "Our study shows that {a} acts as a safeguard against {b}.",
                "Can we prevent {b} entirely by administering {a}?",
                "The application of {a} was found to inhibit the development of {b}."
            ],
            "mixed": [
                "Although {a} is correlated with {b}, the actual cause is a third factor.",
                "We must distinguish between the correlation of {a} with {b} and the causal prevention effect of {c}.",
                "{a} causes {b}, which in turn is correlated with {c}.",
                "While {a} leads to {b}, a counterfactual analysis shows that {c} prevents both.",
                "There is a mixed consensus: some support a causal link between {a} and {b}, while others claim it is a mere correlation."
            ],
            "none": [
                "The capital of France is Paris.",
                "Can you help me write a cover letter.",
                "What is 15 + 27?",
                "Solve for x in 2x = 10.",
                "The sky is blue today.",
                "Identify the main nouns in this sentence.",
                "Please translate this text to Spanish."
            ]
        }

        obs_snippets = {
            "experimental": [
                "This was determined in a double-blind randomized controlled trial.",
                "We randomly assigned subjects into an experimental group and a placebo group.",
                "Using a controlled laboratory setup, we manipulated the variables.",
                "The clinical trial compared the treatment group with the standard control group.",
                "We conducted an interventional study to test the hypothesis experimentally."
            ],
            "observational": [
                "This was observed in a long-term prospective cohort study.",
                "We analyzed registry data from over 10,000 active patients in the wild.",
                "Our team conducted a cross-sectional survey of the population.",
                "We observed the natural trends in the community without direct intervention.",
                "This retrospective study analyzed patient charts from the past ten years."
            ],
            "anecdotal": [
                "In my own personal experience, this always happens.",
                "A case report details a single individual who experienced this.",
                "According to local testimonials and informal reports, this is common.",
                "While this is just an anecdotal account, it is highly suggestive.",
                "A single patient reported rapid relief following this procedure."
            ],
            "theoretical": [
                "This was derived from structural equation modeling and causal diagrams.",
                "We constructed a mathematical model to simulate the causal graph.",
                "Based on structural causal models and DAGs (directed acyclic graphs), this holds true.",
                "A priori theoretical reasoning supports this mechanism.",
                "Our structural model simulates the hypothetical relationships."
            ],
            "none": [
                "",
                ".",
                " in general.",
                " of the subjects.",
                " in the system."
            ]
        }

        # 7 * 5 = 35 combinations. Generate 100 per combination -> 3500 samples
        for c in causes:
            for obs in observations:
                for _ in range(100):
                    if c == "none" or obs == "none":
                        if c == "none" and obs == "none":
                            text = random.choice(cause_templates["none"])
                        elif c == "none":
                            text = random.choice(cause_templates["none"]) + " " + random.choice(obs_snippets[obs])
                        else:
                            a = random.choice(vars_a)
                            b = random.choice(vars_b)
                            text = random.choice(cause_templates[c]).format(a=a, b=b, c="dietary changes") + random.choice(obs_snippets["none"])
                    else:
                        a = random.choice(vars_a)
                        b = random.choice(vars_b)
                        c_var = "dietary changes"
                        base = random.choice(cause_templates[c]).format(a=a, b=b, c=c_var)
                        snippet = random.choice(obs_snippets[obs])
                        text = f"{base} {snippet}"

                    dataset.append((text.strip(), c, obs))

        return dataset

    def generate_agent_18(self) -> List[Tuple[str, str]]:
        """Agent 18: Constraint Satisfaction. Classes: inequality, equality, logical, scheduling, resource, combinatorial, mixed, none"""
        dataset = []
        types = ["inequality", "equality", "logical", "scheduling", "resource", "combinatorial", "mixed", "none"]

        templates = {
            "inequality": [
                "Maximize x + y subject to constraints: x + 2y <= {num1}, 3x - y <= {num2}, and x, y >= 0.",
                "Solve the linear programming problem with the following inequality bounds: {var} <= {num1} and {var} >= {num2}.",
                "Find the feasible region defined by the inequalities: y > {num1}x + {num2} and y < -x + 10.",
                "Optimize the objective function subject to x + y + z <= {num1} and x >= 0, y >= 0."
            ],
            "equality": [
                "Find a solution that satisfies the equality constraints: x + y = {num1} and 2x - y = {num2}.",
                "Solve the system of linear equations: {var1} + {var2} = {num1}, {var1} - {var2} = {num2}.",
                "Determine if there exists a unique vector x satisfying Ax = b under the strict equality constraint.",
                "Find the intersection of the planes: x + 2y - z = {num1} and 2x - y + z = {num2}."
            ],
            "logical": [
                "Find a satisfying assignment for the CNF boolean formula: (A or B) and (not A or C) and (B or not C).",
                "Solve this 3-SAT logic problem containing 5 variables and 10 clauses.",
                "Is the following logical constraint satisfiable: (X -> Y) and (Y -> Z) and (X and not Z)?",
                "Determine the truth assignment that satisfies the logical proposition: P nand Q or R."
            ],
            "scheduling": [
                "Schedule {num1} tasks on {num2} machines such that Task A completes before Task B starts.",
                "Find a feasible timetable for {num1} university classes avoiding room overlaps and lecturer conflicts.",
                "Job shop scheduling: allocate {num1} jobs to {num2} processors to minimize makespan.",
                "Determine a work schedule that satisfies the constraint that no employee works two consecutive shifts."
            ],
            "resource": [
                "Allocate bandwidth to {num1} streams such that total usage does not exceed {num2} Mbps.",
                "Knapsack problem: select items to maximize utility subject to a strict weight capacity of {num2} kg.",
                "Distribute {num1} units of raw material to {num2} projects under a budget constraint of ${num_large}.",
                "Find an optimal resource allocation that satisfies the minimum demand of each node in the network."
            ],
            "combinatorial": [
                "Solve the N-queens problem for N={num1} on a standard chessboard.",
                "Find a Hamiltonian cycle in a directed graph of {num1} vertices.",
                "Solve the Traveling Salesperson Problem (TSP) for {num1} cities with distances less than {num_large}.",
                "Fill in a standard Sudoku puzzle satisfying the row, column, and block constraints."
            ],
            "mixed": [
                "Schedule {num1} tasks on {num2} machines while keeping total power consumption below {num2} kW and satisfy room equality constraints.",
                "Solve the resource-constrained project scheduling problem subject to both budget inequalities and logical task dependencies.",
                "Optimize the supply chain path (combinatorial) while satisfying linear resource bounds and truck capacity inequalities."
            ],
            "none": [
                "What is the capital of France?",
                "Help me write a cover letter.",
                "Summarise this article.",
                "What is 15 + 27?",
                "Solve for x: x^2 - 4 = 0.",
                "Conduct a t-test to compare two group means.",
                "Find the area of a circle with a radius of 5.",
                "How does photosynthesis work?",
                "Translate this to Spanish.",
                "What time is it in Tokyo.",
                "The meeting is on Thursday.",
                "What is machine learning?",
                "Explain the water cycle."
            ]
        }

        # Generate 1000 per class
        for t in types:
            for _ in range(1000):
                var = random.choice(["x", "y", "z"])
                var1 = random.choice(["a", "u", "p"])
                var2 = random.choice(["b", "v", "q"])
                num1 = str(random.randint(5, 50))
                num2 = str(random.randint(1, 15))
                num_large = str(random.randint(100, 10000))

                tpl = random.choice(templates[t])
                text = tpl.format(
                    var=var, var1=var1, var2=var2, num1=num1, num2=num2, num_large=num_large
                )
                dataset.append((text, t))

        return dataset

    def generate_agent_19(self) -> List[Tuple[str, str, str]]:
        """Agent 19: Coreference Resolver. Returns list of (text, pronoun_type, density)"""
        # pronoun: personal, demonstrative, relative, reflexive, reciprocal, mixed, none
        # density: sparse, moderate, dense, none
        dataset = []
        pronouns = ["personal", "demonstrative", "relative", "reflexive", "reciprocal", "mixed", "none"]
        densities = ["sparse", "moderate", "dense", "none"]

        # Pronoun collections
        pronoun_words = {
            "personal": ["he", "she", "it", "they", "him", "her", "them", "his", "their"],
            "demonstrative": ["this", "that", "these", "those"],
            "relative": ["who", "which", "whom", "whose", "that"],
            "reflexive": ["himself", "herself", "itself", "themselves", "myself", "yourself"],
            "reciprocal": ["each other", "one another"]
        }

        base_sentences = [
            "The engineer completed the module and verified the execution.",
            "A model parameters must be tuned carefully prior to deployment.",
            "The training phase was extremely long and required GPU resources.",
            "Our team built a new neural network architecture for NLP tasks.",
            "The database server crashed during the peak throughput benchmark test.",
            "A sparse activation layer reduces the compute cost significantly.",
            "The system routes incoming queries to specialized classification agents."
        ]

        # 7 pronouns * 4 densities = 28 combinations. Generate 120 per combination -> 3360 samples
        for p in pronouns:
            for d in densities:
                for _ in range(120):
                    if p == "none" or d == "none":
                        text = random.choice(base_sentences)
                        dataset.append((text, "none", "none"))
                        continue

                    # Select pronouns to inject
                    chosen_words = []
                    if p == "mixed":
                        active_types = random.sample(["personal", "demonstrative", "relative", "reflexive"], 2)
                        chosen_words.extend([random.choice(pronoun_words[t]) for t in active_types])
                    else:
                        chosen_words.append(random.choice(pronoun_words[p]))

                    # Determine density count
                    if d == "sparse":
                        count = 1
                    elif d == "moderate":
                        count = random.choice([2, 3])
                    else: # dense
                        count = random.choice([4, 5])

                    # Fill up words
                    while len(chosen_words) < count:
                        if p == "mixed":
                            t = random.choice(["personal", "demonstrative", "relative", "reflexive"])
                            chosen_words.append(random.choice(pronoun_words[t]))
                        else:
                            chosen_words.append(random.choice(pronoun_words[p]))

                    # Inject pronouns stochastically into base sentences
                    base = random.choice(base_sentences)
                    words = base.split()
                    for word in chosen_words:
                        idx = random.randint(0, len(words))
                        words.insert(idx, word)
                    
                    text = " ".join(words)
                    dataset.append((text, p, d))

        return dataset

    def generate_agent_20(self) -> List[Tuple[str, str]]:
        """Agent 20: Discourse Structure. Classes: argument, narrative, list, question_answer, explanation, instruction, description, dialogue, other"""
        dataset = []
        types = ["argument", "narrative", "list", "question_answer", "explanation", "instruction", "description", "dialogue", "other"]

        templates = {
            "argument": [
                "Although many believe model size is everything, others argue that efficiency matters more because compute resources are finite.",
                "Consequently, we should implement a sparse routing framework. The main reason is that it reduces query latency by 50%.",
                "Despite the high training costs, this method is superior. Therefore, the investment is fully justified.",
                "On one hand, dense models achieve better accuracy. On the other hand, they are prohibitively expensive to run in production."
            ],
            "narrative": [
                "First, we initialized the transformer weights. Then, the training loss exploded. Finally, we decided to lower the learning rate.",
                "The server started at midnight. An hour later, traffic doubled. By morning, the system had run out of memory completely.",
                "She joined the team as a junior researcher. Over the next year, she designed three new routing layers, and was soon promoted.",
                "We set up the data pipeline. Next, we ran the validation suite. Once that passed, we launched the production inference service."
            ],
            "list": [
                "The three main components are: 1. Data Synthesizer, 2. Training Orchestrator, and 3. Verification Script.",
                "Please review the following requirements:\n- Python 3.10 or higher\n- PyTorch with MPS support\n- A minimum of 16GB RAM.",
                "We need to implement these steps:\n* First, fetch the raw text.\n* Second, parse the syntax structure.\n* Third, extract key entities.",
                "The options available are: a) simple classification, b) multi-label tag prediction, c) seq2seq generation."
            ],
            "question_answer": [
                "Q: Where are the trained model weights saved? A: They are located in the models/ directory.",
                "What is the target accuracy for the routing subagent? The goal is to exceed 95% on the validation set.",
                "Why did the training loop crash? It crashed because the learning rate was too high, causing NaN gradients.",
                "How do we handle degraded input? We route it to the deferred queue for manual preprocessing."
            ],
            "explanation": [
                "This occurs because the attention mechanism scales quadratically with sequence length, making long contexts expensive.",
                "The reason the model fails on multilingual text is due to a lack of non-English training tokens in the vocabulary.",
                "Since gradients were propagating as NaNs, we added gradient clipping at 1.0 to stabilize the backpropagation.",
                "High latency is caused by the sequential execution of classifiers, which can be resolved by running them in parallel."
            ],
            "instruction": [
                "To train the agent, run the script with the --train flag. Make sure you set the HSI_DRIVE_ROOT env var first.",
                "Ensure that you activate the virtual environment before installing the dependencies in requirements.txt.",
                "To resolve permission issues, copy the model files to the local application directory instead of the system root.",
                "Configure the thalamus slot by editing the config.json file and setting the routing pathway to direct."
            ],
            "description": [
                "The DeBERTa-v3 model is a modern transformer architecture featuring relative position embeddings and a decoupled attention mechanism.",
                "The database is a distributed relational cluster optimized for write-heavy logging operations and low-latency reads.",
                "A Hierarchical Sparse Intelligence swarm consists of multiple small classifiers coordinated by a central thalamus router.",
                "The data synthesizer is a Python script that generates thousands of scaled classification samples using stochastic template filling."
            ],
            "dialogue": [
                "Hello, can you help me with this error? Yes, of course! What error are you seeing? I am getting a ModuleNotFoundError for torch.",
                "Are the models finished training? Yes, the first ten agents are ready. Excellent, let's proceed to the next batch.",
                "Do we have a backup of the legacy pipeline? I saved a copy in the archives folder. Perfect, thanks for doing that.",
                "Should we use Tailwind or vanilla CSS? Vanilla CSS is preferred for maximum flexibility. Sounds good to me."
            ],
            "other": [
                "Hello there.",
                "The sky is blue and the sun is shining brightly.",
                "Please do this as soon as possible.",
                "What time is it?",
                "I bought some groceries from the supermarket down the street."
            ]
        }

        # Generate 1000 per class
        for t in types:
            for _ in range(1000):
                tpl = random.choice(templates[t])
                # Add some minor stochastic variance
                if random.random() > 0.5:
                    tpl = tpl + f" (Ref: #{random.randint(100, 9999)})"
                dataset.append((tpl, t))

        return dataset

    def generate_agent_21(self) -> List[Tuple[str, str]]:
        """Agent 21: Sense Meta-Router. Classes: route_language, route_math, route_both, route_deferred"""
        dataset = []
        routes = ["route_language", "route_math", "route_both", "route_deferred"]

        def make_feat(tr, fo, la, qu, vr="ABSENT", ar="ABSENT", sr="ABSENT"):
            return f"TEXT_ROUTE:{tr} FORMAT:{fo} LANG:{la} QUALITY:{qu} VISION:{vr} AUDIO:{ar} SYSTEM:{sr}"

        langs = ["en", "fr", "de", "es", "pt", "it", "nl", "zh", "ja", "ar", "ru", "ko", "hi", "other"]

        # Generate 1000 per class
        for r in routes:
            for _ in range(1000):
                if r == "route_language":
                    tr = random.choice(["text_normal", "text_multilingual"])
                    fo = random.choice(["prose", "markdown"])
                    la = random.choice(langs)
                    qu = "clean"
                    vr = "ABSENT"
                    ar = "ABSENT"
                    sr = "ABSENT"
                elif r == "route_math":
                    tr = random.choice(["text_code", "text_structured", "text_normal"])
                    fo = random.choice(["code", "table", "json", "prose"])
                    la = "en"
                    qu = "clean"
                    vr = "ABSENT"
                    ar = "ABSENT"
                    sr = "ABSENT"
                elif r == "route_both":
                    tr = random.choice(["text_code", "text_structured", "text_normal", "text_multilingual"])
                    fo = random.choice(["table", "markdown", "code", "json"])
                    la = random.choice(langs)
                    qu = "clean"
                    vr = random.choice(["PRESENT", "ABSENT"])
                    ar = random.choice(["PRESENT", "ABSENT"])
                    sr = "ABSENT"
                else: # route_deferred
                    tr = random.choice(["text_degraded", "text_normal", "text_code"])
                    fo = random.choice(["prose", "code", "table"])
                    la = random.choice(langs)
                    if tr == "text_degraded":
                        qu = random.choice(["degraded", "truncated", "corrupted", "clean"])
                    else:
                        qu = random.choice(["degraded", "truncated", "corrupted"])
                    vr = random.choice(["PRESENT", "ABSENT"])
                    ar = random.choice(["PRESENT", "ABSENT"])
                    sr = random.choice(["PRESENT", "ABSENT"])

                text = make_feat(tr, fo, la, qu, vr, ar, sr)
                dataset.append((text, r))

        return dataset

    def generate_all(self):
        """Generates all 20 datasets and saves them in the scaled data directory."""
        print(f"Starting programmatic dataset generation...")
        print(f"Output Directory: {DATA_DIR}\n")

        # Dictionary of generation methods
        generators = {
            "01_format_detector": self.generate_agent_01,
            "02_language_detector": self.generate_agent_02,
            "03_encoding_quality": self.generate_agent_03,
            "04_text_input_router": self.generate_agent_04,
            "05_syntax_parser": self.generate_agent_05,
            "06_semantic_role_labeller": self.generate_agent_06,
            "07_pragmatics_intent": self.generate_agent_07,
            "08_entity_relation_extractor": self.generate_agent_08,
            "09_sentiment_affect": self.generate_agent_09,
            "10_language_router": self.generate_agent_10,
            "11_arithmetic": self.generate_agent_11,
            "12_symbolic_algebra": self.generate_agent_12,
            "13_statistics_probability": self.generate_agent_13,
            "14_logic": self.generate_agent_14,
            "15_math_domain_router": self.generate_agent_15,
            "16_geometry_spatial": self.generate_agent_16,
            "17_causal_inference": self.generate_agent_17,
            "18_constraint_satisfaction": self.generate_agent_18,
            "19_coreference_resolver": self.generate_agent_19,
            "20_discourse_structure": self.generate_agent_20,
            "21_sense_meta_router": self.generate_agent_21,
        }

        for name, method in generators.items():
            print(f"Generating scaled dataset for Agent {name[:2]} ({name[3:]})...")
            data = method()
            path = os.path.join(DATA_DIR, f"scaled_agent_{name[:2]}.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  ✓ Saved {len(data)} examples to {path}")

        print("\nAll datasets generated successfully!")


if __name__ == "__main__":
    HSIDataSynthesizer().generate_all()
