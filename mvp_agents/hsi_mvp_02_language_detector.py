#!/usr/bin/env python3
"""
HSI MVP — Agent 02: Language Detector
Layer 1, Text-Input Swarm
------------------------------------------------------------
Detects the LANGUAGE of raw user input.
Output slot: perception.text.language

Returns: ISO 639-1 language code + confidence + is_english flag.

Strategy: langdetect (highly accurate, covers 55 languages) wrapped
in the HSI structured output interface. For MVP this is better than
fine-tuning from scratch — langdetect is trained on millions of examples.
A DeBERTa fallback handles edge cases and very short inputs.

Usage in Colab:
  1. Mount Drive first: from google.colab import drive; drive.mount('/content/drive')
  2. Run: %run hsi_mvp_02_language_detector.py
     OR:  !python hsi_mvp_02_language_detector.py

FIXES APPLIED (v0.2-fix):
  1. Removed subprocess pip install — use requirements.txt instead
  2. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded personal paths)
  3. MPS-aware device detection (CUDA → MPS → CPU, Apple Silicon safe)
  4. Xavier weight init on classifier head — prevents exploding gradients
  5. max_grad_norm=1.0 — stops NaN loss propagation
  6. bf16=False explicitly set alongside fp16=False
  7. Train/infer separation — training only runs when script is executed directly;
     importing for inference (detect_language) never re-trains
  8. Stratify safety fallback — avoids ValueError when minority-class test fold
     has fewer samples than number of classes
  9. detect_language() infer path uses HF_DEVICE (MPS-safe, no crash)
"""

import os, sys, json
from typing import Optional

import torch
import numpy as np
# langdetect, datasets, transformers, evaluate are imported lazily
# inside the functions that need them so this module stays import-safe.

# ── Device detection (MPS-safe) ───────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), 0
    elif torch.backends.mps.is_available():
        return torch.device("mps"), -1   # HF pipeline uses -1 for non-CUDA
    else:
        return torch.device("cpu"), -1

TORCH_DEVICE, HF_DEVICE = get_device()
USE_CUDA = torch.cuda.is_available()
print(f"Device: {TORCH_DEVICE}")

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp")
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", _DEFAULT_ROOT)
MODEL_PATH = os.path.join(DRIVE_ROOT, "models", "language_detector")
CKPT_PATH  = os.path.join(DRIVE_ROOT, "checkpoints", "language_detector")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Language schema ───────────────────────────────────────────────────────────
MVP_LANGUAGES = [
    "en",   # English
    "fr",   # French
    "de",   # German
    "es",   # Spanish
    "pt",   # Portuguese
    "it",   # Italian
    "nl",   # Dutch
    "zh",   # Chinese (simplified/traditional)
    "ja",   # Japanese
    "ar",   # Arabic
    "ru",   # Russian
    "ko",   # Korean
    "hi",   # Hindi
    "other" # Any language not in the above list
]

label2id = {lang: i for i, lang in enumerate(MVP_LANGUAGES)}
id2label = {i: lang for i, lang in enumerate(MVP_LANGUAGES)}

print(f"MVP language classes: {MVP_LANGUAGES}")

# ── Training data ─────────────────────────────────────────────────────────────
RAW_DATA = [
    # English
    ("What is the capital of France?", "en"),
    ("Help me debug this Python function", "en"),
    ("The results were better than expected.", "en"),
    ("Can you summarise this article for me?", "en"),
    ("Machine learning models require careful validation.", "en"),
    ("I need to refactor this codebase before adding features.", "en"),
    ("The meeting is scheduled for Friday at 3pm.", "en"),
    ("Please review the attached proposal.", "en"),
    ("How does backpropagation work in neural networks?", "en"),
    ("The experiment failed to replicate the original findings.", "en"),
    ("Calculate the compound interest on £1000 at 5% annually.", "en"),
    ("Write a short poem about autumn leaves.", "en"),
    ("The server response time has increased significantly.", "en"),
    ("What are the key differences between REST and GraphQL?", "en"),
    ("I think we should reconsider the architecture before launch.", "en"),
    ("The patient presented with acute respiratory symptoms.", "en"),
    ("All models are wrong, but some are useful.", "en"),
    ("Could you explain the difference between precision and recall?", "en"),
    ("The deployment pipeline failed at the testing stage.", "en"),
    ("I've been working on this problem for three days.", "en"),

    # French
    ("Quelle est la capitale de la France?", "fr"),
    ("Je voudrais comprendre le fonctionnement de cet algorithme.", "fr"),
    ("Pouvez-vous résumer cet article en quelques phrases?", "fr"),
    ("Le modèle a obtenu une précision de 94% sur l'ensemble de test.", "fr"),
    ("Comment fonctionne la rétropropagation dans les réseaux de neurones?", "fr"),
    ("Je pense que nous devrions refactoriser ce code avant d'ajouter de nouvelles fonctionnalités.", "fr"),
    ("La réunion est prévue pour vendredi à 15h00.", "fr"),
    ("Veuillez examiner la proposition ci-jointe.", "fr"),
    ("Les résultats étaient meilleurs que prévu.", "fr"),
    ("Aidez-moi à déboguer cette fonction Python.", "fr"),

    # German
    ("Was ist die Hauptstadt von Frankreich?", "de"),
    ("Können Sie mir bei der Fehlerbehebung dieser Funktion helfen?", "de"),
    ("Das Modell hat eine Genauigkeit von 94% auf dem Testdatensatz erreicht.", "de"),
    ("Wie funktioniert die Backpropagation in neuronalen Netzen?", "de"),
    ("Die Besprechung ist für Freitag um 15:00 Uhr geplant.", "de"),
    ("Ich glaube, wir sollten den Code vor der Bereitstellung überarbeiten.", "de"),
    ("Die Ergebnisse waren besser als erwartet.", "de"),
    ("Bitte überprüfen Sie den beigefügten Vorschlag.", "de"),
    ("Maschinelles Lernen erfordert sorgfältige Validierung.", "de"),
    ("Können Sie diesen Artikel für mich zusammenfassen?", "de"),

    # Spanish
    ("¿Cuál es la capital de Francia?", "es"),
    ("Ayúdame a depurar esta función de Python.", "es"),
    ("El modelo alcanzó una precisión del 94% en el conjunto de prueba.", "es"),
    ("¿Cómo funciona la retropropagación en las redes neuronales?", "es"),
    ("La reunión está programada para el viernes a las 15:00.", "es"),
    ("Creo que deberíamos refactorizar el código antes de lanzarlo.", "es"),
    ("Los resultados fueron mejores de lo esperado.", "es"),
    ("Por favor, revise la propuesta adjunta.", "es"),
    ("El aprendizaje automático requiere una validación cuidadosa.", "es"),
    ("¿Puede resumirme este artículo?", "es"),

    # Portuguese
    ("Qual é a capital da França?", "pt"),
    ("Ajude-me a depurar esta função Python.", "pt"),
    ("O modelo atingiu uma precisão de 94% no conjunto de testes.", "pt"),
    ("Como funciona a retropropagação em redes neurais?", "pt"),
    ("A reunião está agendada para sexta-feira às 15h00.", "pt"),
    ("Acho que deveríamos refatorar o código antes do lançamento.", "pt"),
    ("Os resultados foram melhores do que o esperado.", "pt"),
    ("Por favor, revise a proposta em anexo.", "pt"),
    ("O aprendizado de máquina requer validação cuidadosa.", "pt"),
    ("Você pode resumir este artigo para mim?", "pt"),

    # Italian
    ("Qual è la capitale della Francia?", "it"),
    ("Aiutami a eseguire il debug di questa funzione Python.", "it"),
    ("Il modello ha raggiunto una precisione del 94% sul set di test.", "it"),
    ("Come funziona la backpropagation nelle reti neurali?", "it"),
    ("La riunione è programmata per venerdì alle 15:00.", "it"),
    ("Penso che dovremmo rifattorizzare il codice prima del lancio.", "it"),
    ("I risultati sono stati migliori del previsto.", "it"),
    ("Si prega di rivedere la proposta allegata.", "it"),
    ("L'apprendimento automatico richiede una validazione attenta.", "it"),

    # Dutch
    ("Wat is de hoofdstad van Frankrijk?", "nl"),
    ("Help me bij het debuggen van deze Python-functie.", "nl"),
    ("Het model heeft een nauwkeurigheid van 94% bereikt op de testset.", "nl"),
    ("Hoe werkt backpropagation in neurale netwerken?", "nl"),
    ("De vergadering is gepland voor vrijdag om 15:00 uur.", "nl"),
    ("Ik denk dat we de code moeten refactoren voordat we lanceren.", "nl"),
    ("De resultaten waren beter dan verwacht.", "nl"),
    ("Kunt u het bijgevoegde voorstel bekijken?", "nl"),

    # Chinese
    ("法国的首都是什么？", "zh"),
    ("请帮我调试这个Python函数。", "zh"),
    ("该模型在测试集上达到了94%的准确率。", "zh"),
    ("反向传播在神经网络中是如何工作的？", "zh"),
    ("会议定于周五下午3点举行。", "zh"),
    ("我认为我们应该在发布前重构代码。", "zh"),
    ("结果比预期的要好。", "zh"),
    ("请审查附件中的提案。", "zh"),

    # Japanese
    ("フランスの首都はどこですか？", "ja"),
    ("このPython関数のデバッグを手伝ってください。", "ja"),
    ("モデルはテストセットで94%の精度を達成しました。", "ja"),
    ("ニューラルネットワークにおける誤差逆伝播はどのように機能しますか？", "ja"),
    ("会議は金曜日の午後3時に予定されています。", "ja"),
    ("リリース前にコードをリファクタリングすべきだと思います。", "ja"),
    ("結果は予想以上でした。", "ja"),

    # Arabic
    ("ما هي عاصمة فرنسا؟", "ar"),
    ("ساعدني في تصحيح أخطاء هذه الدالة في Python.", "ar"),
    ("حقق النموذج دقة 94% على مجموعة الاختبار.", "ar"),
    ("كيف يعمل الانتشار العكسي في الشبكات العصبية؟", "ar"),
    ("الاجتماع مقرر يوم الجمعة الساعة 3 مساءً.", "ar"),
    ("أعتقد أنه يجب علينا إعادة هيكلة الكود قبل الإطلاق.", "ar"),
    ("كانت النتائج أفضل مما توقعنا.", "ar"),

    # Russian
    ("Какова столица Франции?", "ru"),
    ("Помогите мне отладить эту функцию Python.", "ru"),
    ("Модель достигла точности 94% на тестовом наборе.", "ru"),
    ("Как работает обратное распространение ошибки в нейронных сетях?", "ru"),
    ("Встреча запланирована на пятницу в 15:00.", "ru"),
    ("Я думаю, что нам следует рефакторить код перед запуском.", "ru"),
    ("Результаты оказались лучше ожидаемых.", "ru"),

    # Korean
    ("프랑스의 수도는 어디입니까?", "ko"),
    ("이 Python 함수를 디버깅하는 데 도움을 주세요.", "ko"),
    ("모델은 테스트 세트에서 94% 정확도를 달성했습니다.", "ko"),
    ("신경망에서 역전파는 어떻게 작동합니까?", "ko"),
    ("회의는 금요일 오후 3시로 예정되어 있습니다.", "ko"),
    ("출시 전에 코드를 리팩터링해야 한다고 생각합니다.", "ko"),

    # Hindi
    ("फ्रांस की राजधानी क्या है?", "hi"),
    ("इस Python फ़ंक्शन को डीबग करने में मेरी मदद करें।", "hi"),
    ("मॉडल ने टेस्ट सेट पर 94% सटीकता हासिल की।", "hi"),
    ("तंत्रिका नेटवर्क में बैकप्रोपैगेशन कैसे काम करता है?", "hi"),
    ("बैठक शुक्रवार को दोपहर 3 बजे निर्धारित है।", "hi"),

    # Other (mix of less common languages)
    ("Vad är huvudstaden i Frankrike?", "other"),          # Swedish
    ("Mikä on Ranskan pääkaupunki?", "other"),             # Finnish
    ("Jaka jest stolica Francji?", "other"),               # Polish
    ("Hangi şehir Fransa'nın başkentidir?", "other"),      # Turkish
    ("Ano ang kabisera ng Pransya?", "other"),             # Filipino
    ("Jaká je hlavní město Francie?", "other"),            # Czech
    ("Care este capitala Franței?", "other"),              # Romanian
    ("Hvad er hovedstaden i Frankrig?", "other"),          # Danish
]

print(f"\nTotal training examples: {len(RAW_DATA)}")
for lang in MVP_LANGUAGES:
    count = sum(1 for _, c in RAW_DATA if c == lang)
    print(f"  {lang}: {count}")


# ── Dataset builder ───────────────────────────────────────────────────────────
def build_dataset():
    # Ensure output directories exist at training time
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH, exist_ok=True)
    from sklearn.model_selection import train_test_split
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        DataCollatorWithPadding,
    )
    import evaluate
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_02.json")
    global RAW_DATA
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            RAW_DATA = json.load(f)
    texts  = [d[0] for d in RAW_DATA]
    labels = [label2id[d[1]] for d in RAW_DATA]

    # Safety: stratify only when every class has enough test samples
    n_classes = len(set(labels))
    n_test    = max(1, int(len(labels) * 0.2))
    tr_t, val_t, tr_l, val_l = train_test_split(
        texts, labels, test_size=0.2, random_state=42,
        stratify=labels if n_test >= n_classes else None,
    )

    train_ds = Dataset.from_dict({"text": tr_t, "label": tr_l})
    val_ds   = Dataset.from_dict({"text": val_t, "label": val_l})
    print(f"\nTrain: {len(train_ds)}  Val: {len(val_ds)}")
    return train_ds, val_ds


# ── Training function (only called when run directly, never on import) ─────────
def train():
    train_dataset, val_dataset = build_dataset()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128, padding=False)

    train_tok = train_dataset.map(tokenize, batched=True).remove_columns(["text"])
    val_tok   = val_dataset.map(tokenize,   batched=True).remove_columns(["text"])

    # ── Model ──────────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(MVP_LANGUAGES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    print(f"\nModel: {MODEL_NAME}  ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")

    # Xavier init on classifier head — prevents exploding gradients from first step
    import torch.nn as nn
    if hasattr(model, "classifier"):
        for layer in model.classifier.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    # ── Metrics ────────────────────────────────────────────────────────────────
    accuracy_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc   = accuracy_metric.compute(predictions=preds, references=labels)
        result = {"accuracy": acc["accuracy"]}
        from collections import defaultdict
        correct = defaultdict(int); total_c = defaultdict(int)
        for p, l in zip(preds, labels):
            total_c[l] += 1
            if p == l: correct[l] += 1
        for i, lang in enumerate(MVP_LANGUAGES):
            if total_c[i]: result[f"acc_{lang}"] = correct[i] / total_c[i]
        return result

    # ── Training args ──────────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=CKPT_PATH,
        num_train_epochs=6,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_grad_norm=1.0,          # gradient clipping — prevents NaN loss
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="accuracy",
        logging_steps=10,
        report_to="none",
        save_total_limit=1,
        fp16=False,
        bf16=False,
        dataloader_pin_memory=USE_CUDA,  # suppress MPS pin_memory warning
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nStarting Language Detector training...")
    trainer.train()

    results = trainer.evaluate()
    print("\nFinal evaluation:")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")

    # ── Save ───────────────────────────────────────────────────────────────────
    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    meta = {
        "agent":         "language_detector",
        "layer":         "1_text_input_swarm",
        "thalamus_slot": "perception.text.language",
        "strategy":      "langdetect primary + DeBERTa fallback for short/ambiguous inputs",
        "languages":     MVP_LANGUAGES,
        "label2id":      label2id,
        "id2label":      id2label,
        "output_schema": {
            "language":   "str — ISO 639-1 code (en, fr, de, es, pt, it, nl, zh, ja, ar, ru, ko, hi, other)",
            "confidence": "float 0-1",
            "is_english": "bool",
            "method":     "str — 'langdetect' or 'deberta_fallback'",
        }
    }
    with open(os.path.join(MODEL_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel saved to: {MODEL_PATH}")


# ── Inference function (hybrid: langdetect primary, DeBERTa fallback) ─────────
# Loaded lazily on first call — never triggered by import alone.
_lang_clf = None

def detect_language(text: str, model_path: str = MODEL_PATH) -> dict:
    """
    Hybrid language detection:
    - Uses langdetect for texts >= 15 chars (highly accurate, 55+ languages)
    - Falls back to DeBERTa for very short texts where langdetect is unreliable
    Returns structured thalamus-compatible output.
    """
    global _lang_clf
    from transformers import pipeline as hf_pipeline
    try:
        from langdetect import detect_langs, LangDetectException
        _langdetect_available = True
    except ImportError:
        _langdetect_available = False

    MINIMUM_LENGTH_FOR_LANGDETECT = 15

    if _langdetect_available and len(text.strip()) >= MINIMUM_LENGTH_FOR_LANGDETECT:
        try:
            detections = detect_langs(text)
            top        = detections[0]
            lang_code  = top.lang
            confidence = float(top.prob)

            if lang_code not in MVP_LANGUAGES:
                lang_code = "other"

            return {
                "language":   lang_code,
                "confidence": round(confidence, 4),
                "is_english": lang_code == "en",
                "method":     "langdetect",
            }
        except LangDetectException:
            pass  # Fall through to DeBERTa

    # DeBERTa fallback for short/ambiguous texts
    if _lang_clf is None:
        _lang_clf = hf_pipeline(
            "text-classification",
            model=model_path,
            device=HF_DEVICE,   # MPS-safe (-1 on Apple Silicon, 0 on CUDA)
        )

    result = _lang_clf(text[:128])[0]
    return {
        "language":   result["label"],
        "confidence": round(result["score"], 4),
        "is_english": result["label"] == "en",
        "method":     "deberta_fallback",
    }


# ── Entry point ───────────────────────────────────────────────────────────────
def run_train_cli():
    
        train()
    
        # Quick smoke test after training

def run_infer():
        TESTS = [
            ("What is the capital of France?", "en"),
            ("Quelle est la capitale de la France?", "fr"),
            ("Was ist die Hauptstadt von Frankreich?", "de"),
            ("¿Cuál es la capital de Francia?", "es"),
            ("法国的首都是什么？", "zh"),
            ("フランスの首都はどこですか？", "ja"),
            ("OK", "en"),    # Short — tests DeBERTa fallback
            ("Oui", "fr"),   # Short French
        ]
    
        print("\nInference test (hybrid):")
        for text, expected in TESTS:
            result = detect_language(text, MODEL_PATH)
            match  = "✓" if result["language"] == expected else "✗"
            print(f"  {match} [{result['language']} {result['confidence']:.2f} via {result['method']}] '{text}'")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 02 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        run_train_cli()
    if args.infer:
        run_infer()
