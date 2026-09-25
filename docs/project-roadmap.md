# Multilingual Hospitality AI — Project Roadmap

> Amaç: Turizm / hospitality alanına özel, çok dilli kullanıcı mesajlarını anlayabilen; intent, entity, department, action ve bilgi ihtiyacını yapılandırılmış biçimde çıkarabilen; otel-özel bilgileri model ağırlıklarına gömmek yerine RAG / API / PMS / CRM gibi runtime kaynaklardan alan domain-adapted bir AI model geliştirmek.

## Güncel durum — 25 Eylül 2026

- Repo içi ontology seed'i 40 concept, 40 relation ve 80 TR/EN/DE/RU lexical mapping içeriyor; 100–150 concept hedefi tamamlanmış değil.
- EVREN destekli sentetik çalışma taslağı 10 intent × 25 senaryo × 4 dil = 1.000 ana kayıt ve 80 ayrı hard-negative kayıt içeriyor. Dosyalar yerel `data/generated/` altında üretilir ve Git'e dahil edilmez; HF deposunda yayınlıdır.
- Train/validation/test split'i senaryo gruplarını koruyor. Dataset insan tarafından incelenmedi ve eğitim/benchmark kullanımı için onaylanmadı.
- Hard-negative etiketleri üç EVREN modeliyle kör ikinci görüşten geçirildi: çoğunluk 80/80, oybirliği 74/80; altı ayrışma insan incelemesi için kaydedildi. Set HF'de etiketleriyle açık olduğundan gizli benchmark holdout değildir.
- Kalite harness'i: `pytest`, ontology CSV validator'ı ve yerel JSONL dataset validator'ı. Kurulum ve komutlar: [quality harness](quality-harness.md).
- Hard-negative değerlendirmesi: [audit özeti](hard-negative-audit-summary.md).
- Aşağıdaki fazlar başlangıç vizyonu ve uzun vadeli backlog'dur; yukarıdaki durum, mevcut repo ve üretim ilerlemesinin güncel kaydıdır.

---

## 1. Projenin ana fikri

Bu projede sıfırdan bir foundation model pretrain etmeyeceğiz.
HOSIA: A Multilingual Hospitality Ontology for Semantic Intent Analysis

Sonra model adı:

HOSIA-3B
HOSIA-7B

dataset:

HOSIA-Intent

ontology:

HOSIA-Ontology

benchmark:

HOSIA-Bench

Bunun yerine:

1. Güçlü bir **multilingual base LLM** seçeceğiz.
2. Turizm / hospitality alanını formal olarak tanımlayan bir **ontology + taxonomy** oluşturacağız.
3. Bu ontology'ye bağlı **multilingual instruction / intent dataset** üreteceğiz.
4. Base modeli **SFT (Supervised Fine-Tuning)** ile domain'e adapte edeceğiz.
5. Mümkünse **LoRA / QLoRA** ile düşük maliyetli fine-tuning yapacağız.
6. Modelin turizm bilgisini değil, **turizm davranışını ve semantiğini** öğrenmesini hedefleyeceğiz.
7. Otel-özel ve misafir-özel bilgiler **RAG / tool / API / PMS / CRM** üzerinden runtime'da gelecek.
8. Base model ile fine-tuned modeli sistematik bir **evaluation benchmark** üzerinde karşılaştıracağız.

Temel prensip:

> **Fine-tune the behavior, retrieve the knowledge, protect the identity.**

---

# 2. Model neyi öğrenmeli, neyi öğrenmemeli?

## Modelin öğrenmesi gerekenler

- Hospitality / tourism terminology
- Guest intent understanding
- Entity extraction
- Slot filling
- Department routing
- Complaint understanding
- Service request understanding
- Tool / action selection
- Hotel-specific bilgi gerekip gerekmediğini ayırt etme
- Multilingual semantic equivalence
- Unknown-information handling
- Privacy-aware behavior
- Prompt-injection resistance
- Hospitality tone / response policy

Örnek:

```text
TR: odam çok sıcak klima çalışmıyor
EN: ac is not working and room is too hot
DE: die klimaanlage funktioniert nicht
RU: кондиционер не работает
```

Bunların hepsi aynı canonical intent'e bağlanabilir:

```text
intent: technical.air_conditioning_issue
department: technical_service
```

---

## Modelin öğrenmemesi gerekenler

Aşağıdaki bilgiler genel tourism modelinin weight'lerine gömülmemeli:

- Hotel X'in check-in / check-out saatleri
- Otel-özel fiyatlar
- Havuz / restoran çalışma saatleri
- Aktivite programları
- Otel politikaları
- Misafir adı
- Oda numarası
- Booking ID
- Telefon
- E-posta
- Pasaport / kimlik
- Rezervasyon bilgileri
- Güncel operasyonel bilgiler

Örneğin yanlış training sample:

```text
User: Late checkout yapabilir miyim?
Assistant: Evet, 18:00'e kadar 50 EUR karşılığında yapılabilir.
```

Bu bilgi Hotel X'e ait olabilir.

Daha doğru yaklaşım:

```json
{
  "intent": "late_checkout_request",
  "requires_hotel_data": true,
  "required_information": [
    "late_checkout_policy",
    "availability",
    "price"
  ],
  "expected_action": "lookup_hotel_policy"
}
```

Runtime:

```text
User
  ↓
Tourism Model
  ↓
Intent / Entity / Action
  ↓
Hotel RAG / API / PMS
  ↓
Final Answer
```

---

# 3. Dil stratejisi

Modeli Türkçe-first yapmak zorunda değiliz.

Hedef:

> **Language-independent conceptual layer + multilingual lexical layer**

Yani ontology kavramları dil bağımsızdır.

Örnek canonical concept:

```text
AirConditioning
```

Lexical layer:

```text
TR: klima
EN: air conditioning
DE: Klimaanlage
RU: кондиционер
```

Aynı intent farklı dillerde farklı surface form'larla ifade edilir.

### Surface form

Bir semantik kavramın doğal dilde kullanıcı tarafından söylenmiş gerçek ifadesidir.

Örnek:

```text
Canonical intent:
late_checkout_request

TR:
odayı biraz geç bırakabilir miyiz

EN:
can we keep the room a little longer

DE:
Können wir das Zimmer etwas später verlassen?

RU:
Можно ли выехать из номера немного позже?
```

Hepsi aynı intent'e normalize edilir.

---

# 4. Ontology, taxonomy ve knowledge graph

## Taxonomy

Kavramların hiyerarşik sınıflandırılmasıdır.

Örnek:

```text
ServiceRequest
└── HousekeepingRequest
    └── TowelRequest
```

## Ontology

Sadece sınıfları değil, kavramların:

- özelliklerini
- ilişkilerini
- anlamlarını
- kurallarını

formal olarak tanımlar.

Örnek:

```text
TowelRequest
    handledBy → Housekeeping

AirConditioningIssue
    handledBy → TechnicalService

FacilityHoursRequest
    requiresKnowledge → Facility

LateCheckoutRequest
    requiresKnowledge → CheckoutPolicy
```

## Knowledge Graph

Ontology'nin tanımladığı şemaya göre gerçek entity ve ilişkilerin graph şeklinde instantiate edilmesidir.

Örnek:

```text
HotelA
 ├── hasFacility → MainPool
 └── providesService → LateCheckout

MainPool
 └── hasOpeningHours → 08:00–19:00
```

Ontology = şema / anlam modeli  
Knowledge Graph = bu şemaya göre gerçek veriler

---

# 5. Competency Questions (CQ)

Ontology tasarlamadan önce cevaplaması gereken sorular belirlenir.

Bunlara **Competency Questions** denir.

İlk CQ listemiz:

1. Bu guest message hangi intent'e ait?
2. Hangi department bu talebi çözmeli?
3. Mesajdan hangi entities / slots çıkarılmalı?
4. Bir tool / action çağrılmalı mı?
5. Hotel-specific knowledge gerekiyor mu?
6. Guest-specific context gerekiyor mu?
7. Aynı intent farklı dillerde nasıl ifade ediliyor?
8. Complaint hangi facility / service ile ilgili?
9. Model bunu domain knowledge ile mi cevaplamalı?
10. RAG / PMS / CRM / API gerekli mi?
11. İnsan escalation gerekli mi?
12. Bu interaction hangi privacy seviyesinde?

Bu sorular ontology'nin scope'unu belirler.

---

# 6. Hospitality Ontology v0.1

İlk hedef:

> Yaklaşık **100–150 canonical concept**

Ana class'lar:

```text
HospitalityEntity
│
├── Accommodation
├── Facility
├── Service
├── Amenity
├── Department
├── GuestInteraction
├── Reservation
├── FoodAndBeverage
├── Activity
├── Transportation
├── Policy
├── InformationDependency
└── OperationalAction
```

---

## 6.1 Accommodation

```text
Accommodation
├── HotelRoom
├── Suite
├── Apartment
├── MeetingRoom
└── ...
```

Olası properties:

```text
HotelRoom
  hasBed → Bed
  hasOccupancy → Occupancy
  hasAmenity → Amenity
```

---

## 6.2 Facility

```text
Facility
├── Pool
│   ├── IndoorPool
│   ├── OutdoorPool
│   └── KidsPool
├── Restaurant
│   ├── MainRestaurant
│   └── ALaCarteRestaurant
├── Bar
├── Spa
├── FitnessCenter
├── Beach
├── KidsClub
├── MeetingFacility
└── EntertainmentArea
```

---

## 6.3 Department

```text
Department
├── FrontOffice
├── GuestRelations
├── Housekeeping
├── TechnicalService
├── FoodAndBeverage
├── Reservation
├── Spa
├── Entertainment
├── Security
└── Transportation
```

Örnek relation:

```text
AirConditioningIssue
    handledBy → TechnicalService
```

---

## 6.4 GuestInteraction / Intent Taxonomy

```text
GuestInteraction
├── InformationRequest
├── ServiceRequest
├── Complaint
├── ReservationRequest
├── ModificationRequest
├── CancellationRequest
├── RecommendationRequest
├── Feedback
├── EmergencyReport
└── SocialInteraction
```

Daha detaylı:

```text
ServiceRequest
├── HousekeepingRequest
│   ├── TowelRequest
│   ├── RoomCleaningRequest
│   ├── LinenRequest
│   └── ToiletryRequest
│
├── TechnicalRequest
│   ├── AirConditioningIssue
│   ├── WiFiIssue
│   ├── TelevisionIssue
│   ├── ElectricityIssue
│   └── PlumbingIssue
│
└── TransportationRequest
    ├── AirportTransferRequest
    ├── TaxiRequest
    └── ShuttleRequest
```

---

# 7. Intent ve entity farkı

Örnek mesaj:

```text
odaya 3 havlu gönderir misiniz?
```

## Intent

Kullanıcının amacı:

```text
TowelRequest
```

## Entities

Mesajdan çıkarılabilir yapılandırılmış bilgiler:

```text
item = towel
quantity = 3
destination = room
```

Model çıktısı:

```json
{
  "intent": "service.housekeeping.towel_request",
  "entities": {
    "item": "towel",
    "quantity": 3
  }
}
```

### Entity extraction

Cümleden yapılandırılmış bilgi çıkarma işlemidir.

### Slot filling

Belirli bir intent'in ihtiyaç duyduğu alanların doldurulmasıdır.

Örnek:

```text
intent: transfer_change_request

slots:
requested_time
pickup_location
guest_context
```

---

# 8. Action Ontology

Model sadece intent tanımamalı.

Ne yapılması gerektiğini de öğrenmeli.

```text
OperationalAction
├── RetrieveKnowledge
├── CreateServiceRequest
├── UpdateServiceRequest
├── CreateReservation
├── ModifyReservation
├── CancelReservation
├── EscalateToHuman
├── NotifyDepartment
└── NoActionRequired
```

Örnek:

```text
TowelRequest
    triggersAction → CreateServiceRequest
    handledBy → Housekeeping
```

Başka örnek:

```text
SpaOpeningHoursRequest
    requiresKnowledge → SpaOpeningHours
    triggersAction → RetrieveKnowledge
```

Bu yapı ileride **tool-use training** için kritik olacak.

---

# 9. Information Dependency

Modelin cevabı nereden bulması gerektiğini sınıflandırabiliriz.

```text
InformationDependency
├── DomainKnowledge
├── HotelSpecificKnowledge
├── GuestSpecificContext
└── ExternalKnowledge
```

Örnekler:

```text
"late checkout nedir?"
→ DomainKnowledge
```

```text
"late checkout kaç euro?"
→ HotelSpecificKnowledge
```

```text
"benim late checkout talebim onaylandı mı?"
→ GuestSpecificContext
```

Bu classification, hallucination azaltmak için çok değerlidir.

---

# 10. Ontology tablosu nasıl hazırlanır?

İlk aşamada Excel / Google Sheets / CSV yeterlidir.

Önerilen kolonlar:

| id | concept | type | parent | definition | relation | target | example | source |
|---|---|---|---|---|---|---|---|---|
| INT_001 | TowelRequest | Intent | HousekeepingRequest | Guest requests towels | handledBy | Housekeeping | iki havlu yollar mısınız | corpus |
| ENT_001 | Towel | Entity | Amenity | Guest towel | — | — | towel / havlu | ontology/corpus |
| ACT_001 | CreateServiceRequest | Action | OperationalAction | Creates operational task | triggeredBy | ServiceRequest | — | internal |

Ek kolonlar:

```text
preferred_label_tr
preferred_label_en
preferred_label_de
preferred_label_ru
synonyms
requires_hotel_data
requires_guest_context
privacy_level
status
version
```

İlk versiyonda elle + kaynak taramasıyla oluşturacağız.

Sonrasında Python validator yazacağız.

---

# 11. Ontology kaynakları

Top-down kaynaklar:

- ISO 18513 — Tourism services / accommodation vocabulary
- Schema.org Hotel / Accommodation vocabulary
- STI Accommodation Ontology
- GoodRelations
- Tourism Accommodation Ontology (TAO)
- HoROnt
- Tourism ontology / knowledge graph literature
- Hospitality operation manuals / sector terminology

Bottom-up kaynaklar:

- Public hotel FAQ
- Hotel web siteleri
- Fact sheets
- Guest service metinleri
- Activity programları
- Public hotel reviews
- Travel QA
- Synthetic guest utterances
- Anonymized real guest messages, yasal ve etik şartlar sağlanırsa

---

# 12. Top-down + Bottom-up ontology engineering

## Top-down

Mevcut standard ve ontology'lerden concept çıkarma:

```text
ISO
Schema.org
Existing ontologies
Hospitality literature
```

## Bottom-up

Gerçek corpus'tan yeni concept / intent keşfetme:

```text
Guest conversations
Hotel documents
Reviews
FAQ
```

Pipeline:

```text
Corpus
  ↓
Sentence Embeddings
  ↓
Clustering
  ↓
Candidate Intents
  ↓
Human Review
  ↓
Ontology Update
```

---

# 13. Sentence Embeddings

Bir cümlenin semantik anlamını yüksek boyutlu bir vektöre dönüştürür.

Örnek:

```text
"klima çalışmıyor"
"ac is broken"
"die klimaanlage funktioniert nicht"
```

farklı dillerde olmalarına rağmen embedding space'te yakın konumlara gelebilir.

Araçlar:

```text
sentence-transformers
multilingual embedding models
```

---

# 14. Clustering

Benzer embedding'leri otomatik gruplandırır.

Amaç:

> Önceden tanımlamadığımız candidate intent'leri keşfetmek.

Örnek cluster:

```text
air conditioner not working
ac broken
room too hot
klima çalışmıyor
klima soğutmuyor
```

Reviewer:

```text
intent = technical.air_conditioning_issue
```

Olası araçlar:

```text
scikit-learn
HDBSCAN
K-Means
UMAP (visualization / dimensionality reduction)
```

---

# 15. Corpus pipeline

```text
RAW SOURCES
     ↓
Extraction
     ↓
Normalization
     ↓
PII Detection
     ↓
Anonymization / Redaction
     ↓
Deduplication
     ↓
Language Detection
     ↓
Category / Intent Labeling
     ↓
QA / Utterance Generation
     ↓
Quality Scoring
     ↓
Human Review
     ↓
TRAINING DATASET
```

---

# 16. KVKK / Privacy-by-Design

Model lokal çalışsa bile training datasına gereksiz kişisel veri koymamak en temiz yaklaşımdır.

Özellikle:

- ad soyad
- telefon
- e-posta
- oda numarası
- rezervasyon numarası
- pasaport
- kimlik
- ödeme bilgileri
- doğum tarihi
- sağlık bilgileri
- çocuk bilgileri

generic model training datasetine ham haliyle girmemeli.

Örnek raw:

```text
Merhaba ben Ahmet Yılmaz 1407 numaralı odadayım.
+90 532 123 45 67 numaram.
Yarınki transferimi 07:30'a alabilir misiniz?
```

Anonymized:

```text
Merhaba ben <GUEST_NAME>, <ROOM_NUMBER> numaralı odadayım.
<PHONE_NUMBER> numaram.
Yarınki transferimi 07:30'a alabilir misiniz?
```

Daha iyisi, gereksizse:

```text
Yarınki transferimi 07:30'a alabilir misiniz?
```

Dataset'e privacy metadata eklenebilir:

```json
{
  "contains_pii": false,
  "contains_sensitive_data": false,
  "requires_guest_context": true,
  "allowed_for_training": true
}
```

---

# 17. Dataset Schema

Sadece question-answer formatı yeterli değil.

Önerilen yapı:

```json
{
  "id": "tourism_tr_001238",
  "language": "tr",
  "domain": "hotel",
  "category": "front_office",
  "intent": "late_checkout_request",

  "entities": {
    "requested_time": "17:00"
  },

  "user_message": "Odayı beşe kadar tutabilir miyiz?",

  "requires_hotel_data": true,

  "required_information": [
    "late_checkout_policy",
    "availability",
    "price"
  ],

  "expected_action": "lookup_hotel_policy",

  "response_strategy": "retrieve_then_answer"
}
```

Başka örnek:

```json
{
  "language": "en",
  "domain": "hotel",
  "category": "housekeeping",
  "intent": "extra_towel_request",

  "user_message": "could u send 2 more towels pls",

  "entities": {
    "item": "towel",
    "quantity": 2
  },

  "requires_hotel_data": false,
  "expected_action": "create_housekeeping_request"
}
```

---

# 18. SFT dataset formatı

Chat model fine-tuning için:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a multilingual hospitality AI assistant."
    },
    {
      "role": "user",
      "content": "Odayı biraz geç teslim edebilir miyim?"
    },
    {
      "role": "assistant",
      "content": "{\"intent\":\"late_checkout_request\",\"requires_hotel_data\":true,\"action\":\"lookup_hotel_policy\"}"
    }
  ]
}
```

Modelin görevi yapılandırılmış reasoning / routing olabilir.

Final natural-language response daha sonra application layer tarafından üretilebilir.

---

# 19. Dataset kaynakları

## A. Public / licensed documents

- Hotel fact sheets
- Hotel FAQ
- Service descriptions
- Restaurant information
- Spa documents
- Activity descriptions
- Official tourism documents

Lisans kontrolü yapılmalı.

## B. Real user messages

Yasal ve etik şartlarla anonimleştirilmiş gerçek mesajlar yüksek değer taşır.

Çünkü model:

```text
havlu getirirmisiniz
wifi şifresi ney
room dirty
where breakfast
```

gibi doğal / bozuk / kısa user language öğrenir.

## C. Synthetic data

LLM ile kontrollü synthetic utterance üretilebilir.

Örnek source fact:

```text
Breakfast is served between 07:00 and 10:30.
```

Synthetic surface forms:

```text
kahvaltı kaçta
kahvaltıyı kaçırdım mı
breakfast until what time
Wann endet das Frühstück?
```

Ancak factual answer source fact'e bağlı kalmalı.

## D. Edge / negative cases

Dataset şunları da içermeli:

- Unknown information
- Ambiguous request
- Unsafe request
- Irrelevant request
- Escalation
- Missing context
- Tool failure
- Prompt injection
- Off-topic

---

# 20. Annotation Guideline

Dataset label'ları tutarlı olmak zorunda.

Örnek:

```text
"oda çok sıcak"
```

Bu:

```text
complaint?
technical_request?
air_conditioning_issue?
```

hangi label?

Bunu annotation guideline belirler.

Her intent için:

```text
Definition
Inclusion criteria
Exclusion criteria
Positive examples
Negative examples
Ambiguous examples
Required entities
Allowed parent class
Department
Action
```

tanımlanmalı.

---

# 21. Dataset Quality Validation

Otomatik validation pipeline:

```text
Duplicate detection
Semantic duplicate detection
Label consistency
Language validation
Entity schema validation
PII detection
Ontology constraint validation
Class imbalance check
Data leakage check
Train/test overlap check
```

---

# 22. Train / Validation / Test Split

Sadece random split yapılmamalı.

Örnek:

```text
kahvaltı kaçta?
kahvaltı ne zaman?
kahvaltı saatleri nedir?
```

aynı semantic group'tur.

Bunlar farklı split'lere dağılırsa **data leakage** oluşur.

### Data leakage

Modelin test setindeki bilginin benzerini training sırasında görmesi ve gerçek performanstan daha yüksek sonuç vermesidir.

Öneri:

```text
Train:      85%
Validation: 7.5%
Test:       7.5%
```

Semantic group bazlı split.

---

# 23. Baseline

Fine-tuning'den önce base model test edilir.

Buna **baseline** denir.

Amaç:

> Fine-tuning gerçekten performans artırdı mı?

Deney:

```text
Base Multilingual LLM
vs
Generic SFT
vs
Ontology-Guided Hospitality SFT
```

---

# 24. Model seçimi

İlk aşamada büyük model gerekmiyor.

Development için:

```text
0.5B – 1.5B
```

İlk ciddi model:

```text
~3B
```

Daha sonra:

```text
7B
```

Cloud veya optimize local training ile denenebilir.

Ana kriterler:

- Multilingual capability
- Instruct / chat variant
- License
- Hugging Face support
- PEFT / LoRA compatibility
- Quantization support
- Context length
- Tool-use capability
- Structured output reliability

---

# 25. SFT — Supervised Fine-Tuning

Önceden eğitilmiş modelin etiketli örneklerle belirli davranışlara adapte edilmesidir.

Bizim durumda:

```text
Base Multilingual LLM
      ↓
Hospitality Dataset
      ↓
SFT
      ↓
Domain-Adapted Hospitality Model
```

---

# 26. LoRA

**Low-Rank Adaptation**

Modelin tüm weight'lerini yeniden eğitmek yerine küçük trainable adapter matrisleri ekler.

Avantaj:

- Daha az VRAM
- Daha hızlı training
- Daha küçük checkpoint
- Aynı base model üzerinde farklı adapter'lar

Örnek:

```text
Base Model
├── hospitality-general-lora
├── hotel-a-style-lora
├── hotel-b-style-lora
└── travel-agent-lora
```

Hotel-specific adapter varsa bilgi değil, mümkünse **behavior / style** öğrenmeli.

---

# 27. QLoRA

**Quantized Low-Rank Adaptation**

Base modeli 4-bit quantized olarak bellekte tutup LoRA adapter'larını train eder.

```text
7B Base LLM
      ↓
4-bit Quantization
      ↓
Frozen Base Weights
      +
Trainable LoRA
```

Consumer GPU'larda fine-tuning için çok değerlidir.

---

# 28. Eğitim kavramları

## Batch size

Bir training step'te modele verilen örnek sayısı.

## Gradient accumulation

GPU batch_size=1 alabiliyorsa birkaç step'in gradient'lerini biriktirip daha büyük effective batch elde eder.

```text
batch_size = 1
gradient_accumulation_steps = 8

effective batch ≈ 8
```

## Gradient checkpointing

Activations'ın tamamını VRAM'de tutmak yerine bazılarını gerektiğinde yeniden hesaplar.

Avantaj:

- Daha düşük VRAM

Dezavantaj:

- Daha yavaş training

## Epoch

Modelin tüm training datasetini bir kez görmesi.

## Learning rate

Weight update büyüklüğünü kontrol eder.

## Loss

Modelin tahmininin ground-truth'tan ne kadar uzak olduğunu ölçen training objective.

---

# 29. Evaluation Benchmark

Modeli sadece “güzel cevap veriyor” diye değerlendirmemeliyiz.

Ölçülebilir benchmark:

```text
Intent Accuracy
Entity Extraction F1
Department Routing Accuracy
Tool Selection Accuracy
Knowledge Dependency Accuracy
Multilingual Consistency
Hallucination Rate
Unknown Handling
Safety / Privacy Behavior
Structured Output Validity
```

---

# 30. Ablation Study

**Ablation study**, sistemin bir bileşenini çıkarıp performansın nasıl değiştiğini ölçer.

Örnek:

```text
Model + ontology labels
vs
Model without ontology labels
```

Başka örnek:

```text
Multilingual SFT
vs
English-only SFT

Ontology-guided dataset
vs
flat intent labels

Entity supervision
vs
no entity supervision
```

Akademik çalışma açısından çok değerlidir.

---

# 31. Akademik araştırma framing

Olası çalışma başlıkları:

> **Multilingual Hospitality Intent Ontology for Domain-Adaptive Large Language Models**

veya:

> **A Multilingual Ontology and Instruction Dataset for Hospitality-Specific Large Language Models**

Olası research question:

> Can a domain-specific multilingual hospitality ontology improve intent understanding, entity extraction, routing and tool selection in small open-source language models?

Deney:

```text
Base model
vs
Generic SFT
vs
Ontology-guided Hospitality SFT
```

Diller:

```text
TR
EN
DE
RU
```

Metrikler:

```text
intent accuracy
entity extraction F1
department routing accuracy
tool selection accuracy
cross-lingual consistency
hallucination rate
```

---

# 32. Product Architecture

```text
Guest
  ↓
Privacy / PII Layer
  ↓
Tourism Foundation Model
  ↓
Intent + Entities + Action
  ↓
┌─────────────────────────────┐
│ Hotel RAG                   │
│ PMS                         │
│ CRM                         │
│ Housekeeping API            │
│ Reservation API             │
│ Activity API                │
│ External Tourism Knowledge  │
└─────────────────────────────┘
  ↓
Final Response / Action
```

---

# 33. RAG'in rolü

**RAG — Retrieval-Augmented Generation**

Modelin güncel veya hotel-specific bilgiyi kendi weight'lerinden üretmek yerine dış knowledge base'ten retrieve ederek kullanmasıdır.

Fine-tuning:

```text
how to behave
how to classify
how to route
how to use tools
hospitality semantics
```

RAG:

```text
restaurant hours
pool hours
hotel policies
activities
prices
room information
spa information
destination content
```

---

# 34. Tool / API layer

Model structured action üretir.

Örnek:

```json
{
  "intent": "extra_towel_request",
  "department": "housekeeping",
  "action": "create_housekeeping_request",
  "entities": {
    "item": "towel",
    "quantity": 2
  }
}
```

Backend:

```text
→ housekeeping task oluşturur
```

Başka örnek:

```json
{
  "intent": "facility_hours",
  "facility": "pool",
  "action": "retrieve_hotel_knowledge"
}
```

Backend / RAG:

```text
→ Hotel X Main Pool: 08:00–19:00
```

---

# 35. Local development stack

Önerilen ortam:

```text
Windows
↓
WSL2
↓
Ubuntu
↓
Python
↓
PyTorch + CUDA
```

Python / ML stack:

```text
pandas
numpy
scikit-learn
sentence-transformers
torch
transformers
datasets
peft
trl
bitsandbytes
jupyter
```

Sonradan:

```text
vLLM
FastAPI
MLflow / Weights & Biases
DVC
DuckDB / Parquet
```

gibi araçlar eklenebilir.

---

# 36. Local hardware

Mevcut sistem:

```text
CPU: Ryzen 5 5600X — 6C / 12T
GPU: RTX 4060 — 8 GB VRAM
RAM: 16 GB
Storage:
  ~466 GB NVMe
  ~224 GB SATA SSD
```

Bu sistem:

```text
Ontology Engineering        ✅
Dataset Engineering         ✅
Embeddings                  ✅
Clustering                  ✅
Small Model Training        ✅
1–3B QLoRA                  ✅ / çok uygun
7B Quantized Inference      ✅
7B QLoRA                    ⚠️ optimizasyon gerekir
Large-scale Pretraining     ❌ / zaten hedef değil
```

İlk önerilen upgrade:

```text
32 GB RAM = 2×16 GB DDR4-3200 CL16
```

---

# 37. Repository Structure

Önerilen başlangıç repo yapısı:

```text
multilingual-hospitality-ai/
│
├── README.md
│
├── docs/
│   ├── project-roadmap.md
│   ├── ontology-methodology.md
│   ├── annotation-guidelines.md
│   └── research-notes.md
│
├── ontology/
│   ├── concepts.csv
│   ├── relations.csv
│   ├── lexical-layer.csv
│   └── (OWL export planned)
│
├── data/config/
│   └── hosia_v0.1_intents.json
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── synthetic/
│   └── benchmark/
│
├── scripts/
│   ├── collect/
│   ├── preprocess/
│   ├── anonymize/
│   ├── validate/
│   ├── embeddings/
│   └── clustering/
│
├── training/
│   ├── configs/
│   ├── sft/
│   └── qlora/
│
├── evaluation/
│   ├── benchmarks/
│   ├── metrics/
│   └── reports/
│
├── inference/
│   ├── server/
│   └── examples/
│
├── notebooks/
│
└── tests/
```

---

# 38. Önerilen çalışma sırası

## Phase 0 — Scope

- [ ] Hospitality scope'u netleştir
- [ ] İlk dilleri belirle
- [ ] Competency Questions yaz
- [ ] Research question taslağı oluştur

## Phase 1 — Ontology v0.1

- [ ] 100–150 canonical concept çıkar
- [ ] Parent-child hierarchy
- [ ] Relation / property listesi
- [ ] Intent taxonomy
- [ ] Action taxonomy
- [ ] InformationDependency taxonomy
- [ ] Multilingual lexical labels
- [ ] Source mapping
- [ ] Definition yazımı

## Phase 2 — Ontology Validation

- [ ] Spreadsheet validator
- [ ] Duplicate detection
- [ ] Invalid parent detection
- [ ] Broken relation detection
- [ ] Circular hierarchy detection
- [ ] Competency Question review
- [ ] Protégé / OWL export

## Phase 3 — Corpus

- [ ] Public source listesi
- [ ] License tracking
- [ ] FAQ collection
- [ ] Hotel content collection
- [ ] Guest utterance collection
- [ ] Synthetic generation rules
- [ ] PII / KVKK policy

## Phase 4 — Intent Discovery

- [ ] Sentence embeddings
- [ ] Clustering
- [ ] Candidate intent review
- [ ] Ontology update
- [ ] Canonicalization

## Phase 5 — Annotation

- [ ] Annotation guideline
- [ ] Intent labels
- [ ] Entity schema
- [ ] Department labels
- [ ] Action labels
- [ ] Knowledge dependency labels
- [ ] Multilingual examples

## Phase 6 — Dataset v1

İlk hedef:

```text
20K–50K high-quality examples
```

Daha sonra:

```text
100K–200K
```

Dataset:

```text
TR
EN
DE
RU
```

ama conceptual layer dil bağımsız.

## Phase 7 — Quality

- [ ] Duplicates
- [ ] Semantic duplicates
- [ ] Leakage
- [ ] PII
- [ ] Language
- [ ] Label consistency
- [ ] Class balance
- [ ] JSON schema validation

## Phase 8 — Baseline

- [ ] Multilingual base model seç
- [ ] Base model benchmark
- [ ] Structured output test
- [ ] Zero-shot intent evaluation

## Phase 9 — Fine-Tuning

- [ ] 0.5B–1.5B development run
- [ ] ~3B serious model
- [ ] QLoRA
- [ ] Training logs
- [ ] Checkpoints
- [ ] Hyperparameter experiments

## Phase 10 — Evaluation

- [ ] Intent Accuracy
- [ ] Entity F1
- [ ] Routing Accuracy
- [ ] Tool Accuracy
- [ ] Dependency Accuracy
- [ ] Cross-lingual consistency
- [ ] Hallucination
- [ ] Privacy
- [ ] Ablation studies

## Phase 11 — Product Prototype

- [ ] Local inference
- [ ] vLLM / serving layer
- [ ] RAG
- [ ] Hotel-specific knowledge
- [ ] PMS / CRM tools
- [ ] Housekeeping
- [ ] Activity API
- [ ] Human escalation

## Phase 12 — Research / Open Source

- [ ] Dataset card
- [ ] Model card
- [ ] Ontology documentation
- [ ] GitHub repository
- [ ] Hugging Face dataset
- [ ] Hugging Face adapter/model
- [ ] Evaluation report
- [ ] Paper / preprint

---

# 39. İlk somut deliverable — güncel durum

İlk ontology seed dosyaları ve sentetik intent taslağı artık mevcut. Bunlar henüz hedeflenen 100–150 concept kapsamı veya insan onaylı dataset değildir. Model seçimi/eğitiminden önce sıradaki gerekli işler:

> **Ontology kapsamını gözden geçir + mevcut dataset taslağını insan incelemesine hazırla.**

Başlangıç dosyaları:

```text
ontology/concepts.csv
ontology/relations.csv
ontology/lexical-layer.csv
data/config/hosia_v0.1_intents.json
```

İlk hedef:

```text
100–150 canonical concepts
```

Her concept için:

```text
id
concept
type
parent
definition
source
status
```

Her relation için:

```text
subject
relation
object
source
```

Her lexical mapping için:

```text
concept
language
preferred_label
synonyms
surface_forms
```

---

# 40. Teknik milestone — güncel durum

Ontology CSV'leri ve temel validator mevcut. JSON/YAML export, OWL/RDF ve geniş corpus annotation sonraki işlerdir:

```text
ontology CSV
    ↓
Python validator
    ↓
JSON / YAML export
    ↓
OWL / RDF
    ↓
Multilingual lexical layer
    ↓
Corpus labeling
```

Bu aşamadan sonra artık gerçek dataset engineering pipeline'ına geçilmiş olur.

---

# 41. Öğrenilecek AI Engineering konuları

Bu proje boyunca:

```text
Ontology Engineering
Dataset Engineering
NLP
Sentence Embeddings
Clustering
Multilingual Modeling
PyTorch
Hugging Face
SFT
LoRA / QLoRA
Quantization
Evaluation
Ablation Studies
RAG
Tool Use
Agentic AI
Inference
Production Serving
Privacy / KVKK
```

uygulamalı olarak öğrenilecek.

---

# 42. Ana teknik hedef

Projenin final yaklaşımı:

```text
Multilingual Base LLM
        ↓
Ontology-Guided Hospitality SFT
        ↓
Hospitality Foundation Model
        ↓
Privacy Layer
        ↓
Hotel-Specific RAG
        ↓
Tools / APIs
        ↓
PMS / CRM / Housekeeping
        ↓
Production Assistant
```

Ve research karşılaştırması:

```text
Base Multilingual LLM
vs
Generic SFT
vs
Ontology-Guided Hospitality SFT
```

Bu yapı hem:

- AI Engineering öğrenme projesi
- akademik çalışma
- Hugging Face / GitHub portföy projesi
- otellere satılabilecek gerçek ürün altyapısı

olarak değerlendirilebilir.
