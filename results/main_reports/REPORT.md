# 🏗️ Drywall Segmentation — Complete Training Report

> **Generated**: `2026-04-15 00:25:01`  
> **GPU**: NVIDIA GeForce RTX 3060 Laptop GPU (5 GB VRAM)  
> **OS**: Windows-10-10.0.26200-SP0  
> **Python**: 3.11.15  |  **PyTorch**: 2.5.1+cu121  |  **CUDA**: 12.1

> **Total wall-clock time**: 62.7 min

---
## 📊 Executive Summary

| Task | Model | Loss fn | Mask Source | Epochs | Test mIoU | Test Dice | Train Time | Infer ms |
|------|-------|---------|-------------|:------:|:---------:|:---------:|:----------:|:--------:|
| ✅ **Tapping** | `CIDAS/clipseg-rd64-refined` | Dice + wBCE | SAM-generated masks from bounding-b… | 20 | **0.3109** | **0.4532** | 8.5 min | 188.2 |
| ✅ **Cracks** | `CIDAS/clipseg-rd64-refined` | Dice + wBCE | Polygon annotations (ground truth s… | 20 | **0.3852** | **0.5214** | 48.7 min | 47.7 |

---
## 📈 Visual Comparison

![Bar Comparison](plots/bar_comparison.png)

![Combined Overview](plots/combined_overview.png)


---
## 🧱 Task: Tapping

### ⚙️ Configuration

| Parameter | Value |
|-----------|-------|
| Run status | `✅ Success` |
| Wall-clock time | `10.1 min` |
| Model | `CIDAS/clipseg-rd64-refined` |
| Text prompt | `segment taping area` |
| Epochs | `20` |
| Batch size | `8` |
| Learning rate | `5e-05` |
| Loss function | `Dice + weighted BCE (pos_weight=10)` |
| Mixed precision | `FP16 (AMP)` |
| Backbone | `CLIP encoder (frozen)` |
| Device | `cuda` |
| Seed | `42` |
| Mask source | SAM-generated masks from bounding-box annotations |

### 🎯 Final Test Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Test mIoU** | **`0.3109`** | Fair (0.3–0.5) |
| **Test Dice** | **`0.4532`** | Fair (0.45–0.65) |
| Train time (net) | `8.48 min` | GPU training only |
| Avg inference | `188.15 ms/image` | CLIPSeg single forward pass |
| Throughput | `5.3 img/s` | at inference |

### 🏆 Best Epoch Summary

| Metric | Best Epoch Value |
|--------|-----------------|
| Best epoch | `16` |
| Best val mIoU | `0.310909` |
| Best val Dice | `0.453220` |
| Val loss at best | `1.198724` |
| Train loss at best | `1.281015` |

### 📉 Convergence Analysis

| Metric | Value |
|--------|-------|
| Epoch with largest mIoU gain | Epoch `3` (+`0.0689`) |
| Average per-epoch mIoU gain | `+0.0140` |
| Total mIoU improvement | `+0.2655` (epoch 1→last) |
| Plateau onset (Δ < 0.0005) | `19` |
| Final val mIoU | `0.307525` |
| Final val Dice | `0.449329` |
| Train loss range | `1.262205` → `2.261520` |
| Val loss range | `1.188636` → `1.985786` |

### 📉 Loss Curves

![Tapping Loss Curves](plots/tapping_loss.png)


### 📈 Validation Metrics Over Epochs

![Tapping Metrics](plots/tapping_metrics.png)


### 📋 Per-Epoch Training History

| Epoch | Train Loss | Val Loss | Val mIoU | Val Dice |
|------:|----------:|----------:|----------:|----------:|
|     1 | 2.261520 | 1.985786 | 0.042010 | 0.068231 |
|     2 | 1.948070 | 1.887710 | 0.093299 | 0.151159 |
|     3 | 1.875380 | 1.762265 | 0.162210 | 0.258070 |
|     4 | 1.762565 | 1.631696 | 0.195279 | 0.309161 |
|     5 | 1.675795 | 1.538341 | 0.233633 | 0.361469 |
|     6 | 1.582651 | 1.464270 | 0.267557 | 0.405315 |
|     7 | 1.544959 | 1.380296 | 0.255386 | 0.388758 |
|     8 | 1.454678 | 1.320703 | 0.280402 | 0.419164 |
|     9 | 1.396054 | 1.283191 | 0.277564 | 0.414556 |
|    10 | 1.386550 | 1.260506 | 0.291563 | 0.431553 |
|    11 | 1.356491 | 1.241507 | 0.298125 | 0.439038 |
|    12 | 1.322433 | 1.223783 | 0.301037 | 0.441844 |
|    13 | 1.315216 | 1.210487 | 0.298689 | 0.439060 |
|    14 | 1.300537 | 1.202980 | 0.298046 | 0.438376 |
|    15 | 1.271274 | 1.197960 | 0.306100 | 0.447503 |
|    16 | 1.281015 | 1.198724 | 0.310909 | 0.453220 |
|    17 | 1.267790 | 1.192571 | 0.308596 | 0.450613 |
|    18 | 1.269086 | 1.189398 | 0.307378 | 0.449179 |
|    19 | 1.262205 | 1.188862 | 0.307618 | 0.449443 |
|    20 | 1.264700 | 1.188636 | 0.307525 | 0.449329 |


---
## 🔍 Task: Cracks

### ⚙️ Configuration

| Parameter | Value |
|-----------|-------|
| Run status | `✅ Success` |
| Wall-clock time | `52.6 min` |
| Model | `CIDAS/clipseg-rd64-refined` |
| Text prompt | `segment crack` |
| Epochs | `20` |
| Batch size | `8` |
| Learning rate | `3e-06` |
| Loss function | `Dice + weighted BCE (pos_weight=5)` |
| Mixed precision | `FP16 (AMP)` |
| Backbone | `CLIP encoder (frozen)` |
| Device | `cuda` |
| Seed | `42` |
| Mask source | Polygon annotations (ground truth segmentation) |

### 🎯 Final Test Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Test mIoU** | **`0.3852`** | Fair (0.3–0.5) |
| **Test Dice** | **`0.5214`** | Fair (0.45–0.65) |
| Train time (net) | `48.70 min` | GPU training only |
| Avg inference | `47.70 ms/image` | CLIPSeg single forward pass |
| Throughput | `21.0 img/s` | at inference |

### 🏆 Best Epoch Summary

| Metric | Best Epoch Value |
|--------|-----------------|
| Best epoch | `20` |
| Best val mIoU | `0.385183` |
| Best val Dice | `0.521402` |
| Val loss at best | `0.783860` |
| Train loss at best | `0.785804` |

### 📉 Convergence Analysis

| Metric | Value |
|--------|-------|
| Epoch with largest mIoU gain | Epoch `2` (+`0.0413`) |
| Average per-epoch mIoU gain | `+0.0032` |
| Total mIoU improvement | `+0.0605` (epoch 1→last) |
| Plateau onset (Δ < 0.0005) | `12` |
| Final val mIoU | `0.385183` |
| Final val Dice | `0.521402` |
| Train loss range | `0.781656` → `1.248442` |
| Val loss range | `0.783860` → `0.979612` |

### 📉 Loss Curves

![Cracks Loss Curves](plots/cracks_loss.png)


### 📈 Validation Metrics Over Epochs

![Cracks Metrics](plots/cracks_metrics.png)


### 📋 Per-Epoch Training History

| Epoch | Train Loss | Val Loss | Val mIoU | Val Dice |
|------:|----------:|----------:|----------:|----------:|
|     1 | 1.248442 | 0.979612 | 0.324710 | 0.460280 |
|     2 | 0.981106 | 0.863630 | 0.365972 | 0.503166 |
|     3 | 0.874601 | 0.832251 | 0.371460 | 0.507347 |
|     4 | 0.838074 | 0.819410 | 0.373382 | 0.508758 |
|     5 | 0.824196 | 0.812227 | 0.375455 | 0.510885 |
|     6 | 0.815571 | 0.806532 | 0.376979 | 0.512474 |
|     7 | 0.808245 | 0.802227 | 0.378613 | 0.514297 |
|     8 | 0.802653 | 0.798293 | 0.379792 | 0.515541 |
|     9 | 0.799894 | 0.795009 | 0.380996 | 0.516872 |
|    10 | 0.794842 | 0.792646 | 0.382064 | 0.518045 |
|    11 | 0.792328 | 0.790166 | 0.382782 | 0.518801 |
|    12 | 0.789162 | 0.788240 | 0.383272 | 0.519300 |
|    13 | 0.788806 | 0.786732 | 0.383709 | 0.519754 |
|    14 | 0.786528 | 0.785761 | 0.384202 | 0.520308 |
|    15 | 0.785850 | 0.785205 | 0.384729 | 0.520923 |
|    16 | 0.785150 | 0.784509 | 0.384862 | 0.521049 |
|    17 | 0.784770 | 0.784169 | 0.385039 | 0.521247 |
|    18 | 0.781656 | 0.783979 | 0.385142 | 0.521360 |
|    19 | 0.785723 | 0.783878 | 0.385177 | 0.521396 |
|    20 | 0.785804 | 0.783860 | 0.385183 | 0.521402 |


---
## 📄 Raw Metrics JSON

<details>
<summary><b>Tapping raw JSON</b></summary>


```json
{
  "task": "drywall_taping",
  "prompt": "segment taping area",
  "seed": 42,
  "epochs": 20,
  "batch_size": 8,
  "lr": 5e-05,
  "test_mIoU": 0.31090903323742913,
  "test_Dice": 0.4532198440772491,
  "train_time_min": 8.48,
  "avg_infer_ms": 188.15,
  "model_id": "CIDAS/clipseg-rd64-refined",
  "device": "cuda",
  "history": [
    {
      "epoch": 1,
      "train_loss": 2.2615197867155077,
      "val_loss": 1.9857855183737618,
      "val_mIoU": 0.04201025391112399,
      "val_Dice": 0.06823079209276994
    },
    {
      "epoch": 2,
      "train_loss": 1.9480700209736823,
      "val_loss": 1.8877098730632238,
      "val_mIoU": 0.09329932755512885,
      "val_Dice": 0.15115903064388245
    },
    {
      "epoch": 3,
      "train_loss": 1.8753796100616456,
      "val_loss": 1.76226502373105,
      "val_mIoU": 0.16220954658497,
      "val_Dice": 0.2580704605837894
    },
    {
      "epoch": 4,
      "train_loss": 1.7625649020075798,
      "val_loss": 1.6316956451960973,
      "val_mIoU": 0.19527928377374304,
      "val_Dice": 0.3091607229800062
    },
    {
      "epoch": 5,
      "train_loss": 1.6757949143648148,
      "val_loss": 1.5383407388414656,
      "val_mIoU": 0.23363290140743623,
      "val_Dice": 0.36146890741167337
    },
    {
      "epoch": 6,
      "train_loss": 1.582651386409998,
      "val_loss": 1.4642700865155174,
      "val_mIoU": 0.2675571172509615,
      "val_Dice": 0.40531549638377046
    },
    {
      "epoch": 7,
      "train_loss": 1.544958844780922,
      "val_loss": 1.3802955888566517,
      "val_mIoU": 0.25538619458050577,
      "val_Dice": 0.388758006716776
    },
    {
      "epoch": 8,
      "train_loss": 1.4546778120100499,
      "val_loss": 1.3207032907576788,
      "val_mIoU": 0.28040189681007516,
      "val_Dice": 0.41916445808756475
    },
    {
      "epoch": 9,
      "train_loss": 1.3960542052984237,
      "val_loss": 1.2831914453279405,
      "val_mIoU": 0.2775638970635267,
      "val_Dice": 0.4145557276495951
    },
    {
      "epoch": 10,
      "train_loss": 1.3865504093468188,
      "val_loss": 1.2605058976582117,
      "val_mIoU": 0.29156329771504247,
      "val_Dice": 0.4315528588983096
    },
    {
      "epoch": 11,
      "train_loss": 1.356490793824196,
      "val_loss": 1.241507155554635,
      "val_mIoU": 0.29812461593870454,
      "val_Dice": 0.43903826260279716
    },
    {
      "epoch": 12,
      "train_loss": 1.3224327437579633,
      "val_loss": 1.2237833028747922,
      "val_mIoU": 0.3010372701198819,
      "val_Dice": 0.44184430644824974
    },
    {
      "epoch": 13,
      "train_loss": 1.3152160309255123,
      "val_loss": 1.210486976873307,
      "val_mIoU": 0.29868943444601337,
      "val_Dice": 0.4390597002398316
    },
    {
      "epoch": 14,
      "train_loss": 1.3005368635058403,
      "val_loss": 1.2029803139822823,
      "val_mIoU": 0.298046112406054,
      "val_Dice": 0.43837601932016185
    },
    {
      "epoch": 15,
      "train_loss": 1.2712735369801522,
      "val_loss": 1.1979597040585108,
      "val_mIoU": 0.30609978704879043,
      "val_Dice": 0.4475027431079768
    },
    {
      "epoch": 16,
      "train_loss": 1.281015431880951,
      "val_loss": 1.198723744778406,
      "val_mIoU": 0.31090903323742913,
      "val_Dice": 0.4532198440772491
    },
    {
      "epoch": 17,
      "train_loss": 1.2677897103130817,
      "val_loss": 1.1925713022549946,
      "val_mIoU": 0.308595894026033,
      "val_Dice": 0.45061331436080626
    },
    {
      "epoch": 18,
      "train_loss": 1.269086489826441,
      "val_loss": 1.1893980389549619,
      "val_mIoU": 0.3073779616484954,
      "val_Dice": 0.44917918284751324
    },
    {
      "epoch": 19,
      "train_loss": 1.2622050516307355,
      "val_loss": 1.1888623436292012,
      "val_mIoU": 0.3076183035708755,
      "val_Dice": 0.44944340479967326
    },
    {
      "epoch": 20,
      "train_loss": 1.2647004708647729,
      "val_loss": 1.188636405127389,
      "val_mIoU": 0.3075250838142545,
      "val_Dice": 0.4493293948113385
    }
  ]
}
```

</details>

<details>
<summary><b>Cracks raw JSON</b></summary>


```json
{
  "task": "crack_segmentation",
  "prompt": "segment crack",
  "seed": 42,
  "epochs": 20,
  "batch_size": 8,
  "lr": 3e-06,
  "test_mIoU": 0.38518305833775157,
  "test_Dice": 0.5214024794447562,
  "train_time_min": 48.7,
  "avg_infer_ms": 47.7,
  "model_id": "CIDAS/clipseg-rd64-refined",
  "device": "cuda",
  "history": [
    {
      "epoch": 1,
      "train_loss": 1.2484424281830673,
      "val_loss": 0.9796120652446041,
      "val_mIoU": 0.3247101410193609,
      "val_Dice": 0.46028042582770806
    },
    {
      "epoch": 2,
      "train_loss": 0.9811061935939824,
      "val_loss": 0.8636301305558947,
      "val_mIoU": 0.3659715977317974,
      "val_Dice": 0.5031664492449636
    },
    {
      "epoch": 3,
      "train_loss": 0.8746013766782466,
      "val_loss": 0.8322512593534258,
      "val_mIoU": 0.3714595483086048,
      "val_Dice": 0.507347134585703
    },
    {
      "epoch": 4,
      "train_loss": 0.8380740741111713,
      "val_loss": 0.8194099543271242,
      "val_mIoU": 0.37338207461253214,
      "val_Dice": 0.5087576183346553
    },
    {
      "epoch": 5,
      "train_loss": 0.824196336211661,
      "val_loss": 0.8122268639228962,
      "val_mIoU": 0.3754546600277035,
      "val_Dice": 0.5108852570416745
    },
    {
      "epoch": 6,
      "train_loss": 0.8155714353369601,
      "val_loss": 0.8065322518348694,
      "val_mIoU": 0.3769787067292342,
      "val_Dice": 0.5124742267370145
    },
    {
      "epoch": 7,
      "train_loss": 0.808244703868248,
      "val_loss": 0.8022270145239654,
      "val_mIoU": 0.3786129852398465,
      "val_Dice": 0.5142967299852643
    },
    {
      "epoch": 8,
      "train_loss": 0.8026534223467722,
      "val_loss": 0.7982931232010877,
      "val_mIoU": 0.37979180029616605,
      "val_Dice": 0.5155411338601578
    },
    {
      "epoch": 9,
      "train_loss": 0.7998939117128845,
      "val_loss": 0.7950091476793643,
      "val_mIoU": 0.38099639564820137,
      "val_Dice": 0.5168720718959632
    },
    {
      "epoch": 10,
      "train_loss": 0.794842082139944,
      "val_loss": 0.7926459577348497,
      "val_mIoU": 0.3820639460189959,
      "val_Dice": 0.5180452589387883
    },
    {
      "epoch": 11,
      "train_loss": 0.7923279411299935,
      "val_loss": 0.790165685945087,
      "val_mIoU": 0.3827821976645857,
      "val_Dice": 0.5188005273533556
    },
    {
      "epoch": 12,
      "train_loss": 0.7891615196313272,
      "val_loss": 0.7882396002610524,
      "val_mIoU": 0.3832719973521006,
      "val_Dice": 0.5193003850794745
    },
    {
      "epoch": 13,
      "train_loss": 0.7888059967944964,
      "val_loss": 0.7867316742738087,
      "val_mIoU": 0.3837088910131796,
      "val_Dice": 0.5197536011272023
    },
    {
      "epoch": 14,
      "train_loss": 0.7865279025538674,
      "val_loss": 0.7857607823831064,
      "val_mIoU": 0.38420181424586897,
      "val_Dice": 0.5203080050554717
    },
    {
      "epoch": 15,
      "train_loss": 0.7858504300010937,
      "val_loss": 0.7852047849584509,
      "val_mIoU": 0.3847293335349036,
      "val_Dice": 0.5209229056622485
    },
    {
      "epoch": 16,
      "train_loss": 0.7851499593235705,
      "val_loss": 0.7845091541608175,
      "val_mIoU": 0.38486208917379583,
      "val_Dice": 0.5210485072404175
    },
    {
      "epoch": 17,
      "train_loss": 0.7847701316661231,
      "val_loss": 0.7841687076621585,
      "val_mIoU": 0.38503946540281014,
      "val_Dice": 0.5212466963734759
    },
    {
      "epoch": 18,
      "train_loss": 0.7816560563650433,
      "val_loss": 0.7839791037418224,
      "val_mIoU": 0.3851421330218422,
      "val_Dice": 0.521359649482921
    },
    {
      "epoch": 19,
      "train_loss": 0.7857227751662611,
      "val_loss": 0.7838782118426428,
      "val_mIoU": 0.38517656138496587,
      "val_Dice": 0.521395766679153
    },
    {
      "epoch": 20,
      "train_loss": 0.7858042562696077,
      "val_loss": 0.7838600021821481,
      "val_mIoU": 0.38518305833775157,
      "val_Dice": 0.5214024794447562
    }
  ]
}
```

</details>


---

*Report auto-generated by `main.py` on 2026-04-15 00:25:01.*