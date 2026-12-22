# 엘리스 클라우드 GPU 활용 기록: 캐스터 받침판 대리모델 학습 실험

LPM(로드포트) 하단 캐스터 받침판의 구조해석(midas NFX) 데이터로 **GP(가우스 과정)** 와 **MLP(다층 퍼셉트론)** 대리모델을 만들고, 엘리스 클라우드 GPU에서 학습 실험 [0]~[8]을 돌린 기록이다.

> 한 줄 결론: **GPU, CPU 역할 분담으로 연산 리소스를 최적 배분했다.** 대규모 반복 학습은 GPU, 소규모 계산과 실사용 예측은 CPU에 맡겼다. 데이터 양 영향 분석([4])은 GPU로 모델 22,414개를 205.6초에 학습해 CPU(2,532.9초) 대비 약 12.3배 빨랐고, 50형상 GP 한 건 같은 작은 계산은 CPU가 더 빨랐다.

## 한눈에 보기

| 무엇을 | 결과 |
|---|---|
| **GPU 반복 검증** | 모델 22,414개를 GPU 205.6초에 학습, CPU 2,532.9초 대비 **약 12.3배** |
| **DOE 샘플 수 근거** | 학습 형상 40개부터 오차 감소 둔화, **50형상에서 미검출(FN) 0건**, 판정 정확도 94.9% |
| **대리모델 선정** | 9개 모델 비교, 학습 범위 안은 **GP(MAPE 1.95%, 미검출 0)** |
| **불확실성 보정** | GP σ 보정배수 **1.49~1.59**, '예측 + 2σ'를 최적화 제약에 사용 |
| **재현성** | [4]를 CPU로 다시 돌린 결과와 차이 **0.0%p** |
| **보안** | 학습 열만 가명화, AES-256-GCM 암호문만 반출, 결과 SHA-256 일치(25개 파일) |

![엘리스 클라우드 GPU 학습 구성도](images/architecture.webp)

> 응력 값은 같은 해석 모델끼리 비교하는 **상대 지표**이며 절대 안전율이 아니다([한계](#9-한계와-해석-시-주의) 참고).

## 목차

1. [실행 개요](#1-실행-개요)
2. [모델 선정: 구간별로 모델을 나눠 씀](#2-모델-선정-구간별로-모델을-나눠-씀)
3. [GPU를 쓴 이유: CPU 대 GPU 시간](#3-gpu를-쓴-이유-cpu-대-gpu-시간)
4. [단계별 실험 [0]~[8]](#4-단계별-실험-08)
5. [결과](#5-결과)
6. [보안: 암호문만 클라우드로](#6-보안-암호문만-클라우드로)
7. [실행 과정: 실행기 7단계](#7-실행-과정-실행기-7단계)
8. [코드 구조 그림](#8-코드-구조-그림)
9. [한계와 해석 시 주의](#9-한계와-해석-시-주의)
10. [재현 방법과 파일 구성](#10-재현-방법과-파일-구성)

> 각 절의 **▶ 자세히**를 누르면 표, 로그 캡처, 노트북 링크가 펼쳐진다.

---

## 1. 실행 개요

| 항목 | 내용 |
|---|---|
| 일시 | 2026-12-21 10:13 시작 |
| 인스턴스 | 엘리스 클라우드 1팀 인스턴스, **A100 80GB PCIe MIG 2g.20gb**, CPU 4코어(Intel Xeon Gold 6338), RAM 48 GiB |
| 환경 | torch 2.14.1+cu130, Python 3.10.13, CUDA 13.0 |
| 실행 방식 | 자체 제작 실행기(LPM 앨리스 GPU 실행기 2.0, ssh와 scp, 암호 묶음 업로드) |
| 원격 전체 시간 | **6,812초(약 1시간 54분)** |
| 결과 | 결과 파일 25개, SHA-256 일치, 원격 작업 폴더 자동 삭제 |

<details>
<summary><b>자세히: 단계별 소요 시간, 핵심 수치, 데이터 최적화, 모델링, 분석의 구분</b></summary>

단계별 소요 시간(초):

| [1] | [2] | [3] | [4] | [5] | [6] | [7] | [8] |
|---|---|---|---|---|---|---|---|
| 544.4 | 347.5 | 2,321.7 | 205.6 | 47.3 | 618.2 | 190.4 | 2,536.6 |

핵심 결과:

| 항목 | 값 |
|---|---|
| [4] 데이터 양 영향 분석 | 모델 22,414개, GPU 205.6초 대 CPU 2,532.9초, **약 12.3배** (로컬 RTX 3060 사전 시험은 5.95배) |
| [4] n=50 RMSE(정규화) 중앙값 | GP 0.0681, MLP 0.0750, 학습 수 10~50 모든 구간에서 GP가 낮음 |
| [4] 결론 | 학습 형상 40개부터 오차 감소가 둔해지고(GP 평균 오차 2.26% → 2.02%), 50형상에서 판정 정확도 94.9%, 미검출 0건 |
| [2] 작은 GP(50형상, float64) | GPU 279.0초, CPU 64.7초, **CPU 채택** |
| [7] CPU÷GPU 시간비 | T1 0.47, T2 0.22, T3 1.89 |
| [6] 불확실성 보정배수 | GP σ 1.49\~1.59, MLP 앙상블 4.43\~5.12 |

구조해석(CAE) 결과를 데이터로 만들고, 모델을 학습하고, 결과를 분석하는 세 덩어리로 나뉜다.

| 구분 | 하는 일 | 해당 단계 |
|---|---|---|
| **데이터 준비와 최적화** | 해석 결과 표 정리, log 변환, 표준화, 학습 열 가명화, 암호화 묶음 생성, 학습 데이터 양(형상 수) 결정 | 로컬 전처리, [4] 데이터 양 영향 분석 |
| **모델링** | MLP 5시드 앙상블, 50형상 GP(ARD Matern 5/2), 모델 구조 비교, 재학습과 모델 버전 기록 | [1], [2], [3], [5] |
| **분석** | 교차검증(5-fold, 80/20, 검증 8건), 판정 정확도와 미검출, 불확실성 보정, CPU 대 GPU 시간, 로컬 비교 | [1]~[8], 복원과 비교 |

데이터 양 영향 분석([4])이 "데이터 최적화"에 해당한다. 학습에 쓰는 형상 수를 10개에서 50개까지 바꿔 가며 무작위 200회씩 반복해, **몇 개의 해석 형상이 있으면 충분한가**를 통계(중앙값과 분포)로 판단한다.

</details>

---

## 2. 모델 선정: 구간별로 모델을 나눠 씀

| 적용 대상 | 모델 | 선정 근거 |
|---|---|---|
| 바퀴 하중(옆 가속도, 단차) | 두 구간 선형 회귀(piecewise linear regression) | MAE 0.054 kgf 로 GP(0.074)보다 정확하고, 범위 밖에서도 오차 0.001 kgf 미만 |
| 판 응력, 학습 범위 안쪽(t 6.5\~14 mm) | GP | 9개 모델 중 오차 최소(MAPE 1.95 %), 미검출 0, 신뢰구간(σ)을 최적화 제약에 씀 |
| 판 응력, 범위 끝(t 6.5 mm 이하, 14 mm 이상)과 범위 밖 | GP + MLP 앙상블(교차 확인) | 끝 구간 외삽 오차 GP 15\~20 %, MLP 앙상블 4\~6 % |
| 최종 후보, 두 모델 판정이 다른 경우 | NFX 재해석 | 허용 이하 여부는 해석 값으로 판정 |

랜덤 포레스트, 그래디언트 부스팅, SVR, kNN 은 튜닝 뒤에도 미검출이 2\~6건이고, 단일 MLP 는 시드에 따라 미검출이 0\~1건으로 달라져 쓰지 않는다.

![대리모델 선택 기준](images/fig_model_flow.png)

위에서부터 질문 두 개를 따라가면 쓸 모델이 나온다. 바퀴 하중은 두 구간 선형 회귀, 판 응력은 두께가 학습 범위 안이면 GP, 끝이나 밖이면 GP + MLP 앙상블이다. 각 모델 칸에는 고른 이유와 비교 막대(같은 5-fold 분할의 오차, 미검출 수)를 함께 넣었다. 어느 경우든 허용 이하 여부는 NFX 해석 값으로 판정한다.

<details>
<summary><b>자세히: [9] 모델 비교군 확장(9개 모델, MLP 앙상블 시드 반복, 모델별 선택 근거)</b></summary>

GP 와 MLP 앙상블 선정이 타당한지 확인하기 위해 랜덤 포레스트, 그래디언트 부스팅, SVR, kNN, 단일 MLP 를 비교군에 더했다. 모든 모델은 같은 데이터, 같은 5-fold 분할(시드 0), 같은 전처리(입력 log t, 출력 log y)로 로컬 PC CPU 에서 학습했다. 새 모델의 하이퍼파라미터는 학습 폴드 안의 내부 5-fold 교차검증으로만 정해 평가 데이터가 튜닝에 섞이지 않는다. 그래디언트 부스팅은 xgboost 대신 scikit-learn HistGradientBoostingRegressor 를 썼다. 아래 그림은 노트북을 실제로 실행한 출력 화면이다.

**판 응력 50형상, 9개 모델 비교**

![판 응력 9개 모델 비교 실행 캡처](docs/screenshots/30_capture_model_comparison_table.png)

| 비교 항목 | 결과 |
|---|---|
| 학습 범위 안 정확도 | 5-fold MAPE 는 GP 가 1.95 % 로 가장 낮다 |
| 설계 판정(78 판정) | 학습 모델 중 미검출 0 은 GP 와 MLP 앙상블뿐이다. 트리 계열, SVR, kNN 은 2\~6건이다. 직접 계산(1/t²)도 0건이지만 판정 정확도 61.5 % 다 |
| 단일 MLP | 시드 0 에서 판정 정확도 96.2 % 로 가장 높지만, 시드 0\~4 에서 미검출이 0\~1건으로 달라진다. 그래서 시드 5개 평균인 앙상블로 쓴다 |
| 학습 범위 끝 외삽 | 두께 끝 20 % 를 빼고 학습한 외삽 오차는 GP 15.3 %, 20.1 %, MLP 앙상블 6.4 %, 4.5 % 로 GP 가 약하다 |

78 판정은 학습에 쓰지 않은 NFX 13형상 × 시나리오 6 이고, 미검출(FN)은 허용 초과를 허용 이하로 판정한 경우다.

**MLP 앙상블 시드 반복(10묶음)**

![MLP 앙상블 시드 묶음 10개 실행 캡처](docs/screenshots/31_capture_mlp_ensemble_seed_bundles.png)

- 10묶음 모두 미검출 0 이고, 5-fold MAPE 2.83\~3.07 %, 78 판정 정확도 94.9\~98.7 % 로 시드에 따른 변동이 작다.
- GP 와 앙상블의 평균값이나 큰 값으로 합치면 각 모델을 단독으로 쓸 때보다 오차가 커서 합치지 않는다.

**모델 사용 범위(예측 모델 3종, 최종 판정은 NFX 해석)**

| 적용 대상 | 모델 | 선정 근거 |
|---|---|---|
| 바퀴 하중(옆 가속도, 단차) | 두 구간 선형 회귀(piecewise linear regression) | 바퀴가 뜨기 시작하는 a_y 0.0571 g(정역학으로 정한 경계)에서 데이터를 둘로 나누고 구간마다 선형 회귀를 따로 맞춘 식. 5-fold MAE 0.054 kgf(GP 0.074), 범위 밖 외삽 오차 0.001 kgf 미만(GP 8.5 kgf) |
| 판 응력, 학습 범위 안쪽(t 6.5\~14 mm) | GP | 오차 최소(MAPE 1.95 %), 미검출 0. σ 보정배수가 1.49\~1.59 로 신뢰구간이 맞아 최적화와 공차 해석의 예측 + 2σ 제약에 씀 |
| 판 응력, 범위 끝(t 6.5 mm 이하, 14 mm 이상)과 범위 밖 | GP + MLP 앙상블 평균(교차 확인) | 끝 구간 외삽 오차 GP 15\~20 %, 앙상블 4\~6 %. 앙상블 σ 는 보정배수 4.43\~5.12 로 작게 잡혀 신뢰구간으로 쓰지 않음 |
| 최종 후보, 두 모델 판정이 다른 경우 | NFX 재해석 | 대리모델은 후보 선정에 쓰고, 허용 이하 여부는 해석 값으로 판정 |

**모델별 선택 근거**

- 바퀴 하중은 두 구간 선형 회귀를 쓴다. 학습 범위 안 오차가 더 작고(0.054 대 0.074 kgf), 범위 밖에서도 0.001 kgf 미만으로 GP(8.5 kgf)보다 훨씬 정확하다.
- 판 응력은 학습 범위 안쪽에서 GP를 쓴다. 오차가 가장 작고(MAPE 1.95 %), σ 보정배수가 1.49\~1.59로 1에 가까워 신뢰구간을 믿고 쓸 수 있다.
- 판 응력의 범위 끝과 범위 밖은 GP + MLP 앙상블로 교차 확인한다. GP 오차는 15\~20 %로 커지고 앙상블은 4\~6 %다. 앙상블 σ는 보정배수 4.43\~5.12로 작게 잡혀 신뢰구간으로는 쓰지 않는다.

실행 코드는 [`code/cpu_compare/`](code/cpu_compare/)(`baseline_compare_ml.py`, `mlp_ens_seed_repeat.py`), 결과는 `results/baseline_compare_ml.json`, `results/mlp_ens_seed_repeat.json` 이다. 두 스크립트는 로컬 작업 폴더의 학습 데이터와 해석 모듈을 불러오므로 이 저장소만으로는 다시 실행되지 않는다.

</details>

---

## 3. GPU를 쓴 이유: CPU 대 GPU 시간

| 작업 | CPU 초 | GPU 초 | CPU÷GPU |
|---|---|---|---|
| [1] MLP 5시드 앙상블 학습(80행, 64x3, 6000 epoch) | 36.26 | 77.48 | 0.47 |
| [2] GP 5-fold 1목표(50형상, float64) | 5.77 | 26.2 | 0.22 |
| [4] 일부: 학습 수 30 x 반복 20, 배치 GP 180개 + 배치 MLP 100개 | 21.47 | 11.34 | 1.89 |
| [2] 전체: GP 5-fold 11목표(50형상, float64) | 64.7 | 279.0 | 0.23 |
| [4] 전체: 학습 수 10~50 x 반복 200, 모델 22,414개 | 2,532.9 | 205.6 | **12.32** |

- 작은 행렬(50 x 50, float64)은 GPU 호출과 전송 비용이 계산보다 커서 CPU가 빠르다. 그래서 [2]는 두 장치로 돌려 빠른 쪽(CPU)을 본 결과로 채택했다.
- 같은 모델을 수만 개 한꺼번에 학습하는 배치 계산([4])에서만 GPU 이득이 크다.
- [4]를 CPU로 실행한 결과와 GPU로 실행한 결과의 평균 오차 중앙값 최대 차이는 0.0%p로, 장치에 따라 결과가 달라지지 않았다.

**GPU 활용 이익**은 최종 모델이 아니라 모델 선정과 검증의 반복 실험에 있다. 검증 규모를 키울 수 있고(반복 200회의 통계로 판단), 이후 해석 데이터를 늘릴 때 근거가 되며, 로컬 PC가 아닌 클라우드에서 같은 코드와 시드로 결과가 같은지 확인하는 재현성도 얻는다. 설계 판정에 쓰는 최종 GP는 CPU에서 형상 1개를 0.0044초에 평가하므로 실사용에는 GPU가 필요 없다.

<details>
<summary><b>자세히: 엘리스(A100 MIG) 대 로컬 RTX 3060 비교</b></summary>

| 작업 | 엘리스(A100 MIG) 시간(초) | 로컬(RTX 3060) 시간(초) | 정확도(R², MAE) |
|---|---|---|---|
| [1] 80/20 분할 | 83.1 | 40.1 | 같음 |
| [1] 5-fold | 381.6 | 164.8 | 같음 |
| [1] 검증 8건 | 79.7 | 35.6 | 같음 |
| [2] 50형상 GP 5-fold | 279 | 136 | 같음 |
| [4] 데이터 양 영향 분석(반복 200) | 205.6 | 321.7 | 같음 |

두 장치에서 정확도는 같았다. 작은 작업은 로컬 RTX 3060이 빠르고, 큰 배치 작업([4])만 엘리스가 빨랐다. 비교표에는 코드와 데이터의 SHA-256이 같지 않다고 표시되어 있어, 시간 비교는 참고용이다.

</details>

---

## 4. 단계별 실험 [0]~[8]

| 단계 | 내용 | 스크립트 | 모델과 설정 | 소요(초) |
|---|---|---|---|---|
| [0] | 환경 기록 | `elice_run.py` | 시각, 호스트, OS, CPU, Python, torch, CUDA, GPU, `nvidia-smi`, 묶음 파일 SHA-256 | |
| [1] | 1차 데이터셋 MLP 대 GP | `gpu_train.py` | MLP 64-64-64 SiLU, Adam + 코사인, 6000 epoch, 5시드 평균 / GP: StandardScaler + RBF + White, 80/20 분할(시드 42), 5-fold(시드 0), 학습에 안 쓴 검증 8건 | 544.4 |
| [2] | 판 응력 50형상 GP | `gp_torch.py` | TorchGP: ARD Matern 5/2 + 잡음, Adam 300회, 시작점 3개, float64, 5-fold. GPU와 CPU를 모두 돌려 빠른 쪽을 본 결과로 채택 | 347.5 |
| [3] | 50형상 모델 비교 | `elice_run.py` | MLP 3구조(64x2, 64x3, 128x3) x 시드 5(단일, 앙상블) 대 GP, 5-fold x 분할 3회 | 2,321.7 |
| [4] | 데이터 양 영향 분석 | `precision_gpu.py` | 학습 형상 수 10~50, n마다 200회 반복. 배치 GP(반복 x 9목표 x 시작점 3을 한 번에), 배치 MLP(64x3, SiLU, AdamW, 코사인 3000 epoch, 반복 x 시드 5를 한 번에) | 205.6 |
| [5] | 재학습과 모델 버전 기록 | `extra_v2.py` | 50형상 전체로 GP 9개 재학습, `model_version.json`에 코드 해시와 검증 점수 기록 | 47.3 |
| [6] | 불확실성 보정 | `extra_v2.py` | GP 예측 표준편차 σ 대 MLP deep ensemble(시드 5, 20), 홀드아웃 117값과 5-fold 450값 | 618.2 |
| [7] | CPU 대 GPU 시간 | `timing.py` | 같은 작업을 장치만 바꿔 측정(대표 부분 3종) | 190.4 |
| [8] | [4] 전체를 CPU로 재실행 | `precision_gpu.py` | 같은 코드와 시드, 장치만 CPU. 결과는 `cpu4/` | 2,536.6 |

<details>
<summary><b>자세히: 핵심 코드(발췌)와 모델링 내부 흐름(Mermaid)</b></summary>

핵심 코드(발췌):

```python
# gp_torch.py : GPU 가우스 과정의 커널 (ARD Matern 5/2)
def _k(A, B, ls, sf):
    d = torch.cdist(A / ls, B / ls)
    s5 = 5 ** 0.5 * d
    return sf * (1 + s5 + 5.0 / 3.0 * d ** 2) * torch.exp(-s5)
```

```python
# gpu_train.py : MLP 5시드 앙상블의 한 멤버
net = torch.nn.Sequential(
    torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, Y.shape[1])).to(DEV)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
```

#### 모델링 한 건의 내부 흐름(GP, MLP)

```mermaid
flowchart LR
    X["입력 x1..x3<br/>(가명화, 정규화)"] --> P["표준화<br/>입력과 출력"]
    P --> G["TorchGP<br/>ARD Matern 5/2 + 잡음<br/>로그 주변 우도를 Adam 으로 최대화<br/>시작점 3개 중 최선"]
    P --> M["MLP 64x3 SiLU<br/>Adam 또는 AdamW + 코사인 스케줄<br/>시드 5개 앙상블"]
    G --> V["교차검증<br/>R², MAE, 판정 정확도, 미검출"]
    M --> V
    G --> U["예측 표준편차 σ"]
    M --> E2["앙상블 편차"]
    U --> C["불확실성 보정배수<br/>z 표준편차 비교"]
    E2 --> C
```

</details>

<details>
<summary><b>자세히: 실행 로그 캡처 [0]~[8] (묶음별)</b></summary>

실행기의 로그 창을 단계 묶음별로 나누어 캡처했다. 접속 주소가 보이는 줄은 검은 박스로 가렸다.

**접속 시험, 실행 시작, [0] 환경 기록.**

![로그 접속 시험과 실행 시작](images/log_0_check.png)

접속 시험이 통과했고(10:07:58), 10:13:10에 실행을 시작했다. `lpm_kit_v2.enc`(35 KB, 암호화)와 `run_secure.py`를 올려 SHA-256 일치를 확인했고, 원격 실행이 PID 381로 시작되어 묶음이 복호화되었다. [0]에는 A100 80GB MIG 2g.20gb, torch 2.14.1+cu130, CUDA 13.0, Python 3.10.13, Xeon Gold 6338 4코어, GPU 메모리 19.5 GiB, 묶음 v2(가명화와 정규화), 코드와 데이터 파일의 SHA-256 앞 16자리가 기록된다.

**[1] 1차 데이터셋 MLP 5시드 앙상블 대 GP** (80/20 분할 83초, 5-fold 382초, 검증 8건 80초)

![로그 [1]](images/log_1_mlp_vs_gp.webp)

| 평가 | 모델 | y1 | y2 | y3 | y4 | y5 |
|---|---|---|---|---|---|---|
| 80/20 분할 R² | MLP | 1.0000 | 1.0000 | 1.0000 | 0.9998 | 1.0000 |
| 80/20 분할 R² | GP | 1.0000 | 0.9998 | 0.9999 | 0.9999 | 0.9999 |
| 5-fold R² | MLP | 0.9998 | 0.9995 | 0.9998 | 0.9997 | 0.9998 |
| 5-fold R² | GP | 0.9999 | 0.9995 | 0.9997 | 0.9992 | 0.9997 |
| 검증 8건 R² | MLP | 0.9999 | 0.9996 | 0.9998 | 0.9994 | 1.0000 |
| 검증 8건 R² | GP | 0.9998 | 0.9947 | 0.9996 | 0.9999 | 0.9999 |

**[2] 판 응력 50형상 GP, GPU 대 CPU** (GPU 279.0초, CPU 64.7초, 본 결과 장치 cpu)

![로그 [2]](images/log_2_gp50_gpu_vs_cpu.webp)

목표 11개의 정규화 공간 5-fold R²는 0.9525(y10)\~1.0000이며 GPU와 CPU에서 같다. 목표 1개당 GPU 약 24\~27초, CPU 약 5.6\~7.2초가 걸렸다.

**[3] 50형상 모델 비교** (합계 2,322초)

![로그 [3]](images/log_3_model_comparison.webp)

| 분할 | GP | MLP 64x2 | MLP 64x3 | MLP 128x3 |
|---|---|---|---|---|
| 0 | 279초 | 124초 | 179초 | 187초 |
| 1 | 281초 | 128초 | 184초 | 183초 |
| 2 | 281초 | 125초 | 182초 | 189초 |

**[4] 데이터 양 결정 실험** (합계 205.6초, 모델 22,414개)

![로그 [4]](images/log_4_data_amount.webp)

| n | GP RMSE(정규화, 중앙값) | MLP RMSE(정규화, 중앙값) | GP 초 | MLP 초 |
|---|---|---|---|---|
| 10 | 0.2232 | 0.2499 | 6.2 | 11.0 |
| 15 | 0.1415 | 0.1817 | 6.1 | 11.9 |
| 20 | 0.1043 | 0.1501 | 10.8 | 14.6 |
| 25 | 0.0914 | 0.1242 | 16.2 | 15.5 |
| 30 | 0.0806 | 0.1090 | 5.0 | 15.9 |
| 35 | 0.0743 | 0.0926 | 7.4 | 17.0 |
| 40 | 0.0738 | 0.0851 | 8.6 | 17.4 |
| 45 | 0.0697 | 0.0759 | 10.6 | 18.3 |
| 50 | 0.0681 | 0.0750 | 2.3 | 9.9 |

**[5] 재학습과 [6] 불확실성 보정, [7] CPU 대 GPU 시간**

![로그 [5]~[7]](images/log_5_6_7_version_calib_timing.webp)

[5]는 모델 버전 `20261221_0211-50c265c4`를 기록했고(47.3초), [6]은 618.2초가 걸렸다. [7]의 CPU 초 대 GPU 초는 T1 36.3 대 77.5(0.47), T2 5.8 대 26.2(0.22), T3 21.5 대 11.3(1.89)이다.

**[8] [4] 전체 CPU 재실행과 완료**

![로그 [8]과 완료](images/log_8_cpu_rerun_and_finish.webp)

CPU 재실행은 2,532.9초가 걸렸고 RMSE 중앙값과 모델 수는 GPU 결과와 같다. 단계별 초는 {1: 544.4, 2: 347.5, 3: 2,321.7, 4: 205.6, 5: 47.3, 6: 618.2, 7: 190.4, 8: 2,536.6}, 전체 6,812초다. 암호화 결과(16,976 KB)의 SHA-256 일치를 확인했고, 원격 평문 작업 폴더가 삭제된 것을 확인했다. 113.7분 감시 후 25개 파일을 받아 복호화했으며, 원격 폴더를 삭제하고 원래 단위 복원, 채점, 비교표, 그림 생성까지 완료했다.

</details>

---

## 5. 결과

응력 값은 같은 해석 모델끼리 비교하는 **상대 지표**이며 절대 안전율이 아니다(9절 참고). 5-1절(1차 데이터셋)은 메시 h 5 mm 요소 중심 응력, 5-2절부터의 50형상 결과는 메시 h 2.5 mm, 1t 평가응력 기준이다.

데이터 양 영향 분석([4])의 결론: 학습 형상 40개부터 오차 감소가 둔해지고, 50형상에서 미검출이 0건이 된다.

![데이터 양 영향 분석](images/fig_learning_curve_holdout.png)

*왼쪽: 학습 형상 수별 검증 오차(GP는 200회 중 10~90% 범위 표시). 오른쪽: 판정 정확도와 미검출(FN). 원본 실행 그림은 `images/fig_data_amount.png`, `results/fig_data_amount_elice.png` 에 그대로 두었다. 응력은 같은 모델(h 2.5, 1t 평가응력) 기준 지표이며 절대 안전율이 아니다. 허용 122.5 MPa(245 ÷ 2)는 가정이다.*

<details>
<summary><b>자세히: [1] 1차 데이터셋 MLP 5-fold(원래 단위)</b></summary>

| 목표 | R² | MAE |
|---|---|---|
| 바퀴 최대하중(kgf) | 0.9998 | 0.113 |
| 최대 변위(mm) | 0.9995 | 0.046 |
| 옆 보 응력(MPa) | 0.9998 | 0.033 |
| 앞 받침 응력(MPa) | 0.9997 | 0.374 |
| 뒤 발판 응력(MPa) | 0.9998 | 0.150 |

</details>

<details>
<summary><b>자세히: [2] 50형상 GP 5-fold 교차검증</b></summary>

| 목표 | R² | MAE | log y 정규화 R² |
|---|---|---|---|
| A 앞받침 응력(1t, MPa) | 0.9869 | 0.401 | 0.9943 |
| A 뒤받침 응력(1t, MPa) | 1.0000 | 0.002 | 1.0000 |
| A 뒤발판 응력(1t, MPa) | 0.9986 | 0.079 | 0.9989 |
| C 앞받침 응력(1t, MPa) | 0.9814 | 3.532 | 0.9873 |
| C 뒤받침 응력(1t, MPa) | 1.0000 | 0.006 | 1.0000 |
| C 뒤발판 응력(1t, MPa) | 0.9984 | 0.298 | 0.9990 |
| E 앞받침 응력(1t, MPa) | 0.9827 | 2.783 | 0.9853 |
| E 뒤받침 응력(1t, MPa) | 0.9998 | 0.004 | 0.9998 |
| E 뒤발판 응력(1t, MPa) | 0.9991 | 0.084 | 0.9996 |
| C 변위(mm) | 0.9406 | 0.073 | 0.9525 |
| E 변위(mm) | 0.9539 | 0.181 | 0.9655 |

[3] 50형상 모델 비교(MLP 3구조 x 5시드 대 GP)에서는 뒤받침과 뒤발판 응력은 GP의 R²가 MLP보다 높고, 앞받침 응력과 변위는 MLP 앙상블이 약간 높았다.

</details>

<details>
<summary><b>자세히: [4] 데이터 양 영향 분석 표와 노트북</b></summary>

| n | GP 오차(%) | MLP 앙상블 오차(%) | GP 판정 정확도(%) | MLP 판정 정확도(%) | GP 미검출(건) | MLP 미검출(건) |
|---|---|---|---|---|---|---|
| 10 | 7.25 | 8.49 | 84.2 | 83.4 | 6.07 | 4.48 |
| 15 | 4.64 | 6.38 | 86.9 | 85.4 | 3.70 | 3.11 |
| 20 | 3.49 | 5.21 | 88.1 | 87.0 | 2.76 | 2.54 |
| 25 | 3.07 | 4.36 | 89.1 | 88.3 | 2.12 | 1.96 |
| 30 | 2.59 | 3.74 | 91.0 | 90.5 | 1.65 | 1.61 |
| 35 | 2.37 | 3.09 | 91.7 | 91.9 | 0.85 | 0.94 |
| 40 | 2.26 | 2.81 | 92.5 | 92.6 | 0.73 | 0.92 |
| 45 | 2.06 | 2.38 | 93.5 | 94.2 | 0.33 | 0.51 |
| 50 | 2.02 | 2.36 | 94.9 | 94.9 | 0.00 | 0.00 |

오차는 학습에 쓰지 않은 NFX 13형상의 평균 오차 중앙값이다. 판정 정확도는 78개 판정(13형상 x 시나리오 6개) 기준이고, 미검출(FN)은 허용 초과를 허용 이하로 잘못 판정한 건수다.

이 표를 만든 실행 코드와 결과를 한 화면에 모은 노트북: [`notebooks/04_data_amount_analysis.ipynb`](notebooks/04_data_amount_analysis.ipynb) (① 실험 실행 코드와 실제 로그, ② 채점 코드, ③ 요약 표와 그래프). ①은 GPU와 학습 데이터가 필요해 다시 실행하지 않고 실제 실행 로그를 출력으로 붙였다. ②와 ③은 이 저장소의 `results/precision_gpu_summary.csv`로 실제 실행한 결과다.

![노트북: 코드와 결과 표](docs/screenshots/23_notebook_data_amount_code_and_table.png)

</details>

<details>
<summary><b>자세히: [6] 불확실성 보정, [5] 모델 버전 기록</b></summary>

| 기준 | 모델 | 절대 z 1 이하 비율 | 절대 z 2 이하 비율 | z 표준편차 | 보정배수 |
|---|---|---|---|---|---|
| 홀드아웃 117값 | GP σ | 76.9% | 88.9% | 1.441 | 1.488 |
| 홀드아웃 117값 | MLP 앙상블 5 | 30.8% | 59.0% | 4.229 | 5.118 |
| 홀드아웃 117값 | MLP 앙상블 20 | 29.1% | 64.1% | 4.018 | 4.791 |
| 5-fold 450값 | GP σ | 65.6% | 87.8% | 1.378 | 1.591 |
| 5-fold 450값 | MLP 앙상블 5 | 33.6% | 57.6% | 4.351 | 4.427 |

지배 응력의 +2σ 경계 적중률은 GP σ 100.0%, MLP 앙상블 5와 20 모두 84.6%다. GP σ는 보정배수가 1.5 안팎이라 불확실성이 비교적 잘 맞고, MLP 앙상블은 4~5배로 불확실성을 작게 추정한다.

재학습한 GP 9개는 모델 버전 `20261221_0211-50c265c4`로 기록했고, 반출본 해시 일치를 확인했다(status verified).

</details>

<details>
<summary><b>자세히: 실험별 실행 코드와 결과 노트북 7개</b></summary>

각 실험을 만든 실행 코드, 채점 코드, 결과 표를 한 노트북에 모았다. 코드 셀의 출력은 실제 실행 로그이거나 이 저장소의 결과 파일로 실제 실행한 값이다. 실험 실행 셀은 GPU와 학습 데이터가 필요해서 다시 실행하지 않고 실제 로그를 붙였다.

| 실험 | 노트북 | 캡처 |
|---|---|---|
| [1] MLP 5시드 앙상블 대 GP | [`01_mlp_vs_gp.ipynb`](notebooks/01_mlp_vs_gp.ipynb) | [보기](docs/screenshots/24_notebook_1_mlp_vs_gp.png) |
| [2] 50형상 GP, GPU 대 CPU | [`02_gp50_gpu_vs_cpu.ipynb`](notebooks/02_gp50_gpu_vs_cpu.ipynb) | [보기](docs/screenshots/25_notebook_2_gp50_gpu_vs_cpu.png) |
| [3] 50형상 모델 비교 | [`03_model_comparison.ipynb`](notebooks/03_model_comparison.ipynb) | [보기](docs/screenshots/26_notebook_3_model_comparison.png) |
| [4] 데이터 양 영향 분석 | [`04_data_amount_analysis.ipynb`](notebooks/04_data_amount_analysis.ipynb) | [보기](docs/screenshots/23_notebook_data_amount_code_and_table.png) |
| [5] 재학습, [6] 불확실성 보정 | [`05_retrain_and_calibration.ipynb`](notebooks/05_retrain_and_calibration.ipynb) | [보기](docs/screenshots/27_notebook_5_6_retrain_calibration.png) |
| [7] CPU 대 GPU, [8] [4] CPU 재실행 | [`06_cpu_vs_gpu_timing.ipynb`](notebooks/06_cpu_vs_gpu_timing.ipynb) | [보기](docs/screenshots/28_notebook_7_8_cpu_vs_gpu_timing.png) |
| [9] 모델 비교군 확장(CPU, 로컬) | [`07_model_comparison_cpu.ipynb`](notebooks/07_model_comparison_cpu.ipynb) | [보기](docs/screenshots/29_notebook_9_model_comparison_cpu.png) |

</details>

---

## 6. 보안: 암호문만 클라우드로

사내 데이터를 외부 GPU에서 돌릴 때의 절차를 그대로 따라 했다.

- 원본, 키, 복원 대응표는 **로컬에만** 저장한다. 학습 열만 가명으로 바꿔(x1..x3, y1..yN) 올린다.
- 업로드 파일은 `run_secure.py`와 암호화 묶음 `lpm_kit_v2.enc` 두 개뿐이다. 암호는 AES-256-GCM, 키 유도는 scrypt(n=2^15, r=8, p=1, 솔트 16바이트)이고, 키(암호문구)는 어떤 파일에도 없고 **실행할 때 표준입력으로만** 넘긴다.
- 원격 실행 순서: 복호화, 작업 폴더에 풀기, `elice_run.py` 실행, 결과 압축, 결과 암호화, **작업 폴더 삭제(성공과 실패 모두)**.
- 결과는 암호문으로 회수하고 SHA-256으로 무결성을 확인한 뒤 로컬에서 복호화한다. 원격의 `~/lpm_elice`도 삭제한다.
- 이 저장소에는 키, PEM 파일, 접속 주소, 복원 대응표를 올리지 않는다.

---

## 7. 실행 과정: 실행기 7단계

실행기가 아래 7단계를 자동으로 진행했다(맨 위 구성도 참고). 단계 이름은 실행기 화면과 같다.

| 순서 | 단계 | 내용 |
|---|---|---|
| 1 | 접속 확인 | 엘리스 인스턴스 확인, SSH 접속 정보 확인, 비밀키(PEM) 재발급과 내려받기, 파일 권한을 본인 읽기 전용으로 제한 |
| 2 | 패키지 확인 | 접속 시험: GPU(A100 MIG 2g.20gb), Python 3.10.13, torch 2.14.1+cu130 CUDA True 확인, 필요 패키지 안내(pandas, scikit-learn, torch, cryptography) |
| 3 | 묶음 올리기 | `lpm_kit_v2.enc`(35 KB, 암호화)와 `run_secure.py`를 올리고 SHA-256 일치 확인 |
| 4 | 실행 시작 | `elice_run.py` [0]~[8]을 백그라운드로 실행(접속이 끊겨도 원격 작업은 계속됨) |
| 5 | 진행 감시 | 실행기 로그와 nvidia-smi를 나란히 놓고 진행 감시(113.7분) |
| 6 | 결과 받기 | 암호화된 결과(16,976 KB)를 받아 해시 일치 확인 후 복호화, 원격 폴더 삭제 |
| 7 | 비교, 그림 | 원래 단위로 복원해 점수 계산, 로컬 RTX 3060 결과와 대조, 비교표와 그림 생성 |

**실행기 사용 설명서**: [docs/manual/runner_manual_ko.pdf](docs/manual/runner_manual_ko.pdf)(7쪽). 처음 쓰는 사람이 이 순서대로 따라 할 수 있게 정리했다.

- 빠른 순서 6줄과 걸리는 시간: 12/21 실측 약 1시간 54분, [8]을 끄면 약 1시간 11분
- 실행기 화면에서 누를 곳 1~10번(아래 그림), 접속 정보 넣기부터 결과 확인까지
- 끊겼을 때 [이어 받기], 빨간 오류 문구 11개와 각각 할 일, 데이터 보호 방식

![실행기 화면과 누를 곳](images/fig_runner_guide.png)

<details>
<summary><b>자세히: GPU 사용 확인(nvidia-smi)과 인스턴스 사용량</b></summary>

별도 터미널에서 ssh로 접속해 `watch -n 2 nvidia-smi`를 띄우고 GPU 사용을 지켜봤다(nvidia-smi 시각은 UTC로 한국 시각보다 9시간 이르다).

| 시점 | nvidia-smi 관찰 |
|---|---|
| 실행 전 | MIG 메모리 59MiB, `No running processes found` |
| 실행 직후(10:13) | python3 프로세스가 GPU 메모리 188MiB 사용 |
| [1]\~[3] 진행 중 | python3 188\~212MiB, [4] 시작 시점 440MiB |
| [6]\~[8] 진행 중 | python3 3,054MiB, [7] 이후 두 번째 python3 프로세스(126\~188MiB)가 함께 보임 |
| 완료 후 | `No running processes found`, 진행 단계 7개 모두 완료 |

엘리스 대시보드의 인스턴스 사용량에서는 프로세서 사용률이 실행 중 약 30~55%로 올라갔다가 실행이 끝난 12:07 경 거의 0%로 떨어졌다. **대시보드의 GPU 사용률 그래프는 실행 내내 0%로 표시**되어, GPU 사용 여부는 대시보드가 아니라 nvidia-smi의 프로세스와 MIG 메모리 사용량으로 확인했다.

</details>

<details>
<summary><b>자세히: 화면 캡처(시간순, 22장)</b></summary>

엘리스 콘솔, SSH 연결 가이드, 실행기, nvidia-smi를 시간순으로 모았다. 접속 주소, 포트, 계정, PEM 파일 경로, 크레딧 금액은 검은 박스로 가렸다. nvidia-smi 시각은 UTC라서 한국 시각보다 9시간 이르다(01:13 UTC는 10:13 KST).

**준비: 인스턴스와 접속 정보**

| | |
|---|---|
| ![인스턴스 목록](docs/screenshots/01_instance_list.png) | ![SSH 비밀키 발급](docs/screenshots/02_ssh_key_issued.png) |
| 1. 인스턴스 목록: 1팀 인스턴스, A100 MIG 2g.20gb, 4 vCPU, 48 GiB RAM, 실행 중 | 2. 비밀키(PEM) 재발급과 내려받기 |
| ![연결 메뉴](docs/screenshots/03_instance_connect_menu.png) | ![SSH 연결 가이드](docs/screenshots/04_ssh_connection_guide.png) |
| 3. 연결 메뉴에서 "다른 SSH 클라이언트 사용" 선택 | 4. SSH 연결 가이드(접속 명령과 정보는 가림) |

**실행기 접속 시험과 GPU 확인**

| | |
|---|---|
| ![실행기 접속 시험](docs/screenshots/05_runner_connection_test.png) | ![실행 전 nvidia-smi](docs/screenshots/06_nvidia_smi_before_run.png) |
| 5. 실행기에 접속 정보를 입력하고 접속 시험 통과(GPU, Python, torch, CUDA True) | 6. 실행 전 nvidia-smi: MIG 메모리 59MiB, 실행 중인 프로세스 없음 |

![인스턴스 상세와 사용량(시작 시점)](docs/screenshots/07_instance_detail_usage_start.png)

7. 인스턴스 상세와 사용량(실행 시작 직후). 프로세서 사용률이 오르기 시작한다.

**실행 중 감시: nvidia-smi(왼쪽)와 실행기 로그(오른쪽)**

각 캡처의 시각은 왼쪽 nvidia-smi 첫 줄(UTC)이다. 실행기 로그 창은 위아래로 스크롤해 둔 위치가 캡처마다 달라서 로그에 보이는 구간이 진행 단계와 일치하지 않는다. 단계는 원격 시작 시각 01:13:20 UTC에 단계별 소요 시간([1] 544초, [2] 348초, [3] 2,322초, [4] 206초, [5] 47초, [6] 618초, [7] 190초, [8] 2,537초)을 누적해 환산했다.

| 캡처 | 시각(UTC) | 환산 단계 | nvidia-smi의 python3 프로세스 GPU 메모리 |
|---|---|---|---|
| [08](docs/screenshots/08_run_start_0113utc.png) | 01:13:52 | [1] | 188MiB |
| [09](docs/screenshots/09_run_0119utc_env_record.png) | 01:19:06 | [1] | 188MiB |
| [10](docs/screenshots/10_run_0124utc.png) | 01:24:49 | [2] | 212MiB |
| [11](docs/screenshots/11_run_0128utc.png) | 01:28:42 | [3] 시작 | 212MiB |
| [12](docs/screenshots/12_run_0148utc_step1_2.png) | 01:48:27 | [3] | 212MiB |
| [13](docs/screenshots/13_run_0207utc_step3.png) | 02:07:14 | [4] 시작 | 440MiB |
| [14](docs/screenshots/14_run_0211utc_step3.png) | 02:11:21 | [6] 시작 | 3,054MiB |
| [15](docs/screenshots/15_run_0215utc_step4.png) | 02:15:02 | [6] | 3,054MiB |
| [16](docs/screenshots/16_run_0222utc_step4.png) | 02:22:45 | [7] | 3,054MiB와 188MiB(두 번째 python3 프로세스) |
| [17](docs/screenshots/17_run_0228utc_step5_6.png) | 02:28:28 | [8] | 3,054MiB와 126MiB(두 번째 프로세스) |
| [18](docs/screenshots/18_run_0231utc_step7_8.png) | 02:31:32 | [8] | 3,054MiB와 126MiB(두 번째 프로세스) |
| [19](docs/screenshots/19_run_0311utc_done.png) | 03:11:05 | 완료 | `No running processes found` |

**완료와 사용량**

![실행기 완료](docs/screenshots/20_runner_finished.png)

20. 실행기 완료 창: "엘리스 실행 결과를 받았습니다", 결과 폴더 안내.

| | |
|---|---|
| ![인스턴스 상세(11:31)](docs/screenshots/21_instance_detail_after.png) | ![인스턴스 사용량(12:22)](docs/screenshots/22_instance_usage_after_run.png) |
| 21. 실행 중(11:31 KST): 프로세서 사용률 약 50% | 22. 실행 종료 후(12:22 KST): 프로세서 사용률이 12:07 경 0%로 떨어졌고, GPU 사용률 그래프는 실행 내내 0%로 표시됨 |

</details>

---

## 8. 코드 구조 그림

<details>
<summary><b>파일별 클래스, 함수 호출 플로우(코드 파일 28개)</b></summary>

NFX 해석 데이터셋부터 대리모델 비교, 묶음 업로드와 원격 실행, 엘리스 GPU [0]~[8], 복원과 보고서 갱신까지 코드 파일 28개를 파일 1개당 카드 1개로 그렸다. 카드마다 함수, 인자, 반환값과 호출 화살표가 있고, 실제로 이어서 실행되는 경로는 초록 테두리로 표시했다. 글자가 작으므로 SVG 를 열어 확대해서 본다. 접속 정보와 키 값은 그림에 없다(창에서 입력, 실행할 때 표준 입력).

[![클래스, 함수 호출 플로우 미리보기](docs/classflow/lpm_classflow_preview.png)](https://www.figma.com/design/lOfPHD5jObyztbP33wCFfA/LPM-AI-%EB%8C%80%EB%A6%AC%EB%AA%A8%EB%8D%B8-%ED%81%B4%EB%9E%98%EC%8A%A4-%ED%94%8C%EB%A1%9C%EC%9A%B0?node-id=1-2)

- **[피그마에서 확대해서 보기](https://www.figma.com/design/lOfPHD5jObyztbP33wCFfA/LPM-AI-%EB%8C%80%EB%A6%AC%EB%AA%A8%EB%8D%B8-%ED%81%B4%EB%9E%98%EC%8A%A4-%ED%94%8C%EB%A1%9C%EC%9A%B0?node-id=1-2)** (다운로드 없이 열림, 보기 전용)
- 원본 SVG: [`docs/classflow/lpm_classflow.svg`](docs/classflow/lpm_classflow.svg)

</details>

<details>
<summary><b>장비연동 앱 클래스 상속 구조</b></summary>

같은 프로젝트에서 대리모델을 장비 쪽에 붙이는 앱(DB, SECS/GEM 가상 장비와 호스트)의 구조다. 장비는 `EquipmentAdapter(ABC)` 를 상속한 어댑터의 `predict()` 하나만 부르고, 새 장비는 같은 부모를 상속해 `ADAPTERS` 의 자리를 바꿔 붙인다. 빈 삼각형은 상속, 실선은 import 후 호출, 점선은 주입 객체로 호출이다. 실제 소스를 ast 로 읽어 자동으로 그렸다. 주소, 포트, 키 값은 환경 변수와 설정 파일에만 있고 그림에는 없다.

[![장비연동 클래스 상속 미리보기](docs/classflow/lpm_equipment_inheritance_preview.png)](https://www.figma.com/design/lOfPHD5jObyztbP33wCFfA/LPM-AI-%EB%8C%80%EB%A6%AC%EB%AA%A8%EB%8D%B8-%ED%81%B4%EB%9E%98%EC%8A%A4-%ED%94%8C%EB%A1%9C%EC%9A%B0?node-id=1-3842)

- **[피그마에서 확대해서 보기](https://www.figma.com/design/lOfPHD5jObyztbP33wCFfA/LPM-AI-%EB%8C%80%EB%A6%AC%EB%AA%A8%EB%8D%B8-%ED%81%B4%EB%9E%98%EC%8A%A4-%ED%94%8C%EB%A1%9C%EC%9A%B0?node-id=1-3842)** (다운로드 없이 열림, 보기 전용)
- 원본 SVG: [`docs/classflow/lpm_equipment_inheritance.svg`](docs/classflow/lpm_equipment_inheritance.svg)

</details>

---

## 9. 한계와 해석 시 주의

- **응력 값은 상대 지표다.** 판 최대 응력이 볼트 자리 강체 링 가장자리(특이점)에서 나와 요소 크기에 따라 계속 바뀐다. 같은 메시끼리의 비교에만 쓰고(1차 데이터셋 h 5 mm, 50형상 h 2.5 mm 1t 평가응력), 안전율 같은 절대값 결론에는 쓰지 않는다. 그림의 허용 122.5 MPa(245 ÷ 2)도 가정이다.
- **변위는 비틀림 상수 J(추정값 1.0x10^4) 가정 하의 상대값이다.**
- **GPU가 항상 빠른 것은 아니다.** 작은 계산은 CPU가 빨랐다([2], [7] T1과 T2).
- **대시보드의 GPU 사용률은 0%로 표시**되었고, GPU 사용은 nvidia-smi로 확인했다.
- **로컬 비교의 시간은 참고용이다.** 코드와 데이터 해시가 같지 않다고 표시되어 있고, 두 환경의 torch와 CUDA 버전도 다르다(엘리스 torch 2.14.1+cu130, 로컬 torch 2.6.0+cu124).
- 학습 형상은 50개의 부분집합이며, 새 해석 없이 기존 결과만 사용했다.

---

## 10. 재현 방법과 파일 구성

엘리스 인스턴스에서(키는 실행할 때 입력):

```bash
python3 run_secure.py start            # 본 실행, 백그라운드
python3 run_secure.py start --quick    # 환경 점검용(작게)
python run_secure.py decrypt <결과.enc> <풀 폴더>   # 내 PC에서 결과 풀기
```

로컬 PC에서는 `LPM_Alice_GPU_Runner.exe`(소스 `alice_launcher.py`)가 위 과정을 ssh와 scp로 자동 진행한다. 화면 사용법은 [실행기 사용 설명서](docs/manual/runner_manual_ko.pdf)에 있다.

<details>
<summary><b>자세히: 파일 구성</b></summary>

| 파일 | 역할 |
|---|---|
| `code/make_kit_v2.py` | 코드와 가명화 데이터를 묶어 암호화(`lpm_kit_v2.enc`) |
| `code/run_secure.py` | 원격에서 복호화, 실행, 결과 암호화, 작업 폴더 삭제 |
| `code/kit_v2/elice_run.py` | 학습 실험 [0]~[8]을 차례로 실행 |
| `code/kit_v2/gpu_train.py` | [1] MLP 5시드 앙상블 대 GP |
| `code/kit_v2/gp_torch.py` | GPU 가우스 과정(TorchGP) |
| `code/kit_v2/precision_gpu.py` | [4] 데이터 양 영향 분석(배치 GP, 배치 MLP) |
| `code/kit_v2/extra_v2.py` | [5] 모델 버전 기록, [6] 불확실성 보정 |
| `code/kit_v2/timing.py` | [7] CPU 대 GPU 시간 측정 |
| `code/compare_elice.py` | 엘리스 결과와 로컬 RTX 3060 결과 비교 |
| `code/alice_launcher.py` | 실행기(GUI와 명령줄) 소스 |
| `code/cpu_compare/` | [9] 모델 비교군 확장(로컬 CPU): 9개 모델 비교, MLP 앙상블 시드 묶음 반복 |
| `results/` | 실행 결과 요약: 복원 요약, 로컬 비교표, 그림, 단계별 시간, 환경, nvidia-smi, 모델 버전 기록, 실행 로그 |
| `notebooks/` | 실험별 실행 코드와 결과 표를 함께 보여 주는 노트북 7개(01~07). 5절 참고 |
| `docs/screenshots/` | 실행 과정 캡처(민감 정보 가림) |
| `docs/manual/runner_manual_ko.pdf` | 실행기 사용 설명서(7쪽, 누를 곳 그림, 오류 표) |

이 저장소에 없는 것: 학습 데이터(가명화된 표), 암호화 묶음, 실행 파일(exe), 키와 접속 설정, 원래 단위 복원 대응표와 복원 스크립트. 따라서 코드는 구조와 흐름을 보여 주기 위한 것이고, 데이터 없이는 그대로 재실행되지 않는다.

</details>

---

## ⚙️ 기술 스택

### AI 모델링, 데이터 처리, 분석

<img src="https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="PYTHON"> <img src="https://img.shields.io/badge/PYTORCH-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PYTORCH"> <img src="https://img.shields.io/badge/SCIKIT--LEARN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="SCIKIT-LEARN"> <img src="https://img.shields.io/badge/NUMPY-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NUMPY"> <img src="https://img.shields.io/badge/PANDAS-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="PANDAS"> <img src="https://img.shields.io/badge/MATPLOTLIB-11557C?style=for-the-badge" alt="MATPLOTLIB"> <img src="https://img.shields.io/badge/JUPYTER-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="JUPYTER">

### GPU 학습 환경, 원격 실행, 보안

<img src="https://img.shields.io/badge/ELICE%20CLOUD-5C2D91?style=for-the-badge" alt="ELICE CLOUD"> <img src="https://img.shields.io/badge/NVIDIA%20A100%20MIG-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA A100 MIG"> <img src="https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA"> <img src="https://img.shields.io/badge/OPENSSH-000000?style=for-the-badge&logo=openssh&logoColor=white" alt="OPENSSH"> <img src="https://img.shields.io/badge/AES--256--GCM-0A66C2?style=for-the-badge" alt="AES-256-GCM"> <img src="https://img.shields.io/badge/SHA--256-334155?style=for-the-badge" alt="SHA-256"> <img src="https://img.shields.io/badge/TKINTER-3776AB?style=for-the-badge" alt="TKINTER">

### 구조해석, 설계 (데이터 생성 쪽)

<img src="https://img.shields.io/badge/MIDAS%20NFX-1E40AF?style=for-the-badge" alt="MIDAS NFX"> <img src="https://img.shields.io/badge/CATIA%20V5-005386?style=for-the-badge" alt="CATIA V5">

### Common

| 역할 | 종류 |
|---|---|
| 아이디어, 실행 기록 | <img src="https://img.shields.io/badge/NOTION-000000?style=for-the-badge&logo=notion&logoColor=white" alt="NOTION"> |
| 흐름도, 구조도 | <img src="https://img.shields.io/badge/MERMAID-FF3670?style=for-the-badge&logo=mermaid&logoColor=white" alt="MERMAID"> <img src="https://img.shields.io/badge/SVG-FFB13B?style=for-the-badge&logo=svg&logoColor=white" alt="SVG"> |
| 버전 관리 | <img src="https://img.shields.io/badge/GIT-F05032?style=for-the-badge&logo=git&logoColor=white" alt="GIT"> <img src="https://img.shields.io/badge/GITHUB-181717?style=for-the-badge&logo=github&logoColor=white" alt="GITHUB"> |
