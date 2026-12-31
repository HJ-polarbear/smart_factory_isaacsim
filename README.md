# Smart Factory Kitting Cell (Isaac Sim + TensorFlow)

> [GitHub 저장소 이동](https://github.com/HJ-polarbear/smart_factory_isaacsim)

Isaac Sim 합성 데이터로 TensorFlow 형상 분류기를 학습하고, <br />
분류 결과에 따라 Franka 매니퓰레이터가 물체를 놓는 위치를 바꾸는 <br />
소형 키팅 셀 시뮬레이션이다.

`Isaac Sim 5.1.0` `Isaac Lab v2.3.2` `TensorFlow` `Python` <br />
최종 갱신일: 2026.12.31

> [Day 1 픽앤플레이스 시연 영상](docs/day1_demo.webm)

---

## 목차
1. [프로젝트 소개](#1-프로젝트-소개)
2. [주요 기능](#2-주요-기능)
3. [실행 방법](#3-실행-방법)
4. [실행 인자](#4-실행-인자)
5. [개발 환경](#5-개발-환경)
6. [프로젝트 구조](#6-프로젝트-구조)
7. [설계](#7-설계)
8. [진행 현황](#8-진행-현황)
9. [평가 결과](#9-평가-결과)
10. [기술적 도전과제와 해결](#10-기술적-도전과제와-해결)
11. [알려진 이슈와 향후 계획](#11-알려진-이슈와-향후-계획)
12. [문서](#12-문서)
13. [출처](#13-출처)

---

## 1. 프로젝트 소개

### 1-1. 배경과 목적
공장의 키팅 작업(부품을 종류별로 나누어 담는 작업)을 시뮬레이션으로 축소해, 합성 데이터 생성부터 분류기 학습, 로봇 동작 연결까지의 흐름을 직접 구성해 보는 프로젝트다.

### 1-2. 핵심 구현 목표
- Isaac Sim Replicator로 정답이 붙은 학습 이미지 자동 생성
- TensorFlow CNN으로 `bar` / `cube` / `sphere` 형상 분류
- 분류 결과에 따라 Franka의 목표 위치(bin) 선택

## 2. 주요 기능
| 기능 | 내용 |
|---|---|
| 합성 데이터 생성 | 크기·위치·회전·색·조명 무작위화 |
| 형상 분류 | 128x128 이미지, 3개 클래스 |
| 픽앤플레이스 | Isaac Sim `FrankaPickPlace` 기반 |
| 분류-로봇 연동 | 이미지 생성 → 분류 → bin 선택 → 로봇 실행 |
| 연속 에피소드 | 클래스별 색상의 상자를 여러 번 처리 (`kitting_episodes.py`) |

## 3. 실행 방법

### 3-1. 저장소 받기
스크립트가 `~/smart_factory_kitting` 경로를 사용하므로 이 이름으로 받는다.

```bash
git clone https://github.com/HJ-polarbear/smart_factory_isaacsim.git ~/smart_factory_kitting
```

### 3-2. 데이터 생성과 학습
학습 이미지(`data/`)는 저장소에 포함하지 않는다.

```bash
# Isaac Lab 환경
conda activate env_isaaclab
cd ~/IsaacLab
./isaaclab.sh -p ~/smart_factory_kitting/data_gen/generate_dataset.py --per-class 300 --headless

# TensorFlow 환경
source ~/venv_tf/bin/activate
python ~/smart_factory_kitting/train_tf/train.py
```

### 3-3. 분류와 로봇 연동 실행
```bash
conda activate env_isaaclab
bash ~/smart_factory_kitting/sim_cell/run_kitting.sh cube 1001
```

- `run_kitting.sh`의 TensorFlow Python 경로(`/home/manzo/venv_tf`)는 PC에 맞게 바꿔야 한다.
- 로봇 동작이 끝난 뒤 시뮬레이션 창을 닫으면 종료된다.

### 3-4. 베이스라인만 실행
```bash
cd ~/IsaacLab
./isaaclab.sh -p ~/smart_factory_kitting/sim_cell/pick_place_baseline.py
```

## 4. 실행 인자
| 스크립트 | 인자 | 의미 (기본값) |
|---|---|---|
| `generate_dataset.py` | `--per-class` / `--seed` / `--out` / `--headless` | 클래스당 장수(5), 난수 시드(0), 저장 경로, 창 없이 실행 |
| `kitting_scene.py` | `--cls` / `--seed` / `--device` | 목표 bin 0~2(0), 시드(0), 물리 장치(cpu) |
| `kitting_episodes.py` | `--episodes` / `--seed` / `--device` | 반복 횟수(5), 시드(0), 물리 장치(cpu) |
| `run_kitting.sh` | `<cube\|sphere\|bar> <seed>` | 분류할 정답 클래스, 시드 |

## 5. 개발 환경
| 구분 | 내용 |
|---|---|
| 시뮬레이터 | Isaac Sim 5.1.0 |
| 실행 환경 | Isaac Lab v2.3.2 (Python 3.11, torch 2.7.0+cu128) |
| 학습 | TensorFlow / Keras (별도 가상환경) |
| GPU | NVIDIA GeForce RTX 5050 Laptop (8 GiB) |
| 협업·형상 관리 | GitHub |

## 6. 프로젝트 구조
```
.
├─ data_gen/    # 합성 데이터 생성
├─ train_tf/    # 분류기 학습, 클래스 이름
├─ sim_cell/    # 로봇 장면, 분류, 평가, 실행 스크립트
├─ docs/        # 시연 영상
├─ RESULTS.md   # 실험 결과
└─ eval_new.txt # 새 시드 평가 출력
```

| 파일 | 역할 |
|---|---|
| `data_gen/generate_dataset.py` | 테이블 장면에서 클래스별 이미지 생성 |
| `train_tf/train.py` | CNN 학습, 혼동 행렬 출력, 모델 저장 |
| `sim_cell/classify.py` | 이미지 한 장을 분류해 bin 번호 출력 |
| `sim_cell/kitting_scene.py` | 지정한 bin으로 상자를 옮기는 장면 |
| `sim_cell/run_kitting.sh` | 생성, 분류, 로봇 실행을 순서대로 호출 |
| `sim_cell/eval_new.py` | 새 이미지 폴더 평가 |
| `sim_cell/kitting_episodes.py` | 여러 에피소드 연속 실행 |
| `sim_cell/pick_place_baseline.py` | Franka 픽앤플레이스 베이스라인 |

## 7. 설계

```mermaid
flowchart TD
    A[generate_dataset.py<br/>합성 이미지] --> B[train.py<br/>분류기 학습]
    B --> C[classify.py<br/>bin 번호 출력]
    A -->|새 시드 이미지| C
    C --> D[kitting_scene.py<br/>Franka 픽앤플레이스]
```

Isaac Sim과 TensorFlow는 서로 다른 Python 환경에서 실행하고, `run_kitting.sh`가 이미지 파일과 bin 번호로 둘을 연결한다.

### 모델 구조
`Rescaling` → `LayerNormalization(center=False, scale=False)` → 증강(뒤집기, 회전) → Conv 블록(16, 32, 64) → `GlobalMaxPooling2D` → `Dense(64)` → `Dropout(0.2)` → `Dense(3)`

### bin 좌표
| 클래스 | bin | 목표 좌표 (x, y, z) |
|---|---|---|
| bar | 0 | -0.3, -0.3, 0.12 |
| cube | 1 | -0.3, 0.0, 0.12 |
| sphere | 2 | -0.3, 0.3, 0.12 |

## 8. 진행 현황
| 일차 | 내용 | 상태 | 비고 |
|---|---|---|---|
| Day 1 | 환경 점검, 베이스라인 | ✅ 완료 | |
| Day 2 | 키팅 셀 장면 | 🔶 부분 | bin은 목표 좌표만 있고 모형 없음 |
| Day 3 | 합성 데이터 생성 | ✅ 완료 | |
| Day 4 | 분류기 학습 | ✅ 완료 | |
| Day 5 | 분류와 픽앤플레이스 연동 | 🔶 부분 | 별도 장면에서 분류, 상자만 집음 |
| Day 6~9 | 평가, 분석, 정리 | 🔶 부분 | 성공률 측정 남음 |

## 9. 평가 결과
| 변경 | 검증 정확도 |
|---|---|
| 기존 | 0.678 |
| LayerNormalization의 center·scale 끄기 | 0.817 |
| + GlobalMaxPooling2D | **0.994** |

학습에 쓰지 않은 시드(2000)의 이미지 평가: **60/60** (클래스당 20장)

- 같은 시뮬레이션 장면의 결과이며 실제 카메라 성능은 아니다.
- 로봇은 동작 순서 완료만 확인했고, 배치 오차와 성공률은 측정하지 않았다.

## 10. 기술적 도전과제와 해결

### cube 분류 성능
- **문제**: 검증 정확도 0.678, cube는 62장 중 23장만 정답.
- **해결**: 틀린 이미지를 확인한 뒤 한 번에 한 가지씩 변경했다. `LayerNormalization`의 위치별 학습 파라미터를 끄고, Average pooling을 Max pooling으로 바꿨다.
- **추정 원인**: 작은 물체의 특징이 넓은 배경에 평균되어 묻힌 것으로 보인다.

### 실행 환경 혼동
- **문제**: `~/isaacsim/python.sh`로 실행하면 `torch` 등을 찾지 못해 종료.
- **해결**: Isaac Lab의 `env_isaaclab` 환경에서 `./isaaclab.sh -p`로 실행.

## 11. 알려진 이슈와 향후 계획

### 알려진 이슈
- 로봇이 집는 물체는 항상 상자다. `sphere`, `bar`는 bin 선택에만 반영된다.
- 분류 이미지는 로봇 작업대 카메라가 아닌 별도 장면에서 만든다.
- 학습된 모델 파일은 `.gitignore`의 `*.keras` 규칙에 걸리므로, 없으면 3-2 절차로 학습해야 한다.
- `requirements.txt`가 비어 있다.

### 향후 계획
- 작업대 카메라로 분류
- 구·막대 물체 생성과 파지
- 반복 시험으로 성공률·배치 오차 측정
- bin 모형 추가

## 12. 문서
| 문서 | 내용 |
|---|---|
| [RESULTS.md](RESULTS.md) | 실험 결과와 한계 |
| [eval_new.txt](eval_new.txt) | 새 시드 평가 출력 |

## 13. 출처
| 항목 | 제공 |
|---|---|
| `pick_place_baseline.py` | NVIDIA 예제 코드 기반 (Apache-2.0, 파일 상단 표기) |
| `FrankaPickPlace`, Franka 모델 | NVIDIA Isaac Sim |
