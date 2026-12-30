# 형상 분류 + Franka 픽앤플레이스 (2026-12-30)

## 분류기 (bar / cube / sphere, TensorFlow, 128x128)
| 변경 | 검증 정확도 |
|---|---|
| 기존 | 0.678 |
| LayerNormalization(center=False, scale=False) | 0.817 |
| + GlobalMaxPooling2D | 0.994 |

새 시드(2000)로 생성한 이미지 평가: 60/60

## 시뮬레이션 연동
생성 이미지 → 분류 → bin 선택 → FrankaPickPlace 실행
실행: `bash sim_cell/run_kitting.sh <cube|sphere|bar> <seed>` (env_isaaclab에서)

## 한계
- 분류 이미지는 별도 검사 장면에서 생성하며, 로봇 작업대 카메라가 아님
- Franka가 집는 물체는 항상 상자 (sphere, bar는 bin 선택에만 반영)
- 동작 순서 완료는 확인했으나 배치 오차와 성공률은 정량 측정하지 않음
- 시뮬레이션 데이터만 사용했고 실물 로봇은 검증하지 않음
