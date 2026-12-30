# Smart Factory Kitting Cell (Isaac Sim + TensorFlow)

Isaac Sim 합성 데이터로 TensorFlow 분류기를 학습하고,
분류 결과에 따라 Franka 매니퓰레이터가 부품을 분류 박스에 옮기는 소형 키팅 셀.

## Status
- [x] Day 1: 환경 점검, Franka 픽앤플레이스 베이스라인
- [x] Day 2: 키팅 셀 장면 (bin은 목표 좌표로만 표현)
- [x] Day 3: 합성 데이터 생성
- [x] Day 4: TensorFlow 분류기 학습 (검증 0.994)
- [x] Day 5: 분류와 픽앤플레이스 연동 (별도 장면에서 분류, 상자만 집음)
- [ ] Day 6~9: 평가, 분석, 정리 (새 시드 평가 60/60 완료, 성공률 측정 남음)

## Environment
- Isaac Sim: /home/manzo/isaacsim
- Isaac Lab: v2.3.2
- Python 3.11, torch 2.7.0+cu128

## Run baseline
cd ~/IsaacLab
./isaaclab.sh -p ~/smart_factory_kitting/sim_cell/pick_place_baseline.py
