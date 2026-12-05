# 축구 공 따라가기 스킬 (Claude Code용)

삼각대로 고정해서 찍은 축구 경기 영상을 넣으면, 공을 따라 화면을 이동하고 줌하는 중계 스타일 영상을 자동으로 만들어 줍니다.

## Claude Code에게 설치를 맡길 때 (Claude가 따를 순서)
이 저장소 링크나 zip을 받고 "설치해줘"라는 요청을 받으면:
1. 이 폴더 전체(SKILL.md, scripts/)를 `~/.claude/skills/soccer-ball-follow/`로 복사한다 (git clone 또는 zip 압축 해제).
2. `ffmpeg -version`을 확인하고 없으면 설치한다: 맥 `brew install ffmpeg` (Homebrew가 없으면 https://ffmpeg.org/download.html 의
   macOS 정적 빌드에서 `ffmpeg`, `ffprobe`를 받아 PATH에 둔다), Windows `winget install ffmpeg`, 리눅스 `sudo apt install ffmpeg`.
3. `pip3 install numpy opencv-python onnxruntime scipy` (macOS에서 막히면 `--user` 또는 `--break-system-packages`).
4. `python3 -c "import numpy, cv2, onnxruntime, scipy"`(Windows는 `python`)로 확인한 뒤, 사용자에게 Claude Code를 다시 켜면 "축구 영상 공 따라가게 만들어줘"로 쓸 수 있다고 알려준다.

## 직접 설치 (한 번만)

1. 필요한 프로그램 설치
   - 맥 (터미널):
     ```bash
     brew install ffmpeg
     pip3 install numpy opencv-python onnxruntime scipy
     ```
   - Windows (PowerShell):
     ```powershell
     winget install ffmpeg
     python -m pip install numpy opencv-python onnxruntime scipy
     ```
     (설치 후 PowerShell을 새로 열어야 `ffmpeg`가 인식됩니다. Python이 없으면 `winget install Python.Python.3.12`)
2. 이 폴더(`soccer-ball-follow`)를 통째로 아래 위치에 넣기:
   - 맥: `~/.claude/skills/soccer-ball-follow/`
   - Windows: `C:\Users\내이름\.claude\skills\soccer-ball-follow\`
   (`~/.claude/skills` 폴더가 없으면 만들기. 특정 프로젝트에서만 쓰려면 `프로젝트/.claude/skills/` 아래)
3. Claude Code를 다시 실행.

## 사용법

Claude Code에서 이렇게 말하면 됩니다:

> /Volumes/T7/축구/1쿼터.MOV 공 따라가는 영상으로 만들어줘

Claude가 순서대로:
1. 경기장 사진을 한 장 뽑아 경기장 범위를 확인하고
2. 짧은 데모를 먼저 만들고, 자가 점검 사진(`_check.jpg`)으로 공을 제대로 따라갔는지 스스로 확인한 뒤 보여주고
3. 확인하면 전체 영상을 만듭니다. 결과는 원본 옆에 `_ball_follow.mp4`로 저장됩니다.

직접 실행도 가능합니다 (Windows는 `python3` 대신 `python`):
```bash
python3 ~/.claude/skills/soccer-ball-follow/scripts/run.py 영상.MOV --snapshot 60
python3 ~/.claude/skills/soccer-ball-follow/scripts/run.py 영상.MOV --start 120 --duration 10 --debug
python3 ~/.claude/skills/soccer-ball-follow/scripts/run.py 영상.MOV
```

- 공을 놓치면 마지막으로 본 자리에서 같은 줌으로 기다렸다가, 공이 다시 보이면 따라갑니다
  (예전처럼 넓게 풀려면 `--lost-mode wide`).
- 카메라가 경기장 가까이(모서리·사이드라인 바로 옆)에 있으면 `--follow-w 1250 --det-every 10`을 붙이면 줌이 제대로 들어갑니다.
- 틀리기 쉬운 순간의 공 후보만 골라 확대해서 한 번 더 확인하므로(확대 재검사), 처리 속도는 그대로이면서 흰 신발·손·머리를
  공으로 착각하는 일이 크게 줄었습니다. 영상마다 공의 색도 스스로 익혀서 색이 다른 신발을 걸러냅니다.
- 실행이 끝나면 `_check.jpg`에 추적이 틀리기 쉬운 순간 8장면이 모입니다. 같은 자리의 물건(여분 공·콘 등)을 계속
  공으로 잡으면 `--exclude x1,y1,x2,y2`로 그 영역을 뺄 수 있습니다.

## 촬영 팁
- 삼각대 고정 필수, 가로 16:9, 가능하면 높은 곳에서.
- 4K로 찍으면 줌했을 때 더 선명합니다.
- 경기장 전체(또는 찍을 진영 전체)가 화면 안에 들어오게.

## 파일 구성
- `SKILL.md` — Claude가 읽는 작업 순서
- `scripts/run.py` — 전체 실행 (분석 → 경로 계산 → 렌더)
- `scripts/analyze.py`, `track.py`, `ballpath.py`, `balltrack.py`, `campath.py`, `verify.py`, `selfcheck.py`, `render_part.py` — 내부 모듈
- `scripts/yolo11n.onnx` — 선수·공 탐지 모델

## 라이선스 참고
`yolo11n.onnx`는 Ultralytics YOLO11 모델로 AGPL-3.0 라이선스입니다. 개인·비상업 용도는 문제없지만,
이 도구를 상업 서비스에 넣어 배포하려면 Ultralytics 라이선스 조건을 확인하세요.
